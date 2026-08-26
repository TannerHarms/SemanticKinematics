"""TurtlePonds estimator-comparison analysis for the paper-1 prototype board.

Two-stage semantics matching the 2024 processing exactly:

1. **Per-pair stage, no dropout.** For every frame pair (t_j, t_j+1), the
   local deformation models are fitted using ALL tracers observed at both
   frames — one step of persistence is the only requirement, so the
   regression neighbourhoods are as dense as the data allows. Per-step
   vorticity (and the LAVD spatial centring) therefore come from the full
   population.
2. **Composition along persisters.** Only tracers observed at every frame
   of the window compose their already-fitted per-pair jets from t0 to t1
   (F by matrix product, higher jets by polynomial composition, vorticity
   derivatives chained through the accumulated Jacobian — the same
   arithmetic as lgr's compose_deformation, which cannot itself do this
   because it subsets particles before fitting).

The suite is the paper's (order 1/2/4, anchored GP, optimized GP); the
three higher-order candidates are ranked by a uniform distance-stratified
held-out prediction error (mirroring the optimized GP's internal selector
split); jet-based FTLE ridges and convex LAVD vortices come from the
winner, with the derivative-free vortex formulation as a cross-check.

Usage:
    python scripts/turtle_estimator_analysis.py <config.yaml>
        [--legacy-nc PATH] [--t0 24.0] [--window 8.0] [--auto-window]
        [--k 25] [--min-radius 0.08] [--out PATH.npz]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

SUITE = {
    "order_1": {"order": 1},
    "order_2": {"order": 2},
    "order_4": {"order": 4},
    "anchored_gp": {"model": "gp"},
    "optimized_gp": {"model": "optimized_gp"},
}
CANDIDATES = ("order_4", "anchored_gp", "optimized_gp")
JET_CAPABLE = {"order_4", "anchored_gp", "optimized_gp"}
RIDGE_LAM = 1.0e-6  # the production regularizer, applied to polynomial fits
HELDOUT_EVERY = 4
HELDOUT_INTERVAL_STRIDE = 12
DIM = 2


def load_world_tracks(args, config):
    if args.legacy_nc is not None:
        import netCDF4

        ds = netCDF4.Dataset(args.legacy_nc)
        pos = np.asarray(ds.variables["world_pos_var"][:], dtype=np.float64)
        t = np.asarray(ds.variables["world_t_var"][:], dtype=np.float64)
        ds.close()
        if np.ma.isMaskedArray(pos):
            pos, t = pos.filled(np.nan), t.filled(np.nan)
        tracks = []
        fps = config.video.frame_rate or 30.0
        for i in range(pos.shape[0]):
            ok = np.isfinite(t[i]) & np.isfinite(pos[i]).all(axis=1)
            if ok.sum() < 2:
                continue
            frames = np.round(t[i][ok] * fps).astype(np.int64)
            keep = np.concatenate([[True], np.diff(frames) > 0])
            tracks.append((frames[keep], pos[i][ok][keep]))
        return tracks, fps
    from semantic_kinematics.core.video import VideoSource
    from semantic_kinematics.pipeline import ArtifactStore
    from semantic_kinematics.pipeline.io import load_tracks
    from semantic_kinematics.pipeline.runner import _keys

    with VideoSource(config.video.path,
                     frame_range=config.video.frame_range) as video:
        keys = _keys(config, video.fingerprint)
    store = ArtifactStore(config.artifacts_dir / config.name)
    if not store.is_complete("track", keys["track"]):
        raise SystemExit(f"track stage not complete (key {keys['track']}); "
                         f"run semkin first")
    _, world = load_tracks(
        store.stage_dir("track", keys["track"]) / "tracks.parquet")
    return ([(t.frames, t.positions) for t in world], world.frame_rate)


def window_arrays(tracks, f0: int, f1: int):
    """NaN-padded (n, W+1, 2) positions + observed mask for the window."""
    width = f1 - f0 + 1
    rows, masks = [], []
    for frames, positions in tracks:
        if frames[-1] < f0 or frames[0] > f1:
            continue
        sel = (frames >= f0) & (frames <= f1)
        if not sel.any():
            continue
        row = np.full((width, 2), np.nan)
        mask = np.zeros(width, dtype=bool)
        idx = frames[sel] - f0
        row[idx] = positions[sel]
        mask[idx] = True
        rows.append(row)
        masks.append(mask)
    if not rows:
        return np.empty((0, width, 2)), np.empty((0, width), dtype=bool)
    return np.stack(rows), np.stack(masks)


def pair_displacements(win, observed, j: int, k: int):
    """Radius-sorted neighbour displacements among ALL tracers alive j -> j+1.

    Returns (idx, dx0, dx1): global row indices of the alive population and
    their (n_alive, k, 2) displacement pairs.
    """
    from scipy.spatial import cKDTree

    idx = np.where(observed[:, j] & observed[:, j + 1])[0]
    if idx.size <= k + 1:
        return idx, None, None
    x_now, x_next = win[idx, j], win[idx, j + 1]
    tree = cKDTree(x_now)
    _, nbr = tree.query(x_now, k=k + 1)
    nbr = nbr[:, 1:]
    return idx, x_now[nbr] - x_now[:, None, :], x_next[nbr] - x_next[:, None, :]


def fit_pair(name, kwargs, jet_order, dx0, dx1):
    """One per-pair batched fit; returns (step dict, step_jet or None)."""
    from lgr.regression import jets
    from lgr.regression.batched import (
        batched_anchored_gp_deformation,
        batched_optimized_gp_deformation,
        batched_polynomial_deformation,
    )

    if "order" in kwargs:
        step = batched_polynomial_deformation(
            dx0, dx1, order=kwargs["order"], ridge=RIDGE_LAM)
        if jet_order > 1:
            n_terms = len(jets.jet_terms(DIM, jet_order))
            step_jet = jets.descale(step["coefficients"][:, :n_terms, :],
                                    step["length_scale"], DIM, jet_order)
        else:
            step_jet = None
    else:
        fitter = (batched_anchored_gp_deformation
                  if kwargs["model"] == "gp"
                  else batched_optimized_gp_deformation)
        step = fitter(dx0, dx1, jet_order=jet_order)
        if jet_order > 1:
            tensors = {1: step["F"], 2: step["hessian"]}
            if jet_order >= 3:
                tensors[3] = step["third"]
            step_jet = jets.from_derivatives(tensors, DIM, jet_order)
        else:
            step_jet = None
    return step, step_jet


def compose_estimator(name, kwargs, win, observed, times_w, k):
    """The two-stage pass for one estimator.

    Per-pair fits over the full alive population; composition of F, jets,
    and chained vorticity derivatives along the window-complete tracers.
    """
    from lgr.regression import jets

    jet_order = 3 if name in JET_CAPABLE else 1
    n_all, width = observed.shape
    n_steps = width - 1
    complete = observed.all(axis=1)
    comp = np.where(complete)[0]
    n_c = comp.size
    eye = np.eye(DIM)

    omega_full = np.full((n_all, n_steps), np.nan)
    domega = np.full((n_c, n_steps, DIM), np.nan)
    d2omega = np.full((n_c, n_steps, DIM, DIM), np.nan)
    F = np.tile(eye, (n_c, 1, 1))
    alive = np.ones(n_c, dtype=bool)
    weight_sum = np.zeros(n_c)
    weighted_square = np.zeros(n_c)
    if jet_order > 1:
        identity = jets.identity_jet(1, DIM, jet_order)[0]
        jet_acc = np.repeat(identity[None], n_c, axis=0)
    else:
        jet_acc = None

    for j in range(n_steps):
        idx, dx0, dx1 = pair_displacements(win, observed, j, k)
        dt = float(times_w[j + 1] - times_w[j])
        if dx0 is None:
            alive[:] = False
            continue
        step, step_jet = fit_pair(name, kwargs, jet_order, dx0, dx1)
        ok = step["valid"]

        gradient = (step["F"] - eye[None]) / dt
        omega_full[idx, j] = np.where(
            ok, gradient[:, 1, 0] - gradient[:, 0, 1], np.nan)

        # Composition along the persisters (complete => alive at every j).
        pos = np.searchsorted(idx, comp)
        ok_c = ok[pos]
        alive &= ok_c
        residual_c = step["residual"][pos]
        weight_sum[ok_c] += dt
        weighted_square[ok_c] += dt * residual_c[ok_c] ** 2

        F_step = np.where(ok_c[:, None, None], step["F"][pos], eye[None])
        F_before = F
        F = np.einsum("nij,njk->nik", F_step, F)

        if jet_order > 1:
            jet_before = jet_acc
            step_jet_c = np.where(ok_c[:, None, None], step_jet[pos],
                                  identity[None])
            hess = jets.to_derivatives(step_jet_c, DIM, jet_order,
                                       max_order=2)[2]
            grad_omega = (hess[:, 1, 0, :] - hess[:, 0, 1, :]) / dt
            domega[:, j] = np.where(
                ok_c[:, None],
                np.einsum("nj,njk->nk", grad_omega, F_before), np.nan)
            if jet_order >= 3:
                tensors = jets.to_derivatives(step_jet_c, DIM, jet_order,
                                              max_order=3)
                hess_omega = (tensors[3][:, 1, 0, :, :]
                              - tensors[3][:, 0, 1, :, :]) / dt
                composed_hessian = jets.to_derivatives(
                    jet_before, DIM, jet_order, max_order=2)[2]
                second = (
                    np.einsum("nmp,nmk,npl->nkl", hess_omega, F_before,
                              F_before)
                    + np.einsum("nm,nmkl->nkl", grad_omega, composed_hessian)
                )
                d2omega[:, j] = np.where(ok_c[:, None, None], second, np.nan)
            jet_acc = jets.compose(step_jet_c, jet_acc, DIM, jet_order)

    F[~alive] = np.nan
    if jet_acc is not None:
        jet_acc[~alive] = np.nan
    domega[~alive] = np.nan
    d2omega[~alive] = np.nan
    integrated_residual = np.where(
        weight_sum > 0,
        np.sqrt(weighted_square / np.maximum(weight_sum, 1e-300)), np.nan)
    return {
        "jet_order": jet_order, "complete": complete, "comp": comp,
        "omega_full": omega_full, "domega_c": domega, "d2omega_c": d2omega,
        "F_c": F, "alive_c": alive, "jet_c": jet_acc,
        "integrated_residual_c": integrated_residual,
    }


def heldout_scores(win, observed, intervals, k):
    """Uniform stratified held-out RMS per candidate, dense population."""
    from lgr.regression.batched import (
        _anchored_cross_kernel,
        batched_anchored_gp_deformation,
        batched_optimized_gp_deformation,
        batched_polynomial_deformation,
        polynomial_terms,
    )

    hold = (np.arange(k) % HELDOUT_EVERY) == (HELDOUT_EVERY - 1)
    fit_i, val_i = ~hold, hold
    exponents = np.asarray(polynomial_terms(DIM, 4), dtype=int)
    out = {name: [] for name in CANDIDATES}
    for j in intervals:
        _, dx0, dx1 = pair_displacements(win, observed, j, k)
        if dx0 is None:
            continue
        fit = batched_polynomial_deformation(
            dx0[:, fit_i], dx1[:, fit_i], order=4, ridge=RIDGE_LAM)
        h = np.where(np.isfinite(fit["length_scale"]) & (fit["length_scale"] > 0),
                     fit["length_scale"], 1.0)
        xi = dx0[:, val_i] / h[:, None, None]
        psi = np.prod(xi[:, :, None, :] ** exponents[None, None, :, :], axis=3)
        predicted = np.einsum("nqp,npd->nqd", psi,
                              np.nan_to_num(fit["coefficients"]))
        rms = np.sqrt(np.mean(
            np.sum((dx1[:, val_i] - predicted) ** 2, axis=2), axis=1))
        out["order_4"].append(np.where(fit["valid"], rms, np.nan))

        gp = batched_anchored_gp_deformation(
            dx0[:, fit_i], dx1[:, fit_i], return_coefficients=True)
        hg = np.where(np.isfinite(gp["length_scale"]) & (gp["length_scale"] > 0),
                      gp["length_scale"], 1.0)
        k_cross = _anchored_cross_kernel(
            dx0[:, val_i] / hg[:, None, None],
            dx0[:, fit_i] / hg[:, None, None],
            kernel_length_scale=1.0, signal_variance=1.0)
        predicted = np.einsum("nqk,nkd->nqd", k_cross,
                              np.nan_to_num(gp["alpha"])) + dx0[:, val_i]
        rms = np.sqrt(np.mean(
            np.sum((dx1[:, val_i] - predicted) ** 2, axis=2), axis=1))
        out["anchored_gp"].append(np.where(gp["valid"], rms, np.nan))

        opt = batched_optimized_gp_deformation(dx0, dx1,
                                               holdout_every=HELDOUT_EVERY)
        out["optimized_gp"].append(opt["holdout_score"])
    return {name: np.concatenate(v) if v else np.array([np.nan])
            for name, v in out.items()}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--legacy-nc", type=Path, default=None)
    parser.add_argument("--t0", type=float, default=24.0)
    parser.add_argument("--window", type=float, default=8.0)
    parser.add_argument("--auto-window", action="store_true",
                        help="pick the window start maximizing complete tracks")
    parser.add_argument("--k", type=int, default=25)
    parser.add_argument("--min-radius", type=float, default=0.08)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    from lgr.flows.integration import (
        coherent_vortices,
        convex_vortices,
        ftle_from_F,
        ftle_hessian,
        ftle_ridges,
        lavd_from_vorticity,
        lavd_gradient,
        lavd_hessian,
    )
    from lgr.regression import jets

    from semantic_kinematics.config import load_config
    from semantic_kinematics.runtime import setup_logging

    setup_logging(verbose=True)
    config = load_config(args.config)
    tracks, fps = load_world_tracks(args, config)
    print(f"{len(tracks)} world tracks at {fps:g} fps")

    window_frames = int(round(args.window * fps))
    if args.auto_window:
        last = int(max(f[-1] for f, _ in tracks)) - window_frames
        counts = {}
        for f0 in range(0, last, int(fps)):
            _, obs = window_arrays(tracks, f0, f0 + window_frames)
            counts[f0] = int(obs.all(axis=1).sum()) if obs.size else 0
        f0 = max(counts, key=counts.get)
        print(f"auto-window: start frame {f0} (t0 = {f0 / fps:.1f} s, "
              f"{counts[f0]} complete tracks)")
    else:
        f0 = int(round(args.t0 * fps))
    f1 = f0 + window_frames
    win, observed = window_arrays(tracks, f0, f1)
    complete = observed.all(axis=1)
    n_all, n_c = win.shape[0], int(complete.sum())
    alive_per_pair = (observed[:, :-1] & observed[:, 1:]).sum(axis=0)
    print(f"window [{f0}, {f1}]: {n_all} tracers touch it, {n_c} complete; "
          f"per-pair population {alive_per_pair.min()}..{alive_per_pair.max()}")
    if n_c < 4:
        raise SystemExit("too few complete tracks to compose anything")
    times_w = np.arange(f0, f1 + 1, dtype=np.float64) / fps
    horizon = float(times_w[-1] - times_w[0])
    comp = np.where(complete)[0]
    x0 = win[comp, 0, :]
    first_seen = observed.argmax(axis=1)
    x_field = win[np.arange(n_all), first_seen, :]

    results = {}
    for name, kwargs in SUITE.items():
        t_start = time.perf_counter()
        state = compose_estimator(name, kwargs, win, observed, times_w, args.k)
        ftle = np.where(state["alive_c"],
                        ftle_from_F(state["F_c"], horizon), np.nan)
        lavd_all = lavd_from_vorticity(state["omega_full"], times_w)
        lavd_c = np.where(state["alive_c"], lavd_all[comp], np.nan)
        results[name] = {"state": state, "ftle": ftle, "lavd": lavd_c,
                         "vort_mean": np.nanmean(state["omega_full"], axis=1)}
        print(f"{name}: composed {state['alive_c'].sum()}/{n_c} persisters, "
              f"per-pair valid median "
              f"{np.median(np.isfinite(state['omega_full']).sum(axis=0)):.0f}"
              f"/pair, {time.perf_counter() - t_start:.1f} s")

    intervals = list(range(0, window_frames, HELDOUT_INTERVAL_STRIDE))
    print(f"held-out scoring at {len(intervals)} intervals "
          f"(full alive population) ...")
    held = heldout_scores(win, observed, intervals, args.k)
    medians = {name: float(np.nanmedian(held[name])) for name in CANDIDATES}
    winner = min(medians, key=medians.get)
    print("held-out median RMS:",
          {k: round(v, 6) for k, v in medians.items()}, "-> winner:", winner)

    win_state = results[winner]["state"]
    derivatives = jets.to_derivatives(
        np.nan_to_num(win_state["jet_c"]), DIM, 3, max_order=3)
    ok_c = win_state["alive_c"]
    for order in derivatives:
        derivatives[order][~ok_c] = np.nan
    curvature = ftle_hessian(derivatives[1], derivatives[2], derivatives[3],
                             horizon)
    ridges = ftle_ridges(x0, results[winner]["ftle"], curvature)
    print(f"ridges: {int(ridges['is_ridge'].sum())} tracers flagged "
          f"({int((ridges['n_transverse'] > 0).sum())} testable)")

    # LAVD derivatives: full-population centring, gradients only along the
    # persisters (NaN rows elsewhere are simply unusable to the integrals).
    domega_full = np.full((n_all,) + win_state["domega_c"].shape[1:], np.nan)
    domega_full[comp] = win_state["domega_c"]
    d2omega_full = np.full((n_all,) + win_state["d2omega_c"].shape[1:], np.nan)
    d2omega_full[comp] = win_state["d2omega_c"]
    lavd_grad = lavd_gradient(win_state["omega_full"], domega_full, times_w)
    lavd_hess = lavd_hessian(win_state["omega_full"], d2omega_full, times_w)
    vortices = convex_vortices(
        x0, results[winner]["lavd"], lavd_grad[comp], lavd_hess[comp],
        min_radius=args.min_radius)
    member = vortices["label"] >= 0
    print(f"convex vortices: {int(vortices['n_vortices'])} found, "
          f"{int(member.sum())} member tracers")

    setfree = coherent_vortices(x0, results[winner]["lavd"],
                                min_radius=args.min_radius)
    member_setfree = setfree["label"] >= 0
    either = member | member_setfree
    agreement = (float((member & member_setfree).sum() / either.sum())
                 if either.any() else 1.0)
    print(f"derivative-free cross-check: {int(setfree['n_vortices'])} "
          f"vortices, {int(member_setfree.sum())} members; "
          f"membership IoU vs jet-based = {agreement:.2f}")

    hulls = []
    from scipy.spatial import ConvexHull

    for v in range(int(vortices["n_vortices"])):
        pts = x0[vortices["label"] == v]
        if pts.shape[0] >= 3:
            hull = ConvexHull(pts)
            hulls.append(pts[np.r_[hull.vertices, hull.vertices[0]]])

    # GP posterior uncertainty at the central interval, full population.
    from lgr.experimental.regression import AnchoredGPDeformationRegression
    from lgr.metrics.uncertainty import ftle_uncertainty
    from lgr.regression.batched import batched_optimized_gp_deformation

    j_mid = window_frames // 2
    idx_mid, dx0, dx1 = pair_displacements(win, observed, j_mid, args.k)
    sigma_f = np.full(idx_mid.size, np.nan)
    sigma_ftle = np.full(idx_mid.size, np.nan)
    if dx0 is not None:
        chosen = batched_optimized_gp_deformation(dx0, dx1)
        for i in range(idx_mid.size):
            if not chosen["valid"][i]:
                continue
            model = AnchoredGPDeformationRegression(
                kernel_length_scale=float(chosen["chosen_sigma"][i]),
                regularization=float(chosen["chosen_lambda"][i]),
                compute_uncertainty=True, compute_hessian=False)
            fit = model(dx0[i].T, dx1[i].T)
            variance = np.asarray(fit.F_variance, dtype=float)
            sigma_f[i] = float(np.sqrt(np.nanmean(variance)))
            sigma_ftle[i] = ftle_uncertainty(
                np.asarray(fit.F), np.diag(variance.ravel()), 1.0 / fps)
    x_mid = win[idx_mid, j_mid, :]
    print(f"GP uncertainty at central interval: "
          f"{np.isfinite(sigma_f).sum()}/{idx_mid.size} tracers")

    out = args.out or (config.artifacts_dir / config.name / "analysis" /
                       f"board_t{f0 / fps:.0f}s.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "x0": x0, "x_field": x_field, "x_mid": x_mid,
        # Full per-window kinematic record so the figures can render any
        # single instant honestly (positions and per-pair vorticity are
        # time-indexed; a static map must never mix observation times).
        "win_positions": win, "win_observed": observed,
        "t0": f0 / fps, "window": args.window, "k": args.k, "fps": fps,
        "n_tracks": n_c, "n_field": n_all, "winner": winner,
        "heldout_medians": np.array([medians[c] for c in CANDIDATES]),
        "candidates": np.array(CANDIDATES),
        "ridge_is_ridge": ridges["is_ridge"],
        "ridge_strength": ridges["strength"],
        "ridge_testable": ridges["n_transverse"] > 0,
        "vortex_label": vortices["label"],
        "vortex_is_core": vortices["is_core"],
        "n_vortices": vortices["n_vortices"],
        "vortex_label_setfree": setfree["label"],
        "vortex_agreement_iou": agreement,
        "sigma_f_mid": sigma_f, "sigma_ftle_mid": sigma_ftle,
        "n_hulls": len(hulls),
    }
    for i, hull in enumerate(hulls):
        payload[f"hull_{i}"] = hull
    for name, data in results.items():
        state = data["state"]
        payload[f"{name}__ftle"] = data["ftle"]
        payload[f"{name}__lavd"] = data["lavd"]
        payload[f"{name}__vort_mean"] = data["vort_mean"]
        payload[f"{name}__omega_full"] = state["omega_full"]
        payload[f"{name}__valid_fine"] = state["alive_c"]
        payload[f"{name}__integrated_residual"] = state["integrated_residual_c"]
    for name in CANDIDATES:
        payload[f"heldout__{name}"] = held[name]
    np.savez_compressed(out, **payload)
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
