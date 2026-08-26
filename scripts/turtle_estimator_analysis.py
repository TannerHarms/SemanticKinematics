"""TurtlePonds estimator-comparison analysis for the paper-1 prototype board.

Fits the paper estimator suite (order 1/2/4, anchored GP, optimized GP) to
one finite-time window of the TurtlePonds world tracks via lgr's composed
deformation machinery, scores the three higher-order candidates with a
uniform stratified held-out prediction error, and extracts jet-based FTLE
ridges and convex LAVD vortices from the held-out winner. Results land in
one .npz consumed by turtle_estimator_figures.py.

Notes bound to lgr's actual behavior (see docs/paper_hook.md for context):
- compose_deformation needs gap-free particles over the window, so tracks
  that do not span it completely are dropped (the paper's GLAD pattern).
- Ridges and convex vortices need a composed 3-jet; order 1/2 contribute
  fields only, by construction.
- lgr has no uniform held-out scorer; the one here mirrors the optimized
  GP's internal distance-stratified split (every 4th neighbour by radius)
  for all three candidates, so the scores are directly comparable.

Usage:
    python scripts/turtle_estimator_analysis.py <config.yaml>
        [--legacy-nc PATH]        # dev: read the 2024 trajectories NetCDF
        [--t0 24.0] [--window 8.0] [--auto-window] [--k 25]
        [--out PATH.npz]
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
LAVD_STRIDE = 8
HELDOUT_EVERY = 4
HELDOUT_INTERVAL_STRIDE = 12


def load_world_tracks(args, config):
    """(track_ids, list of (frames, positions)) in world space."""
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


def window_subset(tracks, fps, f0: int, f1: int):
    """Dense (n, W, 2) positions for tracks fully covering frames [f0, f1]."""
    rows = []
    for frames, positions in tracks:
        if frames[0] > f0 or frames[-1] < f1:
            continue
        i0 = int(np.searchsorted(frames, f0))
        i1 = int(np.searchsorted(frames, f1))
        segment = frames[i0:i1 + 1]
        if segment.size != f1 - f0 + 1 or segment[0] != f0 or segment[-1] != f1:
            continue  # a gap inside the window
        rows.append(positions[i0:i1 + 1])
    if not rows:
        return np.empty((0, f1 - f0 + 1, 2))
    return np.stack(rows)


def neighbour_displacements(sub: np.ndarray, j: int, k: int):
    """Radius-sorted (n, k, 2) displacement pairs for interval j -> j+1."""
    from scipy.spatial import cKDTree

    x_now, x_next = sub[:, j], sub[:, j + 1]
    tree = cKDTree(x_now)
    _, idx = tree.query(x_now, k=k + 1)
    nbr = idx[:, 1:]  # drop self; cKDTree returns radius-sorted
    dx0 = x_now[nbr] - x_now[:, None, :]
    dx1 = x_next[nbr] - x_next[:, None, :]
    return dx0, dx1


def heldout_scores(sub: np.ndarray, intervals, k: int):
    """Uniform stratified held-out RMS per (particle, interval) per candidate."""
    from lgr.regression.batched import (
        _anchored_cross_kernel,
        batched_anchored_gp_deformation,
        batched_optimized_gp_deformation,
        batched_polynomial_deformation,
        polynomial_terms,
    )

    n = sub.shape[0]
    scores = {name: np.full((n, len(intervals)), np.nan) for name in CANDIDATES}
    hold = (np.arange(k) % HELDOUT_EVERY) == (HELDOUT_EVERY - 1)
    fit_i, val_i = ~hold, hold
    exponents = np.asarray(polynomial_terms(2, 4), dtype=int)

    for col, j in enumerate(intervals):
        dx0, dx1 = neighbour_displacements(sub, j, k)

        # order_4: fit on the training neighbours, evaluate the full
        # polynomial at the held-out displacements (batched.py OOB pattern).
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
        scores["order_4"][:, col] = np.where(fit["valid"], rms, np.nan)

        # anchored_gp: fixed hyperparameters, cross-kernel posterior mean at
        # the held-out points (mirrors batched_optimized_gp internals).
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
        scores["anchored_gp"][:, col] = np.where(gp["valid"], rms, np.nan)

        # optimized_gp: its internal selector already scores the winning
        # candidate on this exact stratified split.
        opt = batched_optimized_gp_deformation(dx0, dx1,
                                               holdout_every=HELDOUT_EVERY)
        scores["optimized_gp"][:, col] = opt["holdout_score"]
    return scores


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--legacy-nc", type=Path, default=None)
    parser.add_argument("--t0", type=float, default=24.0)
    parser.add_argument("--window", type=float, default=8.0)
    parser.add_argument("--auto-window", action="store_true",
                        help="pick the window start maximizing complete tracks")
    parser.add_argument("--k", type=int, default=25)
    parser.add_argument("--min-radius", type=float, default=0.08,
                        help="minimum vortex radius (m) for the detectors")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    from lgr.flows.integration import (
        coherent_vortices,
        compose_deformation,
        convex_vortices,
        ftle_from_F,
        ftle_hessian,
        ftle_ridges,
        lavd_from_vorticity,
        lavd_gradient,
        lavd_hessian,
    )

    from semantic_kinematics.config import load_config
    from semantic_kinematics.runtime import setup_logging

    setup_logging(verbose=True)
    config = load_config(args.config)
    tracks, fps = load_world_tracks(args, config)
    print(f"{len(tracks)} world tracks at {fps:g} fps")

    window_frames = int(round(args.window * fps))
    if args.auto_window:
        starts = range(0, int(max(f[-1] for f, _ in tracks)) - window_frames,
                       int(fps))
        counts = {f0: window_subset(tracks, fps, f0, f0 + window_frames).shape[0]
                  for f0 in starts}
        f0 = max(counts, key=counts.get)
        print(f"auto-window: best start frame {f0} "
              f"(t0 = {f0 / fps:.1f} s, {counts[f0]} complete tracks)")
    else:
        f0 = int(round(args.t0 * fps))
    f1 = f0 + window_frames
    sub = window_subset(tracks, fps, f0, f1)
    n = sub.shape[0]
    print(f"window frames [{f0}, {f1}] ({args.window:g} s): "
          f"{n} complete tracks")
    if n < args.k + 2:
        raise SystemExit(f"only {n} complete tracks; need > k+1 = {args.k + 1}")
    times_w = np.arange(f0, f1 + 1, dtype=np.float64) / fps
    horizon = float(times_w[-1] - times_w[0])
    x0 = sub[:, 0, :]

    results: dict[str, dict] = {}
    jets_stride1: dict[str, dict] = {}
    lavd_jets: dict[str, dict] = {}
    for name, kwargs in SUITE.items():
        jet = 3 if name in JET_CAPABLE else 1
        extra = {"ridge": RIDGE_LAM} if "order" in kwargs else {}
        t_start = time.perf_counter()
        fine = compose_deformation(
            sub, times_w, k_neighbors=args.k, stride=1, with_vorticity=True,
            **({"jet_order": jet} if jet > 1 else {}), **extra, **kwargs)
        coarse = compose_deformation(
            sub, times_w, k_neighbors=args.k, stride=LAVD_STRIDE,
            with_vorticity=True,
            **({"jet_order": jet} if jet > 1 else {}), **extra, **kwargs)
        ftle = np.where(fine.valid, ftle_from_F(fine.F, horizon), np.nan)
        lavd = np.where(coarse.valid,
                        lavd_from_vorticity(coarse.vorticity,
                                            coarse.step_times), np.nan)
        vort_mean = np.where(fine.valid,
                             np.nanmean(fine.vorticity, axis=1), np.nan)
        results[name] = {
            "ftle": ftle, "lavd": lavd, "vort_mean": vort_mean,
            "valid_fine": fine.valid, "valid_coarse": coarse.valid,
            "integrated_residual": fine.integrated_residual,
        }
        if jet >= 3:
            d = fine.derivatives()
            jets_stride1[name] = d
            lavd_jets[name] = {
                "gradient": lavd_gradient(coarse.vorticity,
                                          coarse.vorticity_gradient,
                                          coarse.step_times),
                "hessian": lavd_hessian(coarse.vorticity,
                                        coarse.vorticity_hessian,
                                        coarse.step_times),
            }
        print(f"{name}: valid {fine.valid.mean():.2f} (fine) "
              f"{coarse.valid.mean():.2f} (coarse), "
              f"{time.perf_counter() - t_start:.1f} s")

    intervals = list(range(0, window_frames, HELDOUT_INTERVAL_STRIDE))
    print(f"held-out scoring at {len(intervals)} intervals ...")
    held = heldout_scores(sub, intervals, args.k)
    medians = {name: float(np.nanmedian(held[name])) for name in CANDIDATES}
    winner = min(medians, key=medians.get)
    print("held-out median RMS:",
          {k: round(v, 6) for k, v in medians.items()}, "-> winner:", winner)

    d = jets_stride1[winner]
    curvature = ftle_hessian(d[1], d[2], d[3], horizon)
    ridges = ftle_ridges(x0, results[winner]["ftle"], curvature)
    print(f"ridges: {int(ridges['is_ridge'].sum())} tracers flagged "
          f"({int((ridges['n_transverse'] > 0).sum())} testable)")

    vortices = convex_vortices(
        x0, results[winner]["lavd"],
        lavd_jets[winner]["gradient"], lavd_jets[winner]["hessian"],
        min_radius=args.min_radius)
    member = vortices["label"] >= 0
    print(f"convex vortices: {int(vortices['n_vortices'])} found, "
          f"{int(member.sum())} member tracers")

    # Derivative-free cross-check: the geometric (level-set) formulation of
    # the same Haller criterion, needing only the LAVD values. Agreement
    # between the two formulations is evidence the detection reflects the
    # flow rather than the machinery.
    setfree = coherent_vortices(x0, results[winner]["lavd"],
                                min_radius=args.min_radius)
    member_setfree = setfree["label"] >= 0
    both = member & member_setfree
    either = member | member_setfree
    agreement = float(both.sum() / either.sum()) if either.any() else 1.0
    print(f"derivative-free cross-check: {int(setfree['n_vortices'])} "
          f"vortices, {int(member_setfree.sum())} members; "
          f"membership IoU vs jet-based = {agreement:.2f}")

    hulls = []
    from scipy.spatial import ConvexHull

    for v in range(int(vortices["n_vortices"])):
        pts = x0[vortices["label"] == v]
        if pts.shape[0] < 3:
            continue
        hull = ConvexHull(pts)
        hulls.append(pts[np.r_[hull.vertices, hull.vertices[0]]])

    # GP posterior uncertainty at the central interval (glad_figures pattern).
    from lgr.experimental.regression import AnchoredGPDeformationRegression
    from lgr.metrics.uncertainty import ftle_uncertainty
    from lgr.regression.batched import batched_optimized_gp_deformation

    j_mid = window_frames // 2
    dx0, dx1 = neighbour_displacements(sub, j_mid, args.k)
    chosen = batched_optimized_gp_deformation(dx0, dx1)
    sigma_f = np.full(n, np.nan)
    sigma_ftle = np.full(n, np.nan)
    for i in range(n):
        if not chosen["valid"][i]:
            continue
        model = AnchoredGPDeformationRegression(
            kernel_length_scale=float(chosen["chosen_sigma"][i]),
            regularization=float(chosen["chosen_lambda"][i]),
            compute_uncertainty=True, compute_hessian=False)
        fit = model(dx0[i].T, dx1[i].T)
        variance = np.asarray(fit.F_variance, dtype=float)
        sigma_f[i] = float(np.sqrt(np.nanmean(variance)))
        covariance = np.diag(variance.ravel())
        sigma_ftle[i] = ftle_uncertainty(np.asarray(fit.F), covariance,
                                         1.0 / fps)
    print(f"GP uncertainty at central interval: "
          f"{np.isfinite(sigma_f).sum()} tracers")

    out = args.out or (config.artifacts_dir / config.name / "analysis" /
                       f"board_t{f0 / fps:.0f}s.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "x0": x0, "t0": f0 / fps, "window": args.window, "k": args.k,
        "fps": fps, "n_tracks": n, "winner": winner,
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
    for idx, hull in enumerate(hulls):
        payload[f"hull_{idx}"] = hull
    for name, data in results.items():
        for key, value in data.items():
            payload[f"{name}__{key}"] = value
    for name in CANDIDATES:
        payload[f"heldout__{name}"] = held[name]
    np.savez_compressed(out, **payload)
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
