"""Bundle the TurtlePonds paper-figure data into one numpy-only npz.

The paper figure itself is drawn in the lgr repo's paper layer, whose
environment has neither torch, cv2, nor this package — so everything the
figure needs is packaged here as plain arrays: the stitched world tracks,
the flow mask and homography, the FT8s analysis board (fields, ridges,
vortices), and a permutation-resampled held-out error study covering the
FULL estimator suite (orders 1/2/4, anchored GP, optimized GP).

Permutation held-out: at each sampled frame pair, ``n_perms`` random 25%
subsets of each neighbourhood are held out (the same subsets for every
estimator, so comparisons are paired); each estimator is fitted on the
rest and scored by RMS prediction error on the held-out displacements.
The spread across permutations gives the ECDF uncertainty band.

Usage:
    python scripts/export_paper_figure_data.py <config.yaml> <board.npz>
        [--n-perms 20] [--interval-stride 24] [--out PATH.npz]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from turtle_estimator_analysis import pair_displacements  # noqa: E402

SUITE_ALL = ("order_1", "order_2", "order_4", "anchored_gp", "optimized_gp")
RIDGE_LAM = 1.0e-6
HOLD_FRACTION = 0.25


def _gp_predict(dx0_fit, dx1_fit, dx0_val, *, sigma, lam, family):
    """Anchored-GP posterior mean at held-out points (identity prior)."""
    from lgr.regression.batched import (
        _anchored_cross_kernel,
        batched_anchored_gp_deformation,
    )

    fit = batched_anchored_gp_deformation(
        dx0_fit, dx1_fit, kernel_length_scale=sigma, ridge=lam,
        kernel=family, return_coefficients=True)
    h = np.where(np.isfinite(fit["length_scale"]) & (fit["length_scale"] > 0),
                 fit["length_scale"], 1.0)
    k_cross = _anchored_cross_kernel(
        dx0_val / h[:, None, None], dx0_fit / h[:, None, None],
        kernel=family, kernel_length_scale=sigma, signal_variance=1.0)
    predicted = np.einsum("nqk,nkd->nqd", k_cross,
                          np.nan_to_num(fit["alpha"])) + dx0_val
    return predicted, fit["valid"]


def permutation_heldout(win, observed, intervals, k, n_perms, seed=1234):
    """scores[name] -> (n_perms, n_pooled) held-out RMS arrays."""
    from lgr.regression.batched import (
        batched_optimized_gp_deformation,
        batched_polynomial_deformation,
        polynomial_terms,
    )

    rng = np.random.default_rng(seed)
    n_hold = max(2, int(round(HOLD_FRACTION * k)))
    scores = {name: [[] for _ in range(n_perms)] for name in SUITE_ALL}

    for j in intervals:
        _, dx0, dx1 = pair_displacements(win, observed, j, k)
        if dx0 is None:
            continue
        for perm in range(n_perms):
            hold_idx = rng.choice(k, size=n_hold, replace=False)
            hold = np.zeros(k, dtype=bool)
            hold[hold_idx] = True
            f0, f1 = dx0[:, ~hold], dx1[:, ~hold]
            v0, v1 = dx0[:, hold], dx1[:, hold]

            for order in (1, 2, 4):
                fit = batched_polynomial_deformation(
                    f0, f1, order=order, ridge=RIDGE_LAM)
                h = np.where(np.isfinite(fit["length_scale"])
                             & (fit["length_scale"] > 0),
                             fit["length_scale"], 1.0)
                exponents = np.asarray(polynomial_terms(2, order), dtype=int)
                xi = v0 / h[:, None, None]
                psi = np.prod(
                    xi[:, :, None, :] ** exponents[None, None, :, :], axis=3)
                predicted = np.einsum("nqp,npd->nqd", psi,
                                      np.nan_to_num(fit["coefficients"]))
                rms = np.sqrt(np.mean(
                    np.sum((v1 - predicted) ** 2, axis=2), axis=1))
                scores[f"order_{order}"][perm].append(
                    np.where(fit["valid"], rms, np.nan))

            predicted, valid = _gp_predict(f0, f1, v0, sigma=1.0,
                                           lam=1.0e-10, family="rbf")
            rms = np.sqrt(np.mean(
                np.sum((v1 - predicted) ** 2, axis=2), axis=1))
            scores["anchored_gp"][perm].append(np.where(valid, rms, np.nan))

            # Optimized GP: hyperparameters selected on the FIT subset, then
            # the winning kernel per neighbourhood predicts the external
            # holdout (grouped refits, mirroring the library's own pattern).
            opt = batched_optimized_gp_deformation(f0, f1)
            n = f0.shape[0]
            rms = np.full(n, np.nan)
            keys = {(str(opt["chosen_kernel"][i]),
                     float(opt["chosen_sigma"][i]),
                     float(opt["chosen_lambda"][i]))
                    for i in range(n) if opt["valid"][i]}
            for family, sigma, lam in keys:
                group = np.array([
                    opt["valid"][i]
                    and str(opt["chosen_kernel"][i]) == family
                    and float(opt["chosen_sigma"][i]) == sigma
                    and float(opt["chosen_lambda"][i]) == lam
                    for i in range(n)])
                if not group.any():
                    continue
                predicted, valid = _gp_predict(
                    f0[group], f1[group], v0[group],
                    sigma=sigma, lam=lam, family=family)
                grms = np.sqrt(np.mean(
                    np.sum((v1[group] - predicted) ** 2, axis=2), axis=1))
                rms[group] = np.where(valid, grms, np.nan)
            scores["optimized_gp"][perm].append(rms)

    out = {}
    for name, perms in scores.items():
        if perms and perms[0]:
            out[name] = np.stack([np.concatenate(chunks) for chunks in perms])
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("board", type=Path)
    parser.add_argument("--n-perms", type=int, default=20)
    parser.add_argument("--interval-stride", type=int, default=24)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    import cv2

    from semantic_kinematics.config import load_config
    from semantic_kinematics.runtime import setup_logging

    setup_logging(verbose=True)
    config = load_config(args.config)
    board = np.load(args.board, allow_pickle=False)
    fps = float(board["fps"])
    t0 = float(board["t0"])
    window = float(board["window"])
    f0 = int(round(t0 * fps))
    f1 = f0 + int(round(window * fps))
    winner = str(board["winner"])

    # Full stitched world tracks, as flat long-format arrays.
    from semantic_kinematics.core.video import VideoSource
    from semantic_kinematics.pipeline import ArtifactStore
    from semantic_kinematics.pipeline.io import load_tracks
    from semantic_kinematics.pipeline.runner import _keys

    with VideoSource(config.video.path,
                     frame_range=config.video.frame_range) as video:
        keys = _keys(config, video.fingerprint)
        frame_shape = video.shape
    store = ArtifactStore(config.artifacts_dir / config.name)
    _, world = load_tracks(
        store.stage_dir("track", keys["track"]) / "tracks.parquet")
    track_id = np.concatenate([
        np.full(len(t), t.track_id, dtype=np.int64) for t in world])
    track_frame = np.concatenate([t.frames for t in world])
    track_xy = np.vstack([t.positions for t in world])
    # Per-sample provenance: False where the stitcher bridged a gap by
    # interpolation. Without it, an analysis selecting tracers "present at
    # every frame" cannot tell a measured persister from a constructed one.
    track_observed = np.concatenate([t.observed_mask for t in world])
    filled = int((~track_observed).sum())
    print(f"{len(world)} world tracks, {len(track_id)} samples, "
          f"{filled} interpolated ({100.0 * filled / len(track_id):.1f}%)")

    flow_mask = cv2.imread(str(config.visualization.flow_mask),
                           cv2.IMREAD_GRAYSCALE) > 0

    win = board["win_positions"]
    observed = board["win_observed"]
    intervals = list(range(0, f1 - f0, args.interval_stride))
    print(f"permutation held-out: {args.n_perms} permutations x "
          f"{len(intervals)} intervals, full suite ...")
    t_start = time.perf_counter()
    held = permutation_heldout(win, observed, intervals, int(board["k"]),
                               args.n_perms)
    print(f"done in {time.perf_counter() - t_start:.1f} s")
    for name, arr in held.items():
        print(f"  {name}: median {np.nanmedian(arr):.4g} m over "
              f"{arr.shape[0]} perms x {arr.shape[1]} scores")

    # Vorticity snapshot at the window start (time-honest construction).
    omega = board[f"{winner}__omega_full"]
    alive0 = observed[:, 0] & observed[:, 1]
    payload = {
        "track_id": track_id, "track_frame": track_frame,
        "track_xy": track_xy, "track_observed": track_observed,
        "flow_mask": flow_mask.astype(np.uint8),
        "homography": np.array(config.calibration.homography_matrix,
                               dtype=np.float64),
        "world_y_up": np.array(config.calibration.world_y_up),
        "frame_shape": np.array(frame_shape), "fps": fps,
        "t0": t0, "window": window, "k": int(board["k"]),
        "winner": winner,
        "x0": board["x0"],
        "ftle": board[f"{winner}__ftle"],
        "lavd": board[f"{winner}__lavd"],
        "ridge_is_ridge": board["ridge_is_ridge"],
        "vortex_label": board["vortex_label"],
        "n_hulls": board["n_hulls"],
        "x_snap": win[alive0, 0, :],
        "vort_snap": omega[alive0, 0],
        "heldout_names": np.array(list(held)),
    }
    for i in range(int(board["n_hulls"])):
        payload[f"hull_{i}"] = board[f"hull_{i}"]
    for name, arr in held.items():
        payload[f"heldout__{name}"] = arr

    out = args.out or (REPO.parent / "artifacts" / "turtle_ponds" /
                       "turtle_ponds_figure_data.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **payload)
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
