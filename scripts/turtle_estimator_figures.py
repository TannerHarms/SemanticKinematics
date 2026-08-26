"""Render the TurtlePonds estimator-comparison board from the analysis npz.

Produces individual figures the user can weigh:
  hero_vorticity   window-mean vorticity field + tracers, winner estimator,
                   vortex members (black rings, dashed hulls) and FTLE-ridge
                   tracers (magenta diamonds) highlighted
  hero_lavd        same construction for LAVD
  suite_ftle       FTLE small multiples across the five-estimator suite
  heldout_ecdf     uniform held-out prediction-error ECDFs (candidates)
  gp_uncertainty   GP posterior FTLE uncertainty at the central interval

Usage:
    python scripts/turtle_estimator_figures.py <config.yaml> <board.npz> [--out DIR]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

SUITE_ORDER = ("order_1", "order_2", "order_4", "anchored_gp", "optimized_gp")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("board", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--t-ref", type=float, default=None,
                        help="snapshot instant (s) for the vorticity map; "
                             "default = window start")
    args = parser.parse_args()

    import cv2
    import matplotlib
    import matplotlib.pyplot as plt
    from lgr.plotting.paper import (
        ESTIMATOR_LABELS,
        estimator_style,
        plot_error_ecdf,
        use_paper_style,
    )

    from semantic_kinematics.config import load_config
    from semantic_kinematics.runtime import setup_logging
    from semantic_kinematics.viz.colormaps import ensure_colormaps
    from semantic_kinematics.viz.field_maps import (
        interpolate_field_world,
        plot_field_map,
    )
    from semantic_kinematics.viz.trajectories import (
        _BACKGROUND_GRAY,
        _footprint_world,
        _mask_paths_world,
    )

    setup_logging(verbose=True)
    ensure_colormaps()
    config = load_config(args.config)
    board = np.load(args.board, allow_pickle=False)
    out_dir = args.out or args.board.parent / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    fps = float(board["fps"])
    winner = str(board["winner"])
    t0 = float(board["t0"])
    window = float(board["window"])
    x0 = board["x0"]
    # Field tracers = every tracer touching the window (no dropout); the
    # composed quantities and highlights live on the persistent subset x0.
    x_field = board["x_field"] if "x_field" in board else x0  # noqa: SIM401 -- NpzFile has no .get()
    calibration = config.calibration.to_model(fps)
    flow_mask = cv2.imread(str(config.visualization.flow_mask),
                           cv2.IMREAD_GRAYSCALE) > 0
    flip = not config.calibration.world_y_up
    hulls = [board[f"hull_{i}"] for i in range(int(board["n_hulls"]))]
    vortex_mask = board["vortex_label"] >= 0
    ridge_mask = board["ridge_is_ridge"]
    subtitle = (f"{ESTIMATOR_LABELS.get(winner, winner)}, "
                f"t ∈ [{t0:.0f}, {t0 + window:.0f}] s, "
                f"k = {int(board['k'])}")

    # Vorticity is instantaneous, so the map is a true snapshot: tracers
    # alive across one frame pair, at their positions at that instant,
    # colored by their instantaneous vorticity. A static map must never mix
    # observation times — fragment chains would paint spurious dotted paths.
    if "win_positions" in board:
        win = board["win_positions"]
        observed = board["win_observed"]
        omega = board[f"{winner}__omega_full"]
        n_steps = omega.shape[1]
        j_ref = (0 if args.t_ref is None
                 else int(np.clip(round((args.t_ref - t0) * fps), 0,
                                  n_steps - 1)))
        alive_ref = observed[:, j_ref] & observed[:, j_ref + 1]
        x_snap = win[alive_ref, j_ref, :]
        vort_snap = omega[alive_ref, j_ref]
        t_ref = t0 + j_ref / fps
        print(f"vorticity snapshot at t = {t_ref:.2f} s: "
              f"{int(np.isfinite(vort_snap).sum())} tracers")
        plot_field_map(
            x_snap, vort_snap, calibration, flow_mask,
            label=r"vorticity $\omega$ (1/s)", cmap="bwr",
            clim=(-0.4, 0.4), vortex_mask=vortex_mask, ridge_mask=ridge_mask,
            vortex_boundaries=hulls, highlight_positions=x0, flip_y=flip,
            title=f"Vorticity at t = {t_ref:.1f} s — {subtitle}",
            out_path=out_dir / "hero_vorticity",
        )
    else:  # older analysis files: window-mean fallback, mixed-time positions
        plot_field_map(
            x_field, board[f"{winner}__vort_mean"], calibration, flow_mask,
            label=r"window-mean vorticity $\omega$ (1/s)", cmap="bwr",
            clim=(-0.4, 0.4), vortex_mask=vortex_mask, ridge_mask=ridge_mask,
            vortex_boundaries=hulls, highlight_positions=x0, flip_y=flip,
            title=f"Vorticity — {subtitle}", tracer_size=8.0,
            out_path=out_dir / "hero_vorticity",
        )

    lavd = board[f"{winner}__lavd"]
    lavd_hi = float(np.nanpercentile(lavd[np.isfinite(lavd)], 98))
    plot_field_map(
        x0, lavd, calibration, flow_mask,
        label="LAVD (1/s)", cmap="gray2hot", clim=(0.0, lavd_hi),
        vortex_mask=vortex_mask, ridge_mask=ridge_mask,
        vortex_boundaries=hulls, flip_y=flip,
        title=f"LAVD — {subtitle}",
        out_path=out_dir / "hero_lavd",
    )

    # --- FTLE small multiples across the suite -------------------------------
    ftle_all = np.concatenate([
        board[f"{name}__ftle"][np.isfinite(board[f"{name}__ftle"])]
        for name in SUITE_ORDER
    ])
    clim = (0.0, float(np.nanpercentile(ftle_all, 98)))
    norm = matplotlib.colors.Normalize(*clim)
    y_sign = np.array([1.0, -1.0]) if flip else np.array([1.0, 1.0])
    footprint = _footprint_world(calibration, flow_mask.shape) * y_sign
    from matplotlib.patches import Polygon

    mask_path, contours = _mask_paths_world(flow_mask, calibration)
    if flip and mask_path is not None:
        contours = [c * y_sign for c in contours]

    fig, axes = plt.subplots(1, len(SUITE_ORDER), figsize=(22, 4.6),
                             sharex=True, sharey=True)
    for ax, name in zip(axes, SUITE_ORDER, strict=True):
        ax.set_facecolor(_BACKGROUND_GRAY)
        values = board[f"{name}__ftle"]
        try:
            gx, gy, field = interpolate_field_world(
                x0, values, calibration, flow_mask, grid_shape=(270, 380))
            ax.pcolormesh(gx, -gy if flip else gy, field, cmap="gray2hot",
                          norm=norm, shading="auto", zorder=1)
        except ValueError:
            pass
        finite = np.isfinite(values)
        pts = x0 * y_sign
        ax.scatter(pts[finite, 0], pts[finite, 1], c=values[finite],
                   cmap="gray2hot", norm=norm, s=5, edgecolors="#333333",
                   linewidths=0.2, zorder=3)
        for contour in contours:
            ax.plot(np.append(contour[:, 0], contour[0, 0]),
                    np.append(contour[:, 1], contour[0, 1]),
                    color="black", linewidth=0.9, zorder=4)
        ax.add_patch(Polygon(footprint, closed=True, facecolor="none",
                             edgecolor="black", linewidth=0.9, zorder=4))
        ax.set_aspect("equal")
        ax.set_title(
            f"{ESTIMATOR_LABELS.get(name, name)}  "
            f"(valid {board[f'{name}__valid_fine'].mean():.0%})",
            fontsize=11, loc="left",
        )
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"FTLE across the estimator suite — t ∈ "
                 f"[{t0:.0f}, {t0 + window:.0f}] s", fontsize=13, x=0.12,
                 ha="left")
    mappable = matplotlib.cm.ScalarMappable(norm=norm, cmap="gray2hot")
    fig.colorbar(mappable, ax=axes, fraction=0.02, pad=0.01,
                 label="FTLE (1/s)")
    fig.savefig(out_dir / "suite_ftle.png", dpi=250, bbox_inches="tight")
    fig.savefig(out_dir / "suite_ftle.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- held-out ECDF -------------------------------------------------------
    use_paper_style()
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    candidates = [str(c) for c in board["candidates"]]
    for name in candidates:
        scores = board[f"heldout__{name}"]
        style = estimator_style(name)
        fraction = plot_error_ecdf(
            ax, scores.ravel(), color=style["color"],
            label=ESTIMATOR_LABELS.get(name, name),
            n_attempted=scores.size, linestyle=style["linestyle"],
            linewidth=1.8, zorder=style["zorder"],
        )
        print(f"{name}: median held-out "
              f"{np.nanmedian(scores):.4g} m, valid {fraction:.0%}")
    ax.set_xscale("log")
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("held-out prediction RMS (m)")
    ax.set_ylabel("fraction of neighbourhoods")
    ax.set_title("Held-out prediction error (stratified 25% holdout)",
                 loc="left")
    ax.legend(loc="lower right")
    fig.savefig(out_dir / "heldout_ecdf.png", dpi=250, bbox_inches="tight")
    fig.savefig(out_dir / "heldout_ecdf.pdf", bbox_inches="tight")
    plt.close(fig)
    matplotlib.rcdefaults()

    # --- GP posterior uncertainty map ---------------------------------------
    sigma = board["sigma_ftle_mid"]
    x_sigma = board["x_mid"] if "x_mid" in board else x0  # noqa: SIM401 -- NpzFile has no .get()
    if np.isfinite(sigma).sum() >= 4:
        hi = float(np.nanpercentile(sigma[np.isfinite(sigma)], 98))
        plot_field_map(
            x_sigma, sigma, calibration, flow_mask,
            label=r"GP posterior FTLE uncertainty $\sigma_\mathrm{FTLE}$ (1/s)",
            cmap="viridis", clim=(0.0, hi), flip_y=flip,
            title=f"GP uncertainty (central interval) — {subtitle}",
            out_path=out_dir / "gp_uncertainty",
        )

    print(f"figures in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
