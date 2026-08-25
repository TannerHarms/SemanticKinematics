"""World-space trajectory figures.

Reproduces the style of the 2024 TurtlePonds trajectory plots: tracks drawn
as polylines colored by globally normalized time, over a world-space map of
the flow region — flow-mask interior white, everything else gray, with the
mask boundary and the calibrated image footprint outlined in black.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import PathPatch, Polygon
from matplotlib.path import Path as MplPath

from semantic_kinematics.core.calibration import CalibrationModel
from semantic_kinematics.core.tracks import TrackSet

__all__ = ["plot_world_trajectories"]

logger = logging.getLogger("semantic_kinematics.viz")

_BACKGROUND_GRAY = "#c9c9c9"


def _footprint_world(calibration: CalibrationModel,
                     frame_shape: tuple[int, int]) -> np.ndarray:
    """The image boundary in world coordinates (a trapezoid under a homography).

    Edges are densified before transforming: a homography maps straight
    lines to straight lines, but densifying keeps this correct if a lens
    model is ever part of the calibration.
    """
    height, width = frame_shape
    n = 50
    top = np.column_stack([np.linspace(0, width, n), np.zeros(n)])
    right = np.column_stack([np.full(n, float(width)), np.linspace(0, height, n)])
    bottom = np.column_stack([np.linspace(width, 0, n), np.full(n, float(height))])
    left = np.column_stack([np.zeros(n), np.linspace(height, 0, n)])
    boundary = np.vstack([top, right, bottom, left])
    return calibration.sensor_to_world(boundary)


def _mask_paths_world(flow_mask: np.ndarray, calibration: CalibrationModel
                      ) -> tuple[MplPath | None, list[np.ndarray]]:
    """The flow-mask region as one even-odd world-space path plus contours.

    Even-odd filling renders islands (holes in the pond region) gray again
    without contour-hierarchy bookkeeping.
    """
    import cv2

    contours, _ = cv2.findContours(
        flow_mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    world_contours: list[np.ndarray] = []
    for contour in contours:
        points = contour.reshape(-1, 2).astype(np.float64)  # (x, y) sensor
        if len(points) < 3:
            continue
        world_contours.append(calibration.sensor_to_world(points))
    if not world_contours:
        return None, []
    vertices: list[np.ndarray] = []
    codes: list[np.ndarray] = []
    for contour in world_contours:
        closed = np.vstack([contour, contour[:1]])
        vertices.append(closed)
        code = np.full(len(closed), MplPath.LINETO, dtype=np.uint8)
        code[0] = MplPath.MOVETO
        code[-1] = MplPath.CLOSEPOLY
        codes.append(code)
    path = MplPath(np.vstack(vertices), np.concatenate(codes))
    return path, world_contours


def plot_world_trajectories(
    tracks: TrackSet,
    calibration: CalibrationModel,
    frame_shape: tuple[int, int],
    *,
    flow_mask: np.ndarray | None = None,
    min_length: int = 0,
    flip_y: bool = False,
    cmap: str = "viridis",
    linewidth: float = 1.3,
    figsize: tuple[float, float] = (10.0, 7.5),
    out_path: Path | str | None = None,
    dpi: int = 300,
):
    """Draw world-space trajectories colored by normalized time.

    ``tracks`` must be world-space. ``flip_y`` negates the y-axis for
    display only — the convention of the 2024 figures, whose homography
    world frame was y-down (use it when ``calibration.world_y_up`` is
    false). Returns the matplotlib figure; when ``out_path`` is given,
    saves both ``.png`` (at ``dpi``) and ``.pdf`` with that stem and
    closes the figure.
    """
    if tracks.space != "world":
        raise ValueError(f"expected world-space tracks, got {tracks.space!r}")
    y_sign = np.array([1.0, -1.0]) if flip_y else np.array([1.0, 1.0])

    frames_all = [t.frames for t in tracks if len(t) >= max(min_length, 2)]
    if not frames_all:
        raise ValueError("no tracks to plot after the min_length filter")
    t0 = min(f[0] for f in frames_all) / tracks.frame_rate
    tmax = max(f[-1] for f in frames_all) / tracks.frame_rate
    span = max(tmax - t0, 1e-12)

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_facecolor(_BACKGROUND_GRAY)

    if flow_mask is not None:
        mask_path, contours = _mask_paths_world(flow_mask, calibration)
        if mask_path is not None:
            if flip_y:
                mask_path = MplPath(mask_path.vertices * y_sign,
                                    mask_path.codes)
                contours = [c * y_sign for c in contours]
            ax.add_patch(PathPatch(mask_path, facecolor="white",
                                   edgecolor="none", zorder=0.5))
            for contour in contours:
                ax.plot(np.append(contour[:, 0], contour[0, 0]),
                        np.append(contour[:, 1], contour[0, 1]),
                        color="black", linewidth=1.8, zorder=3)

    footprint = _footprint_world(calibration, frame_shape) * y_sign
    ax.add_patch(Polygon(footprint, closed=True, facecolor="none",
                         edgecolor="black", linewidth=1.8, zorder=3))

    segments: list[np.ndarray] = []
    seg_values: list[np.ndarray] = []
    n_plotted = 0
    for track in tracks:
        if len(track) < max(min_length, 2):
            continue
        points = track.positions * y_sign
        times = track.frames / tracks.frame_rate
        segs = np.stack([points[:-1], points[1:]], axis=1)
        mid = (times[:-1] + times[1:]) / 2.0
        segments.append(segs)
        seg_values.append((mid - t0) / span)
        n_plotted += 1
    collection = LineCollection(
        np.concatenate(segments), cmap=cmap,
        norm=matplotlib.colors.Normalize(0.0, 1.0),
        linewidths=linewidth, capstyle="round", zorder=2,
    )
    collection.set_array(np.concatenate(seg_values))
    ax.add_collection(collection)

    pad_x = 0.06 * (footprint[:, 0].max() - footprint[:, 0].min())
    pad_y = 0.06 * (footprint[:, 1].max() - footprint[:, 1].min())
    ax.set_xlim(footprint[:, 0].min() - pad_x, footprint[:, 0].max() + pad_x)
    ax.set_ylim(footprint[:, 1].min() - pad_y, footprint[:, 1].max() + pad_y)
    ax.set_aspect("equal")
    ax.set_xlabel("x position (m)", fontsize=13)
    ax.set_ylabel("y position (m)", fontsize=13)

    colorbar = fig.colorbar(collection, ax=ax, fraction=0.04, pad=0.02)
    colorbar.set_label(r"$\dfrac{t - t_0}{t_{max} - t_0}$", fontsize=14,
                       rotation=90, labelpad=12)

    logger.info("plotted %d trajectories (t0=%.2f s, tmax=%.2f s)",
                n_plotted, t0, tmax)

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path.with_suffix(".png"), dpi=dpi,
                    bbox_inches="tight")
        fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
        plt.close(fig)
        logger.info("saved %s (.png and .pdf)", out_path.with_suffix(""))
    return fig
