"""World-space interpolated field maps with tracer overlays.

The paper-1 prototype figures: a metric field (vorticity, LAVD, ...)
RBF-interpolated from scattered tracer estimates over the flow region,
pinned to zero along the wetted flow-mask boundary (solid banks and
islands) but NOT along the frame edges (the flow continues out of view
there), with the tracers themselves drawn on top colored by their own
estimated values, and optional highlight rings for tracers inside
Lagrangian vortices or on FTLE ridges.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from semantic_kinematics.core.calibration import CalibrationModel
from semantic_kinematics.viz.trajectories import (
    _BACKGROUND_GRAY,
    _footprint_world,
    _mask_paths_world,
)

__all__ = ["mask_boundary_world", "plot_field_map"]

logger = logging.getLogger("semantic_kinematics.viz")


def _world_to_sensor(calibration: CalibrationModel,
                     points_world: np.ndarray) -> np.ndarray:
    """Inverse of a homography-only calibration (no lens model)."""
    import cv2

    if calibration.camera_matrix is not None:
        raise NotImplementedError(
            "world->sensor inversion is implemented for homography-only "
            "calibrations"
        )
    points = np.asarray(points_world, dtype=np.float64)
    if calibration.world_y_up:
        points = points * np.array([1.0, -1.0])
    if calibration.homography is None:
        return points.copy()
    if calibration.rotation.shape[0] == 3:
        homography = calibration.rotation @ calibration.homography
        points = points - calibration.translation
    else:
        rotation_inverse = np.linalg.inv(calibration.rotation)
        points = points @ rotation_inverse + calibration.translation
        homography = calibration.homography
    inverse = np.linalg.inv(homography)
    return cv2.perspectiveTransform(
        points.reshape(-1, 1, 2), inverse
    ).reshape(-1, 2)


def mask_boundary_world(
    flow_mask: np.ndarray,
    calibration: CalibrationModel,
    *,
    stride: int = 6,
) -> np.ndarray:
    """World coordinates of wetted pixels adjacent to the solid boundary.

    Frame-border pixels are excluded: the flow-region edge that coincides
    with the image edge is a viewport limit, not a physical wall, so the
    field must not be pinned to zero there.
    """
    import cv2

    mask = flow_mask.astype(bool)
    interior = cv2.erode(
        mask.astype(np.uint8), np.ones((3, 3), np.uint8)
    ).astype(bool)
    boundary = mask & ~interior
    boundary[0, :] = boundary[-1, :] = False
    boundary[:, 0] = boundary[:, -1] = False
    rows, cols = np.nonzero(boundary)
    if rows.size == 0:
        return np.empty((0, 2))
    keep = slice(None, None, max(1, stride))
    sensor_xy = np.column_stack([cols[keep], rows[keep]]).astype(np.float64)
    return calibration.sensor_to_world(sensor_xy)


def interpolate_field_world(
    positions_world: np.ndarray,
    values: np.ndarray,
    calibration: CalibrationModel,
    flow_mask: np.ndarray,
    *,
    grid_shape: tuple[int, int] = (540, 760),
    boundary_stride: int = 6,
    rbf_kernel: str = "linear",
    rbf_smoothing: float = 0.02,
    rbf_neighbors: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """RBF-interpolate scattered values onto a world grid over the flow region.

    Returns ``(grid_x (nx,), grid_y (ny,), field (ny, nx))`` with NaN
    outside the flow region. Zero-valued pin points along the wetted solid
    boundary make every field die out where it touches a masked pixel.
    """
    from scipy.interpolate import RBFInterpolator

    finite = np.isfinite(values)
    points = positions_world[finite]
    sample_values = values[finite]
    if len(points) < 4:
        raise ValueError("not enough finite tracer values to interpolate")

    pins = mask_boundary_world(flow_mask, calibration, stride=boundary_stride)
    sources = np.vstack([points, pins])
    targets = np.concatenate([sample_values, np.zeros(len(pins))])

    footprint = _footprint_world(calibration, flow_mask.shape)
    ny, nx = grid_shape
    grid_x = np.linspace(footprint[:, 0].min(), footprint[:, 0].max(), nx)
    grid_y = np.linspace(footprint[:, 1].min(), footprint[:, 1].max(), ny)
    mesh_x, mesh_y = np.meshgrid(grid_x, grid_y)
    grid_world = np.column_stack([mesh_x.ravel(), mesh_y.ravel()])

    grid_sensor = _world_to_sensor(calibration, grid_world)
    col = np.round(grid_sensor[:, 0]).astype(int)
    row = np.round(grid_sensor[:, 1]).astype(int)
    height, width = flow_mask.shape
    inside = (row >= 0) & (row < height) & (col >= 0) & (col < width)
    in_flow = np.zeros(len(grid_world), dtype=bool)
    in_flow[inside] = flow_mask[row[inside], col[inside]]

    field = np.full(len(grid_world), np.nan)
    if in_flow.any():
        interpolator = RBFInterpolator(
            sources, targets, kernel=rbf_kernel, smoothing=rbf_smoothing,
            neighbors=min(rbf_neighbors, len(sources)),
        )
        field[in_flow] = interpolator(grid_world[in_flow])
    logger.info(
        "interpolated %d tracers + %d boundary pins onto %d in-flow grid "
        "nodes", len(points), len(pins), int(in_flow.sum()),
    )
    return grid_x, grid_y, field.reshape(ny, nx)


def plot_field_map(
    positions_world: np.ndarray,
    values: np.ndarray,
    calibration: CalibrationModel,
    flow_mask: np.ndarray,
    *,
    label: str,
    cmap: str = "bwr",
    clim: tuple[float, float] | None = None,
    vortex_mask: np.ndarray | None = None,
    ridge_mask: np.ndarray | None = None,
    vortex_boundaries: list[np.ndarray] | None = None,
    highlight_positions: np.ndarray | None = None,
    flip_y: bool = False,
    title: str | None = None,
    tracer_size: float = 14.0,
    figsize: tuple[float, float] = (10.0, 7.5),
    grid_shape: tuple[int, int] = (540, 760),
    rbf_options: dict | None = None,
    out_path: Path | str | None = None,
    dpi: int = 300,
):
    """Interpolated field + tracers colored by their estimated values.

    ``vortex_mask`` / ``ridge_mask`` are per-tracer booleans; flagged
    tracers get highlight rings (black = vortex, magenta = ridge). They
    align with ``highlight_positions`` when given (the composed-tracer
    subset can differ from the field tracers), else with ``positions_world``.
    ``vortex_boundaries`` are optional world-space polylines drawn as the
    vortex outlines.
    """
    y_sign = np.array([1.0, -1.0]) if flip_y else np.array([1.0, 1.0])
    grid_x, grid_y, field = interpolate_field_world(
        positions_world, values, calibration, flow_mask,
        grid_shape=grid_shape, **(rbf_options or {}),
    )
    if clim is None:
        finite = values[np.isfinite(values)]
        span = float(np.nanpercentile(np.abs(finite), 98))
        clim = (-span, span)
    norm = matplotlib.colors.Normalize(clim[0], clim[1])

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_facecolor(_BACKGROUND_GRAY)

    plot_y = -grid_y if flip_y else grid_y
    ax.pcolormesh(grid_x, plot_y, field, cmap=cmap, norm=norm,
                  shading="auto", zorder=1)

    from matplotlib.path import Path as MplPath

    mask_path, contours = _mask_paths_world(flow_mask, calibration)
    if mask_path is not None:
        if flip_y:
            mask_path = MplPath(mask_path.vertices * y_sign, mask_path.codes)
            contours = [c * y_sign for c in contours]
        for contour in contours:
            ax.plot(np.append(contour[:, 0], contour[0, 0]),
                    np.append(contour[:, 1], contour[0, 1]),
                    color="black", linewidth=1.6, zorder=4)
    from matplotlib.patches import Polygon

    footprint = _footprint_world(calibration, flow_mask.shape) * y_sign
    ax.add_patch(Polygon(footprint, closed=True, facecolor="none",
                         edgecolor="black", linewidth=1.6, zorder=4))

    finite = np.isfinite(values)
    pts = positions_world * y_sign
    ax.scatter(pts[finite, 0], pts[finite, 1], c=values[finite], cmap=cmap,
               norm=norm, s=tracer_size, edgecolors="#333333",
               linewidths=0.3, zorder=5)

    handles = []
    ring_pts = (highlight_positions * y_sign
                if highlight_positions is not None else pts)
    ring_ok = (np.ones(len(ring_pts), dtype=bool)
               if highlight_positions is not None else finite)
    if vortex_mask is not None and vortex_mask.any():
        sel = vortex_mask & ring_ok
        ax.scatter(ring_pts[sel, 0], ring_pts[sel, 1], facecolors="none",
                   edgecolors="black", linewidths=1.4,
                   s=tracer_size * 4.5, zorder=6)
        handles.append(Line2D([], [], marker="o", linestyle="none",
                              markerfacecolor="none", markeredgecolor="black",
                              markeredgewidth=1.4, markersize=9,
                              label="vortex (LAVD criterion)"))
    if ridge_mask is not None and ridge_mask.any():
        sel = ridge_mask & ring_ok
        ax.scatter(ring_pts[sel, 0], ring_pts[sel, 1], facecolors="none",
                   edgecolors="magenta", linewidths=1.4, marker="D",
                   s=tracer_size * 4.0, zorder=6)
        handles.append(Line2D([], [], marker="D", linestyle="none",
                              markerfacecolor="none",
                              markeredgecolor="magenta",
                              markeredgewidth=1.4, markersize=8,
                              label="FTLE ridge (jet criterion)"))
    if vortex_boundaries:
        for boundary in vortex_boundaries:
            closed = np.vstack([boundary, boundary[:1]]) * y_sign
            ax.plot(closed[:, 0], closed[:, 1], color="black",
                    linewidth=2.2, linestyle="--", zorder=6)
    if handles:
        ax.legend(handles=handles, loc="upper right", framealpha=0.9,
                  fontsize=10)

    pad_x = 0.06 * (footprint[:, 0].max() - footprint[:, 0].min())
    pad_y = 0.06 * (footprint[:, 1].max() - footprint[:, 1].min())
    ax.set_xlim(footprint[:, 0].min() - pad_x, footprint[:, 0].max() + pad_x)
    ax.set_ylim(footprint[:, 1].min() - pad_y, footprint[:, 1].max() + pad_y)
    ax.set_aspect("equal")
    ax.set_xlabel("x position (m)", fontsize=13)
    ax.set_ylabel("y position (m)", fontsize=13)
    if title:
        ax.set_title(title, fontsize=12, loc="left")

    mappable = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
    colorbar = fig.colorbar(mappable, ax=ax, fraction=0.04, pad=0.02)
    colorbar.set_label(label, fontsize=13)

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path.with_suffix(".png"), dpi=dpi,
                    bbox_inches="tight")
        fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
        plt.close(fig)
        logger.info("saved %s (.png and .pdf)", out_path.with_suffix(""))
    return fig
