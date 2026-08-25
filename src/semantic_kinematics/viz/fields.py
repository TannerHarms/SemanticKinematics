"""World-space metric field overlays and the legacy colormap-limit statistics.

The legacy ``interpolate_metric_field`` transformed *every* pixel of *every*
frame through the calibration in one giant array and rebuilt the calibration
matrices from the parameter dict on each call. This port keeps the same
mathematics — RBF interpolation of the particle metric values in world
space, evaluated at each pixel's world coordinate — but streams the pixel
grid through :meth:`CalibrationModel.sensor_to_world` in row blocks so a 4K
frame never materializes a second copy of itself, and takes the calibration
from the :class:`~semantic_kinematics.viz.render.RenderContext`.

``auto_clim`` ports the ``prepare_colormaps`` auto-fill statistics exactly;
see its docstring for the metric table.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np
from matplotlib.colors import Normalize
from scipy.interpolate import RBFInterpolator

if TYPE_CHECKING:
    from semantic_kinematics.viz.render import RenderContext

__all__ = ["apply_field_overlay", "auto_clim", "default_cmap", "rbf_interpolate"]

logger = logging.getLogger("semantic_kinematics.viz")

#: The only RBFInterpolator options the config may set (legacy ``RBF_interp``).
_RBF_OPTION_KEYS = ("kernel", "smoothing", "neighbors", "epsilon")

#: Legacy ``prepare_colormaps`` default colormap per metric. The legacy
#: metric key for vorticity was ``"vorticity"``; the modern config uses
#: ``"vort"``, so both are accepted.
_DEFAULT_CMAPS = {
    "lavd": "gray2cool",
    "dra": "highContrast_b2r_white",
    "ftle": "gray2hot",
    "vorticity": "bwr",
    "vort": "bwr",
}

#: Row-block height for streaming the pixel grid through the calibration.
_ROW_BLOCK = 128


def _rbf_options(field_interpolation: dict[str, Any]) -> dict[str, Any]:
    """Filter config options down to the non-None RBFInterpolator kwargs."""
    unknown = set(field_interpolation) - set(_RBF_OPTION_KEYS)
    if unknown:
        raise ValueError(
            f"unknown field_interpolation option(s) {sorted(unknown)}; "
            f"allowed: {list(_RBF_OPTION_KEYS)}"
        )
    return {
        key: value
        for key, value in field_interpolation.items()
        if value is not None
    }


def rbf_interpolate(
    positions_world: np.ndarray,
    values: np.ndarray,
    query_world: np.ndarray,
    options: dict[str, Any],
) -> np.ndarray:
    """RBF-interpolate metric ``values`` at ``query_world`` (legacy ``RBF_interp``).

    ``options`` is ``VisualizationConfig.field_interpolation``; only non-None
    entries of kernel/smoothing/neighbors/epsilon reach scipy, so an absent
    key falls back to scipy's own default rather than a hidden legacy one.
    """
    rbf = RBFInterpolator(positions_world, values, **_rbf_options(options))
    return rbf(query_world)


def apply_field_overlay(image: np.ndarray, ctx: RenderContext) -> np.ndarray:
    """Blend a colormapped world-space metric field into the working buffer.

    Port of legacy ``interpolate_metric_field``: fit an RBF to the valid
    (non-NaN) particle values in world coordinates, evaluate it at every
    pixel's world coordinate, colormap with ``ctx.cmap``/``ctx.clim``, and
    blend at the legacy 0.7 image / 0.3 field weights. Pixels outside
    ``ctx.flow_mask`` are left bit-exact (the legacy alpha-0 trick made the
    blend a no-op there; here it is an explicit pass-through).
    """
    height, width = image.shape[:2]
    if ctx.flow_mask is not None:
        mask = np.asarray(ctx.flow_mask, dtype=bool)
        if mask.shape != (height, width):
            raise ValueError(
                f"flow_mask shape {mask.shape} does not match frame "
                f"({height}, {width})"
            )
    else:
        mask = np.ones((height, width), dtype=bool)

    values = np.asarray(ctx.values[ctx.metric], dtype=np.float64).ravel()
    keep = ~np.isnan(values)
    if not keep.any():
        logger.warning(
            "field_overlay: no valid %r values in frame %d; skipping",
            ctx.metric, ctx.frame_index,
        )
        return image
    positions_world = ctx.calibration.sensor_to_world(ctx.positions_xy[keep])

    rbf = RBFInterpolator(
        positions_world, values[keep], **_rbf_options(ctx.config.field_interpolation)
    )

    # Evaluate the field at every pixel's world coordinate, in row blocks so
    # the (H*W, 2) coordinate array never exists all at once.
    field = np.empty((height, width), dtype=np.float64)
    cols = np.arange(width, dtype=np.float64)
    for row0 in range(0, height, _ROW_BLOCK):
        row1 = min(row0 + _ROW_BLOCK, height)
        rows = np.arange(row0, row1, dtype=np.float64)
        yy, xx = np.meshgrid(rows, cols, indexing="ij")
        block_xy = np.column_stack((xx.ravel(), yy.ravel()))
        block_world = ctx.calibration.sensor_to_world(block_xy)
        field[row0:row1] = rbf(block_world).reshape(row1 - row0, width)

    norm = Normalize(vmin=ctx.clim[0], vmax=ctx.clim[1])
    field_rgb = (np.asarray(ctx.cmap(norm(field)))[..., :3] * 255.0).astype(
        np.float32
    )

    out = image.astype(np.float32, copy=True)
    out[mask] = image[mask] * np.float32(0.7) + field_rgb[mask] * np.float32(0.3)
    return out


def auto_clim(
    values: np.ndarray,
    metric: str,
    clim: tuple[float | None, float | None] = (None, None),
) -> tuple[float, float]:
    """Fill unset colormap limits from data statistics (legacy ``prepare_colormaps``).

    Only ``None`` sides of ``clim`` are filled, from the NaN-filtered values:

    ==============  ==========================  =======================
    metric          auto lower                  auto upper
    ==============  ==========================  =======================
    ``lavd``        ``0``                       ``max - 0.25 * std``
    anything else   ``min + 0.25 * std``        ``max - 0.25 * std``
    ==============  ==========================  =======================

    (For reference, the legacy default colormap per metric — see
    :func:`default_cmap` — was ``lavd``: ``gray2cool``, ``dra``:
    ``highContrast_b2r_white``, ``ftle``: ``gray2hot``, ``vorticity``:
    ``bwr``.)
    """
    flat = np.asarray(values, dtype=np.float64).ravel()
    finite = flat[~np.isnan(flat)]
    if finite.size == 0:
        raise ValueError(f"no non-NaN {metric!r} values to derive clim from")
    met_max = float(np.max(finite))
    met_min = float(np.min(finite))
    met_std = float(np.std(finite))

    lo, hi = clim
    if lo is None:
        lo = 0.0 if metric == "lavd" else met_min + 0.25 * met_std
    if hi is None:
        hi = met_max - 0.25 * met_std
    return float(lo), float(hi)


def default_cmap(metric: str) -> str | None:
    """The legacy per-metric colormap, or None for metrics without one.

    Note the legacy ``prepare_colormaps`` *always* overrode the configured
    colormap for the four table metrics (its comment claimed otherwise);
    here the policy is the caller's — apply the table entry only when the
    user set none.
    """
    return _DEFAULT_CMAPS.get(metric)
