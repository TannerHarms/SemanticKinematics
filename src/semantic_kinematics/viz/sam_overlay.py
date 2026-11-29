"""SAM point-prompt mask overlays for the ``sam_masks`` renderer.

The legacy pipeline ran SAM inline in ``Viz/viz.py``/``SAM/SAMutils.py``:
one point prompt per tracked particle, discard oversized masks as background
grabs, then paint each surviving mask in the particle's metric color. This
module ports exactly that flow but receives a *ready* SAM model/predictor —
building and downloading checkpoints belongs to the model registry, and
``segment_anything`` itself is imported lazily so the base install (without
Segment Anything) can import and use every other renderer.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np
from skimage.segmentation import find_boundaries

from semantic_kinematics.viz.colormaps import value_to_rgb

if TYPE_CHECKING:
    from semantic_kinematics.viz.render import RenderContext

__all__ = ["apply_sam_overlay", "make_predictor", "predict_point_mask"]

logger = logging.getLogger("semantic_kinematics.viz")

_SAM_INSTALL_HINT = (
    "segment_anything is not installed; SAM mask overlays need it installed "
    "separately: pip install "
    "git+https://github.com/facebookresearch/segment-anything.git"
)


def _sam_predictor_cls():
    """Lazy import of SamPredictor, with an actionable error when absent."""
    try:
        from segment_anything import SamPredictor
    except ImportError as err:
        raise ImportError(_SAM_INSTALL_HINT) from err
    return SamPredictor


def make_predictor(sam_model: Any, image_rgb: np.ndarray) -> Any:
    """Bind a SAM model to one frame (legacy ``set_predictor_for_image``).

    ``set_image`` runs the (expensive) image encoder once; the returned
    predictor then answers any number of point prompts on that frame.
    """
    predictor = _sam_predictor_cls()(sam_model)
    predictor.set_image(np.asarray(image_rgb))
    return predictor


def predict_point_mask(
    predictor: Any, point_xy: np.ndarray
) -> tuple[np.ndarray, float]:
    """One single-output foreground point prompt (legacy ``predict_mask``).

    Returns the ``(H, W)`` boolean mask and its score.
    """
    point = np.asarray(point_xy, dtype=np.float64).reshape(1, 2)
    masks, scores, _ = predictor.predict(
        point_coords=point,
        point_labels=np.array([1]),
        multimask_output=False,
    )
    return np.squeeze(np.asarray(masks)).astype(bool), float(np.squeeze(scores))


def _paint_mask(
    image: np.ndarray, mask: np.ndarray, color_rgb: np.ndarray
) -> np.ndarray:
    """Blend one colored mask into the buffer (legacy ``show_mask``).

    The legacy weights are kept: 0.4 image + 0.6 mask-colored image, with
    the mask's (thick) boundary painted black.
    """
    color = np.asarray(color_rgb, dtype=np.float32)
    masked = np.where(mask[..., None], color, image).astype(np.float32)
    out = image * np.float32(0.4) + masked * np.float32(0.6)
    out[find_boundaries(mask)] = 0.0
    return out


def apply_sam_overlay(image: np.ndarray, ctx: RenderContext) -> np.ndarray:
    """Segment each valid particle and paint its mask in metric color.

    Port of legacy ``identify_masks`` + ``plot_masks`` (slow path): for every
    particle with a non-NaN value of ``ctx.metric``, prompt SAM at the
    particle position, discard masks whose pixel area exceeds
    ``ctx.config.mask_size_threshold`` (background grabs), and blend the
    rest via :func:`_paint_mask`.
    """
    if ctx.sam_predictor is None:
        logger.warning(
            "sam overlay skipped for frame %d: no SAM predictor", ctx.frame_index
        )
        return image

    values = np.asarray(ctx.values[ctx.metric], dtype=np.float64).ravel()
    keep = ~np.isnan(values)
    positions = ctx.positions_xy[keep]
    values = values[keep]

    threshold = int(ctx.config.mask_size_threshold)
    out = image
    n_kept = 0
    for position, value in zip(positions, values, strict=True):
        mask, _score = predict_point_mask(ctx.sam_predictor, position)
        if int(mask.sum()) > threshold:
            continue
        out = _paint_mask(out, mask, value_to_rgb(value, ctx.cmap, ctx.clim))
        n_kept += 1
    logger.debug(
        "sam overlay frame %d: painted %d of %d masks (area threshold %d)",
        ctx.frame_index, n_kept, len(positions), threshold,
    )
    return out
