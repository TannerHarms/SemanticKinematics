"""The paper detector: Mask R-CNN over overlapping tiles.

torch and torchvision are imported lazily inside methods so this module —
and therefore the detector registry listing — works on machines without
torch installed; only running inference needs it. Weights resolve through
the model registry (:mod:`semantic_kinematics.models`) instead of the
legacy machine-specific absolute paths, and the network is built once,
lazily, on the first frame.
"""

from __future__ import annotations

import logging

import numpy as np
import pydantic

from semantic_kinematics.config.models import ModelSpec
from semantic_kinematics.core.detections import FrameDetections, InstanceMasks
from semantic_kinematics.detect.base import Detector, register_detector
from semantic_kinematics.detect.tiling import (
    mask_centroids_bboxes,
    stitch_masks,
    tile_image,
)

__all__ = ["MaskRCNNConfig", "TiledMaskRCNNDetector", "TilingParams"]

logger = logging.getLogger("semantic_kinematics.detect")


class TilingParams(pydantic.BaseModel):
    """Tile geometry (the legacy ``tiling_parameters`` block)."""

    model_config = pydantic.ConfigDict(extra="forbid")

    #: Tile width in pixels.
    pix_x: int = 400
    #: Tile height in pixels.
    pix_y: int = 400
    #: Fraction of the tile shared with its neighbor (0 <= overlap < 1).
    overlap: float = pydantic.Field(default=0.2, ge=0.0, lt=1.0)


class MaskRCNNConfig(pydantic.BaseModel):
    """Params for ``tiled_maskrcnn`` (the legacy ``detection_parameters``)."""

    model_config = pydantic.ConfigDict(extra="forbid")

    #: Where the fine-tuned weights come from (registry name, path, or URL).
    model: ModelSpec
    tiling: TilingParams = pydantic.Field(default_factory=TilingParams)
    #: Predictions scoring below this are discarded before stitching.
    objectness_threshold: float = 0.8
    #: Byte threshold (0-255) binarizing the soft masks in the stitcher.
    mask_pixel_threshold: int = 175
    #: Attach RLE instance masks to each FrameDetections.
    save_masks: bool = False


@register_detector
class TiledMaskRCNNDetector(Detector):
    """Tiled Mask R-CNN, ported from legacy ``Detect/detect.py``.

    Per frame: tile the image (:func:`~semantic_kinematics.detect.tiling.
    tile_image`), run the network on each tile, keep byte masks whose score
    clears ``objectness_threshold``, and stitch them into whole-frame
    instances with the legacy cross-tile union. Scores are kept on the
    output (the legacy pipeline discarded them).
    """

    name = "tiled_maskrcnn"
    config_model = MaskRCNNConfig

    def __init__(self, config: pydantic.BaseModel, *, device=None) -> None:
        super().__init__(config, device=device)
        self._model = None

    def _ensure_model(self):
        """Resolve weights and build the network once, on first use."""
        if self._model is None:
            from semantic_kinematics.models import (
                build_maskrcnn,
                builder_kwargs_for,
                resolve_model,
            )

            spec: ModelSpec = self.config.model
            weights = resolve_model(spec)
            self._model = build_maskrcnn(
                weights, device=self.device, **builder_kwargs_for(spec)
            )
        return self._model

    def detect_frame(self, frame: np.ndarray, frame_index: int) -> FrameDetections:
        import torch

        model = self._ensure_model()
        cfg = self.config
        tiles = tile_image(
            frame, cfg.tiling.pix_x, cfg.tiling.pix_y, cfg.tiling.overlap
        )
        per_tile = []
        with torch.inference_mode():
            for origin, tile in tiles:
                # The legacy T.ToTensor(): HWC uint8 -> CHW float in [0, 1].
                tensor = (
                    torch.from_numpy(np.ascontiguousarray(tile))
                    .permute(2, 0, 1)
                    .float()
                    / 255
                )
                if self.device is not None:
                    tensor = tensor.to(self.device)
                prediction = model([tensor])
                masks = (
                    prediction[0]["masks"][:, 0].mul(255).byte().cpu().numpy()
                )
                scores = (
                    prediction[0]["scores"].cpu().numpy().astype(np.float64)
                )
                keep = scores >= cfg.objectness_threshold
                per_tile.append((origin, masks[keep], scores[keep]))
        bool_masks, scores = stitch_masks(
            per_tile,
            frame.shape[:2],
            mask_pixel_threshold=cfg.mask_pixel_threshold,
        )
        centroids_xy, bboxes_xyxy = mask_centroids_bboxes(bool_masks)
        logger.debug(
            "frame %d: %d instances from %d tiles",
            frame_index, len(bool_masks), len(tiles),
        )
        return FrameDetections(
            frame_index=frame_index,
            centroids_xy=centroids_xy,
            bboxes_xyxy=bboxes_xyxy,
            scores=scores,
            masks=(
                InstanceMasks.from_masks(bool_masks)
                if cfg.save_masks and bool_masks
                else None
            ),
        )
