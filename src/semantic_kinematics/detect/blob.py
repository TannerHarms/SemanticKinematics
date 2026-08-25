"""Threshold-and-label detector: the torch-free pipeline workhorse.

Exists so the full detect -> track -> kinematics pipeline can run (and be
exercised in CI) on synthetic videos with no ML dependencies — and it is a
perfectly reasonable detector for genuinely high-contrast tracer imagery.
Coordinates follow the same contract as the Mask R-CNN path: centroids are
the mean of each component's pixel indices flipped to sensor ``(x, y)``,
and bboxes are ``xyxy`` with inclusive maxima.
"""

from __future__ import annotations

import logging

import numpy as np
import pydantic
from scipy import ndimage

from semantic_kinematics.core.detections import FrameDetections, InstanceMasks
from semantic_kinematics.core.geometry import rc_to_xy
from semantic_kinematics.detect.base import Detector, register_detector

__all__ = ["BlobConfig", "BlobDetector"]

logger = logging.getLogger("semantic_kinematics.detect")


class BlobConfig(pydantic.BaseModel):
    """Params for the ``blob`` detector."""

    model_config = pydantic.ConfigDict(extra="forbid")

    #: Grayscale level (0-255); pixels ``>= threshold`` are foreground.
    threshold: int = 128
    #: Detect dark blobs on a bright background instead.
    invert: bool = False
    #: Connected components smaller than this many pixels are discarded.
    min_area: int = 5
    #: Attach RLE instance masks (parity with ``tiled_maskrcnn``).
    save_masks: bool = False


@register_detector
class BlobDetector(Detector):
    """Grayscale threshold + connected-component labeling.

    Grayscale is the plain mean over RGB channels; components come from
    ``scipy.ndimage.label`` with its default 4-connectivity. Every instance
    scores 1.0 — there is no model to be uncertain.
    """

    name = "blob"
    config_model = BlobConfig

    def detect_frame(self, frame: np.ndarray, frame_index: int) -> FrameDetections:
        cfg = self.config
        gray = np.asarray(frame, dtype=np.float64)
        if gray.ndim == 3:
            gray = gray.mean(axis=2)
        binary = gray >= cfg.threshold
        if cfg.invert:
            binary = ~binary
        labels, n_labels = ndimage.label(binary)
        areas = np.bincount(labels.ravel(), minlength=n_labels + 1)
        keep = [k for k in range(1, n_labels + 1) if areas[k] >= cfg.min_area]
        slices = ndimage.find_objects(labels)
        centroids_rc = np.zeros((len(keep), 2))
        bboxes_xyxy = np.zeros((len(keep), 4))
        masks: list[np.ndarray] = []
        for i, k in enumerate(keep):
            row_slice, col_slice = slices[k - 1]
            local = labels[row_slice, col_slice] == k
            rows, cols = np.nonzero(local)
            centroids_rc[i] = (
                rows.mean() + row_slice.start,
                cols.mean() + col_slice.start,
            )
            # find_objects slices are tight, so start/stop-1 are the
            # component's min/max pixel indices (inclusive, like the
            # stitcher's bboxes).
            bboxes_xyxy[i] = (
                col_slice.start,
                row_slice.start,
                col_slice.stop - 1,
                row_slice.stop - 1,
            )
            if cfg.save_masks:
                full = np.zeros(labels.shape, dtype=bool)
                full[row_slice, col_slice] = local
                masks.append(full)
        logger.debug(
            "frame %d: %d blobs (%d below min_area)",
            frame_index, len(keep), n_labels - len(keep),
        )
        return FrameDetections(
            frame_index=frame_index,
            centroids_xy=rc_to_xy(centroids_rc),
            bboxes_xyxy=bboxes_xyxy,
            scores=np.ones(len(keep), dtype=np.float64),
            masks=InstanceMasks.from_masks(masks) if masks else None,
        )
