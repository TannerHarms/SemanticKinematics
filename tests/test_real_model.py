"""Real Mask R-CNN inference on the committed fixture clip.

Slow and model-gated: runs only with ``--runslow`` and a cached
``maskrcnn_lab_debris`` checkpoint (``semkin models fetch`` or
``semkin models import``).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from semantic_kinematics.config.models import SchemeConfig
from semantic_kinematics.core.video import VideoSource
from semantic_kinematics.detect import build_detector

FIXTURE = Path(__file__).resolve().parents[1] / "data" / "videos" / \
    "AllDebris_short.avi"

pytestmark = [pytest.mark.slow, pytest.mark.requires_model("maskrcnn_lab_debris")]


def test_tiled_maskrcnn_detects_debris() -> None:
    detector = build_detector(SchemeConfig(
        scheme="tiled_maskrcnn",
        params={
            "model": {"name": "maskrcnn_lab_debris"},
            "tiling": {"pix_x": 400, "pix_y": 400, "overlap": 0.2},
            "objectness_threshold": 0.8,
            "mask_pixel_threshold": 175,
            "save_masks": True,
        },
    ))
    with VideoSource(FIXTURE, frame_range=(0, 2)) as video:
        detections = detector.run(video, frame_rate=60.0)
    assert detections.n_frames == 2
    for frame in detections:
        assert len(frame) > 0, "the paper detector finds debris on its own data"
        assert frame.masks is not None and len(frame.masks) == len(frame)
        heights, widths = video.shape
        assert (frame.centroids_xy[:, 0] < widths).all()
        assert (frame.centroids_xy[:, 1] < heights).all()
        assert ((frame.scores >= 0.8) & (frame.scores <= 1.0)).all()
