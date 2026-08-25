"""RLE codec and detection container invariants."""

from __future__ import annotations

import numpy as np
import pytest

from semantic_kinematics.core.detections import (
    FrameDetections,
    InstanceMasks,
    rle_decode,
    rle_encode,
)


def test_rle_round_trip_random() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        mask = rng.random((17, 23)) > 0.6
        assert np.array_equal(rle_decode(rle_encode(mask), mask.shape), mask)


def test_rle_edge_cases() -> None:
    empty = np.zeros((4, 5), dtype=bool)
    full = np.ones((4, 5), dtype=bool)
    assert rle_encode(empty).tolist() == [20]
    assert rle_encode(full).tolist() == [0, 20]
    assert np.array_equal(rle_decode(rle_encode(empty), (4, 5)), empty)
    assert np.array_equal(rle_decode(rle_encode(full), (4, 5)), full)


def test_rle_decode_length_check() -> None:
    with pytest.raises(ValueError, match="sum to"):
        rle_decode(np.array([3]), (2, 2))


def test_instance_masks() -> None:
    a = np.zeros((6, 6), dtype=bool)
    a[1:3, 1:3] = True
    b = np.zeros((6, 6), dtype=bool)
    b[4:6, 0:2] = True
    masks = InstanceMasks.from_masks([a, b])
    assert len(masks) == 2
    assert masks.areas().tolist() == [4, 4]
    label = masks.to_label_image()
    assert label[1, 1] == 1 and label[4, 0] == 2 and label[0, 0] == 0
    rows, cols = masks.pixel_indices(0)
    assert rows.min() == 1 and cols.max() == 2


def test_frame_detections_validation() -> None:
    good = FrameDetections(
        frame_index=0,
        centroids_xy=np.zeros((2, 2)),
        bboxes_xyxy=np.zeros((2, 4), dtype=np.float32),
        scores=np.ones(2, dtype=np.float32),
    )
    assert len(good) == 2
    with pytest.raises(ValueError, match="scores"):
        FrameDetections(
            frame_index=0,
            centroids_xy=np.zeros((2, 2)),
            bboxes_xyxy=np.zeros((2, 4), dtype=np.float32),
            scores=np.ones(3, dtype=np.float32),
        )
