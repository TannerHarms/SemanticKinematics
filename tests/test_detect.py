"""BlobDetector behavior and the FrameDetections/InstanceMasks contracts.

The blob detector is the torch-free workhorse, so these tests double as the
pipeline-facing spec for any detector: sensor (x, y) centroids, xyxy boxes
with inclusive maxima, aligned scores, and optional RLE masks.
"""

from __future__ import annotations

import numpy as np
import pytest

from semantic_kinematics.core.detections import (
    FrameDetections,
    InstanceMasks,
    rle_decode,
    rle_encode,
)
from semantic_kinematics.detect.blob import BlobConfig, BlobDetector


def two_blob_frame() -> np.ndarray:
    """Black 120x160 frame with two bright axis-aligned blobs.

    Blob A: rows 20..29, cols 30..44, value 255 (area 150).
    Blob B: rows 80..99, cols 100..119, value 200 (area 400).
    """
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    frame[20:30, 30:45] = 255
    frame[80:100, 100:120] = 200
    return frame


def detect(frame: np.ndarray, frame_index: int = 0, **params):
    detector = BlobDetector(BlobConfig(**params))
    return detector.detect_frame(frame, frame_index)


class TestBlobDetector:
    def test_two_blobs_count_and_centroids(self) -> None:
        det = detect(two_blob_frame(), frame_index=7)
        assert det.frame_index == 7
        assert len(det) == 2
        # scipy.ndimage.label scans row-major, so blob A comes first.
        # Centroids in sensor (x, y): A = (mean cols 30..44, mean rows
        # 20..29) = (37.0, 24.5); B = (109.5, 89.5). Spec asks within 1 px;
        # the math is exact, so pin tighter.
        expected = np.array([[37.0, 24.5], [109.5, 89.5]])
        assert np.abs(det.centroids_xy - expected).max() <= 1.0
        assert np.allclose(det.centroids_xy, expected)
        assert det.centroids_xy.dtype == np.float64

    def test_bboxes_contain_blobs(self) -> None:
        det = detect(two_blob_frame())
        assert np.allclose(det.bboxes_xyxy[0], [30, 20, 44, 29])
        assert np.allclose(det.bboxes_xyxy[1], [100, 80, 119, 99])
        # Containment: every blob pixel within its (inclusive) box.
        for bbox, (rows, cols) in [
            (det.bboxes_xyxy[0], np.nonzero(two_blob_frame()[:, :, 0] == 255)),
            (det.bboxes_xyxy[1], np.nonzero(two_blob_frame()[:, :, 0] == 200)),
        ]:
            x0, y0, x1, y1 = bbox
            assert cols.min() >= x0 and cols.max() <= x1
            assert rows.min() >= y0 and rows.max() <= y1

    def test_scores_are_ones(self) -> None:
        det = detect(two_blob_frame())
        assert np.allclose(det.scores, 1.0)
        assert det.scores.shape == (2,)

    def test_min_area_filters_specks(self) -> None:
        frame = two_blob_frame()
        frame[5, 5:7] = 255  # a 2-pixel speck
        assert len(detect(frame, min_area=5)) == 2
        assert len(detect(frame, min_area=1)) == 3
        assert len(detect(frame, min_area=151)) == 1  # only blob B (400 px)

    def test_threshold(self) -> None:
        frame = two_blob_frame()  # blob values 255 and 200
        assert len(detect(frame, threshold=210)) == 1
        assert len(detect(frame, threshold=200)) == 2  # >= threshold

    def test_invert_finds_dark_blobs(self) -> None:
        frame = np.full((60, 60, 3), 255, dtype=np.uint8)
        frame[10:20, 10:20] = 0
        frame[40:50, 30:40] = 0
        # Without invert the bright background is the one component.
        assert len(detect(frame)) == 1
        det = detect(frame, invert=True)
        assert len(det) == 2
        assert np.allclose(det.centroids_xy[0], [14.5, 14.5])

    def test_empty_frame(self) -> None:
        det = detect(np.zeros((40, 40, 3), dtype=np.uint8))
        assert len(det) == 0
        assert det.centroids_xy.shape == (0, 2)
        assert det.bboxes_xyxy.shape == (0, 4)
        assert det.scores.shape == (0,)
        assert det.masks is None

    def test_save_masks_roundtrip(self) -> None:
        frame = two_blob_frame()
        det = detect(frame, save_masks=True)
        assert isinstance(det.masks, InstanceMasks)
        assert len(det.masks) == 2
        assert det.masks.shape == (120, 160)
        expected_a = frame[:, :, 0] == 255
        expected_b = frame[:, :, 0] == 200
        assert np.array_equal(det.masks.instance_mask(0), expected_a)
        assert np.array_equal(det.masks.instance_mask(1), expected_b)
        assert det.masks.areas().tolist() == [150, 400]
        # The RLE codec itself round-trips these masks.
        for i, expected in enumerate([expected_a, expected_b]):
            again = rle_decode(rle_encode(expected), expected.shape)
            assert np.array_equal(again, expected)
            rows, cols = det.masks.pixel_indices(i)
            assert np.array_equal(
                np.stack(np.nonzero(expected)), np.stack((rows, cols))
            )

    def test_masks_none_by_default(self) -> None:
        assert detect(two_blob_frame()).masks is None


class TestFrameDetectionsInvariants:
    def _arrays(self, n: int):
        return (
            np.zeros((n, 2)),
            np.zeros((n, 4)),
            np.ones(n),
        )

    def test_valid_construction(self) -> None:
        centroids, bboxes, scores = self._arrays(3)
        det = FrameDetections(
            frame_index=0, centroids_xy=centroids,
            bboxes_xyxy=bboxes, scores=scores,
        )
        assert len(det) == 3

    def test_bad_centroid_shape(self) -> None:
        with pytest.raises(ValueError, match="centroids_xy"):
            FrameDetections(
                frame_index=0, centroids_xy=np.zeros(3),
                bboxes_xyxy=np.zeros((3, 4)), scores=np.ones(3),
            )

    def test_mismatched_bboxes(self) -> None:
        centroids, _, scores = self._arrays(3)
        with pytest.raises(ValueError, match="bboxes_xyxy"):
            FrameDetections(
                frame_index=0, centroids_xy=centroids,
                bboxes_xyxy=np.zeros((2, 4)), scores=scores,
            )

    def test_mismatched_scores(self) -> None:
        centroids, bboxes, _ = self._arrays(3)
        with pytest.raises(ValueError, match="scores"):
            FrameDetections(
                frame_index=0, centroids_xy=centroids,
                bboxes_xyxy=bboxes, scores=np.ones(2),
            )

    def test_mismatched_mask_count(self) -> None:
        centroids, bboxes, scores = self._arrays(2)
        masks = InstanceMasks.from_masks([np.ones((4, 4), dtype=bool)])
        with pytest.raises(ValueError, match="masks"):
            FrameDetections(
                frame_index=0, centroids_xy=centroids,
                bboxes_xyxy=bboxes, scores=scores, masks=masks,
            )
