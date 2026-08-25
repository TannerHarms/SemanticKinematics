"""Pin the tiling walk and cross-tile stitching to the legacy behavior.

The expected origins below were derived by hand-tracing the original
``Detect/detect.py`` ``tile_image`` arithmetic (and cross-checked against a
verbatim transcription of it): stride is ``d - int(d * overlap)``, the walk
is rows-outer/columns-inner, and a tile whose end passes the frame edge
(``>=``, so an exact fit also terminates the row/column) is shifted back to
end exactly on the boundary.
"""

from __future__ import annotations

import numpy as np
import pytest

from semantic_kinematics.detect.tiling import (
    mask_centroids_bboxes,
    stitch_masks,
    tile_image,
)


def _image(height: int, width: int) -> np.ndarray:
    """Unique-ish pixel values so tile content identifies its origin."""
    return (
        np.arange(height * width * 3, dtype=np.int64) % 251
    ).astype(np.uint8).reshape(height, width, 3)


class TestTileImage:
    def test_exact_fit(self) -> None:
        # 100 px, dx=40, overlap=0.25 -> overlap_pix=10, stride 30.
        # Walk: x0=0 (x1=40), x0=30 (x1=70), x0=60 -> x1=100 >= 100 triggers
        # the edge branch with a zero shift and ends the row. Same in y.
        img = _image(100, 100)
        tiles = tile_image(img, 40, 40, 0.25)
        assert [tuple(o) for o, _ in tiles] == [
            (y, x) for y in (0, 30, 60) for x in (0, 30, 60)
        ]
        for (y0, x0), tile in tiles:
            assert tile.shape == (40, 40, 3)
            assert np.array_equal(tile, img[y0:y0 + 40, x0:x0 + 40])

    def test_remainder_shifts_last_tile_back(self) -> None:
        # Hand-traced legacy arithmetic, dx=dy=40, overlap=0.25 (stride 30):
        #   x over nx=110: 0, 30, 60, then x0=90 -> x1=130 >= 110, shift
        #     back by 20 -> x0=70 (not 90).
        #   y over ny=90: 0, 30, then y0=60 -> y1=100 >= 90, shift back by
        #     10 -> y0=50 (not 60).
        img = _image(90, 110)
        tiles = tile_image(img, 40, 40, 0.25)
        assert [tuple(o) for o, _ in tiles] == [
            (y, x) for y in (0, 30, 50) for x in (0, 30, 60, 70)
        ]
        for (y0, x0), tile in tiles:
            assert tile.shape == (40, 40, 3)
            assert np.array_equal(tile, img[y0:y0 + 40, x0:x0 + 40])

    def test_image_smaller_than_tile_legacy_quirk(self) -> None:
        # Hand-traced: 50 px frame, 80 px tile -> x1=80 >= 50, shift back
        # by 30 -> origin -30. The legacy slice image[-30:50] is Python
        # negative indexing, i.e. image[20:50]: ONE truncated (30, 30)
        # bottom-right corner tile with a negative recorded origin. Pinned
        # deliberately — tile_image is byte-compatible with legacy, quirks
        # included.
        img = _image(50, 50)
        tiles = tile_image(img, 80, 80, 0.2)
        assert len(tiles) == 1
        (origin, tile) = tiles[0]
        assert tuple(origin) == (-30, -30)
        assert tile.shape == (30, 30, 3)
        assert np.array_equal(tile, img[20:50, 20:50])

    def test_overlap_arithmetic_truncates(self) -> None:
        # overlap_pix = int(50 * 0.33) = int(16.5) = 16 (truncation, not
        # rounding), so the stride is 34 and 118 = 50 + 2*34 fits exactly.
        img = _image(118, 118)
        tiles = tile_image(img, 50, 50, 0.33)
        origins = [tuple(o) for o, _ in tiles]
        assert origins == [(y, x) for y in (0, 34, 68) for x in (0, 34, 68)]
        xs = [x for _, x in origins[:3]]
        assert np.all(np.diff(xs) == 50 - int(50 * 0.33))

    @pytest.mark.parametrize(
        ("height", "width", "dx", "dy", "overlap"),
        [
            (100, 100, 40, 40, 0.25),
            (90, 110, 40, 40, 0.25),
            (63, 87, 32, 16, 0.1),
            (200, 50, 40, 45, 0.5),
            (401, 400, 400, 400, 0.2),
        ],
    )
    def test_every_pixel_covered_and_shapes_uniform(
        self, height: int, width: int, dx: int, dy: int, overlap: float
    ) -> None:
        img = _image(height, width)
        tiles = tile_image(img, dx, dy, overlap)
        counter = np.zeros((height, width), dtype=np.int64)
        for (y0, x0), tile in tiles:
            assert tile.shape == (dy, dx, 3)
            counter[y0:y0 + dy, x0:x0 + dx] += 1
        assert (counter >= 1).all()

    def test_degenerate_stride_raises(self) -> None:
        # overlap >= 1 makes the stride non-positive; the legacy loop would
        # never have terminated, so the port fails loudly instead.
        with pytest.raises(ValueError, match="stride"):
            tile_image(_image(10, 10), 4, 4, 1.0)


def _tile(shape: tuple[int, int], boxes: list[tuple[slice, slice, int]]
          ) -> np.ndarray:
    """One (1, *shape) uint8 mask stack with byte-valued boxes stamped in."""
    mask = np.zeros(shape, dtype=np.uint8)
    for rows, cols, value in boxes:
        mask[rows, cols] = value
    return mask[None]


class TestStitchMasks:
    def test_overlapping_instances_across_tiles_union(self) -> None:
        # One 10x40 rectangle (frame rows 10-19, cols 20-59) split across
        # two overlapping tiles; the shared strip (cols 30-49) makes the
        # second mask land on the first instance's pixels -> single union.
        tiles = [
            ((0, 0), _tile((60, 50), [(slice(10, 20), slice(20, 50), 255)]),
             np.array([0.9])),
            ((0, 30), _tile((60, 50), [(slice(10, 20), slice(0, 30), 255)]),
             np.array([0.8])),
        ]
        masks, scores = stitch_masks(tiles, (60, 80))
        assert len(masks) == 1
        expected = np.zeros((60, 80), dtype=bool)
        expected[10:20, 20:60] = True
        assert masks[0].shape == (60, 80) and masks[0].dtype == np.bool_
        assert np.array_equal(masks[0], expected)
        # Merge score: max of the constituents (a port decision — legacy
        # discarded scores entirely).
        assert scores.shape == (1,) and scores[0] == pytest.approx(0.9)

        centroids, bboxes = mask_centroids_bboxes(masks)
        # Known rectangle: x = mean(20..59) = 39.5, y = mean(10..19) = 14.5;
        # bbox xyxy with inclusive maxima, like legacy.
        assert np.allclose(centroids, [[39.5, 14.5]])
        assert np.allclose(bboxes, [[20.0, 10.0, 59.0, 19.0]])

    def test_disjoint_instances_stay_distinct(self) -> None:
        tiles = [
            ((0, 0), _tile((30, 30), [(slice(2, 6), slice(2, 6), 255)]),
             np.array([0.95])),
            ((0, 30), _tile((30, 30), [(slice(10, 14), slice(5, 9), 255)]),
             np.array([0.85])),
        ]
        masks, scores = stitch_masks(tiles, (30, 60))
        assert len(masks) == 2
        assert not np.any(masks[0] & masks[1])
        assert np.allclose(scores, [0.95, 0.85])
        a = np.zeros((30, 60), dtype=bool)
        a[2:6, 2:6] = True
        b = np.zeros((30, 60), dtype=bool)
        b[10:14, 35:39] = True
        assert np.array_equal(masks[0], a)
        assert np.array_equal(masks[1], b)

    def test_bridge_unions_all_touched_instances(self) -> None:
        # Two disjoint instances, then a third mask overlapping BOTH: the
        # legacy semantics union the new mask with every instance it
        # touches, leaving one.
        first = np.zeros((2, 10, 30), dtype=np.uint8)
        first[0, 2:5, 0:6] = 255
        first[1, 2:5, 20:26] = 255
        bridge = _tile((10, 30), [(slice(3, 4), slice(4, 22), 255)])
        tiles = [
            ((0, 0), first, np.array([0.9, 0.8])),
            ((0, 0), bridge, np.array([0.7])),
        ]
        masks, scores = stitch_masks(tiles, (10, 30))
        assert len(masks) == 1
        expected = np.zeros((10, 30), dtype=bool)
        expected[2:5, 0:6] = True
        expected[2:5, 20:26] = True
        expected[3:4, 4:22] = True
        assert np.array_equal(masks[0], expected)
        assert scores[0] == pytest.approx(0.9)

    def test_empty_tiles_ok(self) -> None:
        tiles = [((0, 0), np.zeros((0, 10, 10), dtype=np.uint8),
                  np.zeros((0,)))]
        masks, scores = stitch_masks(tiles, (20, 20))
        assert masks == []
        assert scores.shape == (0,)
        masks, scores = stitch_masks([], (20, 20))
        assert masks == [] and scores.shape == (0,)

    def test_mask_pixel_threshold(self) -> None:
        # Bytes at 200 survive `>= 175`; bytes at 174 do not; a mask with
        # no pixel over threshold is dropped entirely (the guarded form of
        # the legacy bare except) without raising.
        stack = np.zeros((2, 10, 10), dtype=np.uint8)
        stack[0, 1:4, 1:4] = 200
        stack[0, 5:8, 5:8] = 174
        stack[1, :, :] = 100  # entirely sub-threshold -> dropped
        masks, scores = stitch_masks(
            [((0, 0), stack, np.array([0.9, 0.9]))], (10, 10),
            mask_pixel_threshold=175,
        )
        assert len(masks) == 1
        expected = np.zeros((10, 10), dtype=bool)
        expected[1:4, 1:4] = True
        assert np.array_equal(masks[0], expected)
        # An exactly-equal byte passes (>=, not >).
        stack2 = np.zeros((1, 4, 4), dtype=np.uint8)
        stack2[0, 0, 0] = 175
        masks2, _ = stitch_masks(
            [((0, 0), stack2, np.array([1.0]))], (4, 4),
            mask_pixel_threshold=175,
        )
        assert len(masks2) == 1 and masks2[0].sum() == 1

    def test_mismatched_scores_raise(self) -> None:
        tiles = [((0, 0), np.zeros((2, 4, 4), dtype=np.uint8),
                  np.array([1.0]))]
        with pytest.raises(ValueError, match="masks vs"):
            stitch_masks(tiles, (4, 4))


class TestMaskCentroidsBboxes:
    def test_known_rectangle_xy_and_xyxy(self) -> None:
        mask = np.zeros((30, 40), dtype=bool)
        mask[5:9, 7:13] = True  # rows 5..8, cols 7..12
        centroids, bboxes = mask_centroids_bboxes([mask])
        assert np.allclose(centroids, [[9.5, 6.5]])  # (x, y) = (col, row)
        assert np.allclose(bboxes, [[7.0, 5.0, 12.0, 8.0]])

    def test_empty_input(self) -> None:
        centroids, bboxes = mask_centroids_bboxes([])
        assert centroids.shape == (0, 2)
        assert bboxes.shape == (0, 4)

    def test_empty_mask_raises(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            mask_centroids_bboxes([np.zeros((5, 5), dtype=bool)])
