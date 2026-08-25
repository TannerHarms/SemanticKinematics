"""Tile walking and cross-tile mask stitching, torch-free.

The Mask R-CNN detector sees small particles best on ~400 px tiles, so each
frame is walked with overlapping tiles and the per-tile masks are stitched
back into frame coordinates. Both halves live here, importable without
torch, because their behavior is a *contract*: the walk reproduces the
original ``Detect/detect.py`` arithmetic byte-for-byte (same origins, same
tile shapes for any input), and stitching keeps the legacy union semantics —
a mask that touches pixels of already-stitched instances absorbs **all** of
them into a single instance.

Two legacy quirks are handled deliberately:

- An image smaller than the tile shifts the origin *negative* and the tile
  truncates under Python slice semantics; that is preserved (and pinned by
  tests) rather than "fixed", so tiling stays predictable against the
  original outputs.
- The legacy bare ``except: continue`` around per-instance bookkeeping is
  replaced by an explicit guard for its one real trigger — a mask that is
  empty after byte thresholding — which logs and drops the instance.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence

import numpy as np

from semantic_kinematics.core.geometry import rc_to_xy

__all__ = ["mask_centroids_bboxes", "stitch_masks", "tile_image"]

logger = logging.getLogger("semantic_kinematics.detect")


def tile_image(
    image: np.ndarray, dx: int, dy: int, overlap: float
) -> list[tuple[tuple[int, int], np.ndarray]]:
    """Walk overlapping ``(dy, dx)`` tiles over ``image`` in legacy order.

    Returns ``[((row0, col0), tile), ...]``, rows outer / columns inner. The
    stride is ``dx - int(dx * overlap)`` (likewise ``dy``); a tile that would
    run past the frame edge is shifted back so it ends exactly on the
    boundary, so the last row/column of tiles simply overlaps its neighbors
    more. When the image is smaller than the tile the shift-back goes
    negative and the tile truncates — preserved legacy behavior.
    """
    if image.ndim < 2:
        raise ValueError(f"expected an image, got shape {image.shape}")
    ny, nx = image.shape[:2]
    overlap_pix_x = int(dx * overlap)
    overlap_pix_y = int(dy * overlap)
    # Not a behavior change: these strides never terminated in the legacy
    # loop either; failing loudly beats hanging.
    if dx - overlap_pix_x <= 0 or dy - overlap_pix_y <= 0:
        raise ValueError(
            f"non-positive tile stride from dx={dx}, dy={dy}, overlap={overlap}"
        )
    tiles: list[tuple[tuple[int, int], np.ndarray]] = []
    y0 = 0
    yflag = False
    while not yflag:
        xflag = False
        x0 = 0
        while not xflag:
            x1 = x0 + dx
            y1 = y0 + dy
            if x1 >= nx:
                x0 -= x1 - nx
                x1 = nx
                xflag = True
            if y1 >= ny:
                y0 -= y1 - ny
                y1 = ny
                yflag = True
            tiles.append(((y0, x0), image[y0:y1, x0:x1]))
            x0 += dx - overlap_pix_x
        y0 += dy - overlap_pix_y
    return tiles


def stitch_masks(
    tile_masks: Iterable[
        tuple[tuple[int, int], Sequence[np.ndarray], Sequence[float]]
    ],
    frame_shape: tuple[int, int],
    *,
    mask_pixel_threshold: int = 175,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Stitch per-tile byte masks into whole-frame instances, legacy style.

    ``tile_masks`` yields ``((row0, col0), masks, scores)`` per tile, where
    ``masks`` is the tile's stack of uint8 mask images (already
    objectness-filtered) and ``scores`` aligns with it. Each mask is
    thresholded at ``>= mask_pixel_threshold``, offset by the tile origin,
    and stamped into a frame-sized label image. A mask that lands on pixels
    of existing instances is unioned with **all** the instances it touches
    (the legacy pixel-set union, vectorized with ``np.isin``), and the union
    becomes a single instance.

    Returns ``(masks, scores)``: full-frame boolean masks in stitch order
    and a float64 score per instance. Legacy discarded scores; here a merged
    instance keeps the max score of its constituents (a port decision).
    Masks that are empty after thresholding are dropped with a debug log —
    the explicit form of the legacy bare ``except: continue``.
    """
    label_frame = np.zeros(frame_shape, dtype=np.int32)
    score_by_label: dict[int, float] = {}
    next_label = 1
    for (row0, col0), masks, scores in tile_masks:
        if len(masks) != len(scores):
            raise ValueError(
                f"tile at {(row0, col0)}: {len(masks)} masks vs "
                f"{len(scores)} scores"
            )
        for mask, mask_score in zip(masks, scores, strict=True):
            rows, cols = np.nonzero(np.asarray(mask) >= mask_pixel_threshold)
            if rows.size == 0:
                logger.debug(
                    "tile at (%d, %d): dropping an instance whose mask is "
                    "empty after thresholding at %d",
                    row0, col0, mask_pixel_threshold,
                )
                continue
            rows = rows + row0
            cols = cols + col0
            touched = np.unique(label_frame[rows, cols])
            touched = touched[touched != 0]
            score = float(mask_score)
            label = next_label
            next_label += 1
            if touched.size:
                label_frame[np.isin(label_frame, touched)] = label
                for t in touched:
                    score = max(score, score_by_label.pop(int(t)))
            label_frame[rows, cols] = label
            score_by_label[label] = score
    out_masks = [label_frame == label for label in score_by_label]
    out_scores = np.array(list(score_by_label.values()), dtype=np.float64)
    return out_masks, out_scores


def mask_centroids_bboxes(
    masks: Sequence[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Per-instance sensor ``(x, y)`` centroids and ``xyxy`` boxes.

    The centroid is the mean of each mask's pixel indices — exactly the
    legacy ``np.mean(np.where(...))`` — flipped from (row, col) to (x, y)
    here, the one place detection crosses the coordinate contract. The bbox
    is ``[min_col, min_row, max_col, max_row]`` with *inclusive* maxima,
    matching what the legacy stored as xyxy.
    """
    if not masks:
        return np.zeros((0, 2)), np.zeros((0, 4))
    centroids_rc = np.zeros((len(masks), 2))
    bboxes = np.zeros((len(masks), 4))
    for i, mask in enumerate(masks):
        rows, cols = np.nonzero(mask)
        if rows.size == 0:
            raise ValueError(f"mask {i} is empty")
        centroids_rc[i] = (rows.mean(), cols.mean())
        bboxes[i] = (cols.min(), rows.min(), cols.max(), rows.max())
    return rc_to_xy(centroids_rc), bboxes
