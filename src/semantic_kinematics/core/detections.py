"""Per-frame detections with run-length-encoded instance masks.

Masks are stored as per-instance row-major RLE rather than label images or
polygons: RLE is lossless with respect to the pixel sets that thresholding
produced, it represents the overlaps that cross-tile union merging resolves,
and it stores compactly as a bytes column — without ever putting a full
``(H, W)`` frame into an artifact. The codec here is ~30 lines of numpy;
pycocotools is not required.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = [
    "DetectionSet",
    "FrameDetections",
    "InstanceMasks",
    "rle_decode",
    "rle_encode",
]


def rle_encode(mask: np.ndarray) -> np.ndarray:
    """Encode a binary mask as row-major run lengths, starting with zeros.

    The first entry counts leading zeros (possibly 0), and entries alternate
    zero-run, one-run, zero-run, ... The run lengths always sum to
    ``mask.size``.
    """
    flat = np.asarray(mask).astype(bool).ravel()
    if flat.size == 0:
        raise ValueError("cannot encode an empty mask")
    change = np.flatnonzero(np.diff(flat))
    lengths = np.diff(np.concatenate(([0], change + 1, [flat.size])))
    if flat[0]:
        lengths = np.concatenate(([0], lengths))
    return lengths.astype(np.uint32)


def rle_decode(rle: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Decode row-major run lengths back to a ``(H, W)`` boolean mask."""
    rle = np.asarray(rle, dtype=np.int64)
    total = int(shape[0]) * int(shape[1])
    if int(rle.sum()) != total:
        raise ValueError(
            f"run lengths sum to {int(rle.sum())}, expected {total} for shape {shape}"
        )
    values = np.arange(rle.size) % 2 == 1
    return np.repeat(values, rle).reshape(shape)


@dataclass(frozen=True, eq=False)
class InstanceMasks:
    """Run-length-encoded binary masks for one frame.

    ``shape`` is ``(height, width)``; ``rle`` holds one uint32 run-length
    array per instance, row-major over the frame.
    """

    shape: tuple[int, int]
    rle: tuple[np.ndarray, ...]

    def __len__(self) -> int:
        return len(self.rle)

    def instance_mask(self, i: int) -> np.ndarray:
        """Boolean ``(H, W)`` mask for instance ``i``."""
        return rle_decode(self.rle[i], self.shape)

    def pixel_indices(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """``(rows, cols)`` of instance ``i``'s pixels."""
        rows, cols = np.nonzero(self.instance_mask(i))
        return rows, cols

    def areas(self) -> np.ndarray:
        """Pixel count per instance, without decoding to full masks."""
        return np.array([int(r[1::2].sum()) for r in self.rle], dtype=np.int64)

    def to_label_image(self) -> np.ndarray:
        """Render instances into an int32 label image (0 = background).

        Later instances overwrite earlier ones where they overlap — matching
        the stamp order of the original stitching code.
        """
        label = np.zeros(self.shape, dtype=np.int32)
        for i in range(len(self.rle)):
            label[self.instance_mask(i)] = i + 1
        return label

    @classmethod
    def from_masks(cls, masks: list[np.ndarray]) -> InstanceMasks:
        if not masks:
            raise ValueError("from_masks needs at least one mask; use None instead")
        shape = masks[0].shape
        for m in masks:
            if m.shape != shape:
                raise ValueError(f"mask shapes differ: {m.shape} vs {shape}")
        return cls(shape=(int(shape[0]), int(shape[1])),
                   rle=tuple(rle_encode(m) for m in masks))


@dataclass(frozen=True, eq=False)
class FrameDetections:
    """Detections for one video frame.

    ``centroids_xy`` are sensor ``(x, y)`` per the package coordinate
    contract (:mod:`semantic_kinematics.core.geometry`); the (row, col) →
    (x, y) flip has already happened by the time this object exists.
    """

    frame_index: int
    centroids_xy: np.ndarray
    bboxes_xyxy: np.ndarray
    scores: np.ndarray
    masks: InstanceMasks | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = len(self.centroids_xy)
        if self.centroids_xy.ndim != 2 or self.centroids_xy.shape[1] != 2:
            raise ValueError(
                f"centroids_xy must be (N, 2), got {self.centroids_xy.shape}"
            )
        if self.bboxes_xyxy.shape != (n, 4):
            raise ValueError(
                f"bboxes_xyxy must be ({n}, 4), got {self.bboxes_xyxy.shape}"
            )
        if self.scores.shape != (n,):
            raise ValueError(f"scores must be ({n},), got {self.scores.shape}")
        if self.masks is not None and len(self.masks) != n:
            raise ValueError(f"masks holds {len(self.masks)} instances, expected {n}")

    def __len__(self) -> int:
        return len(self.centroids_xy)


@dataclass(frozen=True, eq=False)
class DetectionSet:
    """All detections for one video, plus the identity of that video.

    Frames are referenced by fingerprint rather than embedded: rendering
    re-reads pixels from the source through
    :class:`~semantic_kinematics.core.video.VideoSource`.
    """

    frames: tuple[FrameDetections, ...]
    video_fingerprint: str
    frame_shape: tuple[int, int]
    frame_rate: float

    @property
    def n_frames(self) -> int:
        return len(self.frames)

    @property
    def total_detections(self) -> int:
        return sum(len(f) for f in self.frames)

    def __iter__(self):
        return iter(self.frames)
