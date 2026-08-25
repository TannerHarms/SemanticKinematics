"""Dataset over the hand-annotated frames committed under data/annotations/.

Annotation dialect (verified against the TurtlePonds set): each ``annNNNNN.json``
is a JSON array of records ``{"label": "tracer", "segmentation": [[a, b], ...]}``
where the segmentation is a **dense per-pixel list** (every mask pixel
enumerated), not polygon vertices — so rasterization is direct pixel
indexing, no polygon fill. The coordinate order of the pairs defaults to
``(row, col)`` (the order ``np.where`` produces, which is how these were
exported); :func:`infer_coordinate_order` checks that assumption against the
imagery when you need certainty on a new annotation set.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Literal

import numpy as np

__all__ = ["PixelListAnnotationDataset", "infer_coordinate_order", "load_annotation"]


def load_annotation(path: Path) -> list[dict]:
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError(f"{path}: expected a JSON array of instance records")
    for i, record in enumerate(records):
        if "label" not in record or "segmentation" not in record:
            raise ValueError(f"{path}: record {i} lacks label/segmentation")
    return records


def _rasterize(segmentation: list[list[int]], shape: tuple[int, int],
               order: Literal["rc", "xy"]) -> np.ndarray:
    pixels = np.asarray(segmentation, dtype=np.int64)
    if pixels.ndim != 2 or pixels.shape[1] != 2:
        raise ValueError(f"segmentation must be (N, 2), got {pixels.shape}")
    rows, cols = (pixels[:, 0], pixels[:, 1]) if order == "rc" \
        else (pixels[:, 1], pixels[:, 0])
    mask = np.zeros(shape, dtype=bool)
    inside = (rows >= 0) & (rows < shape[0]) & (cols >= 0) & (cols < shape[1])
    mask[rows[inside], cols[inside]] = True
    return mask


def infer_coordinate_order(image: np.ndarray,
                           records: list[dict]) -> Literal["rc", "xy"]:
    """Pick the interpretation whose masks contrast more with the background.

    Annotated tracers differ in intensity from the water around them, so the
    correct pixel interpretation yields mask-interior intensities farther
    from the image mean. Heuristic — use it to *check* a new annotation
    set, then pin the answer in config/code.
    """
    gray = image.mean(axis=2) if image.ndim == 3 else image
    shape = (gray.shape[0], gray.shape[1])
    scores = {}
    for order in ("rc", "xy"):
        union = np.zeros(shape, dtype=bool)
        for record in records:
            union |= _rasterize(record["segmentation"], shape, order)
        if not union.any():
            scores[order] = 0.0
            continue
        scores[order] = float(abs(gray[union].mean() - gray.mean()))
    return "rc" if scores["rc"] >= scores["xy"] else "xy"


class PixelListAnnotationDataset:
    """``(image_tensor, target)`` pairs in torchvision detection format.

    Pairs ``imNNNNN.jpg`` with ``annNNNNN.json`` by shared numeric suffix.
    ``target`` holds ``boxes`` (xyxy), ``labels``, and ``masks`` — what
    torchvision's Mask R-CNN training loop expects. torch imports lazily so
    the module (and annotation validation) work without it.
    """

    def __init__(
        self,
        root: Path | str,
        *,
        label_map: Mapping[str, int] | None = None,
        coordinate_order: Literal["rc", "xy"] = "rc",
        transforms: Callable | None = None,
    ) -> None:
        self.root = Path(root)
        self.label_map = dict(label_map or {"tracer": 1})
        self.coordinate_order: Literal["rc", "xy"] = coordinate_order
        self.transforms = transforms
        annotations = sorted(self.root.glob("ann*.json"))
        if not annotations:
            raise FileNotFoundError(f"no ann*.json under {self.root}")
        self.pairs: list[tuple[Path, Path]] = []
        for ann in annotations:
            suffix = ann.stem.removeprefix("ann")
            image = self.root / f"im{suffix}.jpg"
            if not image.is_file():
                raise FileNotFoundError(f"{ann} has no paired image {image}")
            self.pairs.append((image, ann))

    def __len__(self) -> int:
        return len(self.pairs)

    def masks_and_labels(self, index: int) -> tuple[np.ndarray, list[int], np.ndarray]:
        """numpy view: ``(masks (N,H,W) bool, labels, image (H,W,3) uint8)``."""
        from PIL import Image

        image_path, ann_path = self.pairs[index]
        image = np.asarray(Image.open(image_path).convert("RGB"))
        shape = (image.shape[0], image.shape[1])
        masks: list[np.ndarray] = []
        labels: list[int] = []
        for record in load_annotation(ann_path):
            label = self.label_map.get(record["label"])
            if label is None:
                continue
            mask = _rasterize(record["segmentation"], shape,
                              self.coordinate_order)
            if not mask.any():
                continue
            masks.append(mask)
            labels.append(label)
        stacked = (np.stack(masks) if masks
                   else np.zeros((0, *shape), dtype=bool))
        return stacked, labels, image

    def __getitem__(self, index: int):
        import torch

        masks, labels, image = self.masks_and_labels(index)
        boxes = []
        for mask in masks:
            rows, cols = np.nonzero(mask)
            boxes.append([cols.min(), rows.min(), cols.max() + 1, rows.max() + 1])
        target = {
            "boxes": torch.as_tensor(
                np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
            ),
            "labels": torch.as_tensor(labels, dtype=torch.int64),
            "masks": torch.as_tensor(masks),
        }
        tensor = torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255.0
        if self.transforms is not None:
            tensor, target = self.transforms(tensor, target)
        return tensor, target
