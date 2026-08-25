"""The committed TurtlePonds annotations load and rasterize."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from semantic_kinematics.training.dataset import (
    PixelListAnnotationDataset,
    infer_coordinate_order,
    load_annotation,
)

ANNOTATIONS = Path(__file__).resolve().parents[1] / "data" / "annotations" / \
    "turtle_ponds"

pytestmark = pytest.mark.skipif(
    not ANNOTATIONS.is_dir(), reason="annotation data not present"
)


def test_dataset_discovers_all_pairs() -> None:
    dataset = PixelListAnnotationDataset(ANNOTATIONS)
    assert len(dataset) == 44


def test_annotation_dialect() -> None:
    records = load_annotation(ANNOTATIONS / "ann00001.json")
    assert records, "first annotation file is empty"
    assert records[0]["label"] == "tracer"
    seg = np.asarray(records[0]["segmentation"])
    assert seg.ndim == 2 and seg.shape[1] == 2


def test_masks_rasterize_nonempty() -> None:
    dataset = PixelListAnnotationDataset(ANNOTATIONS)
    masks, labels, image = dataset.masks_and_labels(0)
    assert image.shape == (512, 512, 3)
    assert masks.shape[0] == len(labels) > 0
    assert masks.any(axis=(1, 2)).all(), "every kept instance has pixels"
    assert set(labels) == {1}


def test_coordinate_order_heuristic_runs() -> None:
    dataset = PixelListAnnotationDataset(ANNOTATIONS)
    _, _, image = dataset.masks_and_labels(0)
    records = load_annotation(ANNOTATIONS / "ann00001.json")
    order = infer_coordinate_order(image, records)
    assert order in ("rc", "xy")


def test_torchvision_target_format() -> None:
    torch = pytest.importorskip("torch")
    dataset = PixelListAnnotationDataset(ANNOTATIONS)
    tensor, target = dataset[0]
    assert tensor.dtype == torch.float32 and tensor.shape[0] == 3
    assert target["boxes"].shape[1] == 4
    assert target["labels"].shape[0] == target["masks"].shape[0]
    assert (target["boxes"][:, 2] > target["boxes"][:, 0]).all()
