"""Architecture builders: model objects from code, weights from state_dicts.

The legacy code loaded whole pickled model objects (``torch.load(model)``
then a state_dict on top) — unportable across torchvision versions and
refused by torch >= 2.6 defaults. Here the architecture is always
constructed in code and weights load with ``weights_only=True``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

__all__ = ["build_maskrcnn", "build_sam", "read_num_classes"]

logger = logging.getLogger("semantic_kinematics.models")


def read_num_classes(state_dict: dict[str, Any]) -> int:
    """Number of classes encoded in a Mask R-CNN state_dict (background included)."""
    weight = state_dict["roi_heads.box_predictor.cls_score.weight"]
    return int(weight.shape[0])


def build_maskrcnn(
    weights_path: Path | str,
    *,
    num_classes: int | None = None,
    device=None,
    **builder_kwargs: Any,
):
    """A torchvision Mask R-CNN ResNet50-FPN in eval mode with loaded weights.

    ``num_classes`` defaults to whatever the state_dict encodes.
    ``builder_kwargs`` pass through to ``maskrcnn_resnet50_fpn`` (the escape
    hatch for checkpoints trained with non-default constructor arguments).
    """
    import torch
    from torchvision.models.detection import maskrcnn_resnet50_fpn

    state_dict = torch.load(weights_path, weights_only=True, map_location="cpu")
    encoded = read_num_classes(state_dict)
    if num_classes is None:
        num_classes = encoded
    elif num_classes != encoded:
        raise ValueError(
            f"config says num_classes={num_classes} but the state_dict at "
            f"{weights_path} encodes {encoded}"
        )
    model = maskrcnn_resnet50_fpn(
        weights=None, weights_backbone=None, num_classes=num_classes,
        **builder_kwargs,
    )
    model.load_state_dict(state_dict)
    model.eval()
    if device is not None:
        model.to(device)
    logger.info(
        "built maskrcnn_resnet50_fpn (num_classes=%d) from %s",
        num_classes, weights_path,
    )
    return model


def build_sam(checkpoint_path: Path | str, model_type: str = "vit_h", *, device=None):
    """A SAM model from the official segment-anything package (optional extra)."""
    try:
        from segment_anything import sam_model_registry
    except ImportError as err:
        raise ImportError(
            "SAM support needs the optional extra: "
            "pip install 'semantic-kinematics[sam]'"
        ) from err
    sam = sam_model_registry[model_type](checkpoint=str(checkpoint_path))
    if device is not None:
        sam.to(device)
    return sam
