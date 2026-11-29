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


def read_architecture(state_dict: dict[str, Any]) -> str:
    """Which torchvision Mask R-CNN variant a state_dict belongs to.

    The v2 variant (torchvision >= 0.13) has a conv-FC box head and
    BatchNorm throughout; v1 has the fc6/fc7 box head. The key names are
    unambiguous — the fine-tuned paper models turned out to be v2, which is
    why this is detected rather than assumed.
    """
    if "roi_heads.box_head.fc6.weight" in state_dict:
        return "maskrcnn_resnet50_fpn"
    if "roi_heads.box_head.0.0.weight" in state_dict:
        return "maskrcnn_resnet50_fpn_v2"
    raise ValueError(
        "unrecognized Mask R-CNN state_dict: neither the v1 fc6 head nor "
        "the v2 conv-FC head is present"
    )


def build_maskrcnn(
    weights_path: Path | str,
    *,
    num_classes: int | None = None,
    device=None,
    **builder_kwargs: Any,
):
    """A torchvision Mask R-CNN ResNet50-FPN in eval mode with loaded weights.

    ``num_classes`` defaults to whatever the state_dict encodes, and the
    v1/v2 architecture variant is detected from the state_dict keys.
    ``builder_kwargs`` pass through to the torchvision builder (the escape
    hatch for checkpoints trained with non-default constructor arguments).
    """
    import torch
    from torchvision.models.detection import (
        maskrcnn_resnet50_fpn,
        maskrcnn_resnet50_fpn_v2,
    )

    state_dict = torch.load(weights_path, weights_only=True, map_location="cpu")
    encoded = read_num_classes(state_dict)
    if num_classes is None:
        num_classes = encoded
    elif num_classes != encoded:
        raise ValueError(
            f"config says num_classes={num_classes} but the state_dict at "
            f"{weights_path} encodes {encoded}"
        )
    architecture = read_architecture(state_dict)
    builder = (maskrcnn_resnet50_fpn_v2
               if architecture == "maskrcnn_resnet50_fpn_v2"
               else maskrcnn_resnet50_fpn)
    model = builder(
        weights=None, weights_backbone=None, num_classes=num_classes,
        **builder_kwargs,
    )
    model.load_state_dict(state_dict)
    model.eval()
    if device is not None:
        model.to(device)
    logger.info(
        "built %s (num_classes=%d) from %s",
        architecture, num_classes, weights_path,
    )
    return model


def build_sam(checkpoint_path: Path | str, model_type: str = "vit_h", *, device=None):
    """A SAM model from the official segment-anything package (installed separately)."""
    try:
        from segment_anything import sam_model_registry
    except ImportError as err:
        raise ImportError(
            "SAM support needs Meta's segment-anything package, which is "
            "installed separately: pip install "
            "git+https://github.com/facebookresearch/segment-anything.git"
        ) from err
    sam = sam_model_registry[model_type](checkpoint=str(checkpoint_path))
    if device is not None:
        sam.to(device)
    return sam
