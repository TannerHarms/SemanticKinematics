"""Fine-tuning boundary — declared now, implemented in phase 2.

The contract: training consumes a :class:`PixelListAnnotationDataset`,
builds the architecture through
:func:`semantic_kinematics.models.builders.build_maskrcnn`-compatible code
(so it can only ever produce a plain state_dict), and lands the result in
the model cache where a config ``detection.params.model.path`` (or a new
registry entry) picks it up.
"""

from __future__ import annotations

from pathlib import Path

__all__ = ["train_maskrcnn"]


def train_maskrcnn(
    annotations_dir: Path,
    output_path: Path,
    *,
    epochs: int = 100,
    device: str = "auto",
) -> Path:
    """Fine-tune a Mask R-CNN detector on annotated frames. Phase 2.

    Planned: standard torchvision detection loop (SGD + warmup, per-epoch
    mAP eval on a held-out split), writing ``output_path`` as a state_dict
    plus a JSON sidecar of training provenance.
    """
    raise NotImplementedError(
        "detector fine-tuning is the phase-2 milestone; "
        "see docs/specs/index.md"
    )
