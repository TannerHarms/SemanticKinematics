"""Detector training: annotated-frame datasets now, fine-tuning in phase 2.

The dataset reader exists so the committed annotations under
``data/annotations/`` are validated by tests from day one; the training
loop itself (``semkin train``) is a declared boundary, not yet implemented.
"""

from semantic_kinematics.training.dataset import PixelListAnnotationDataset

__all__ = ["PixelListAnnotationDataset"]
