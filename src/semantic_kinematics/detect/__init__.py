"""Detection stage: pluggable per-frame detectors.

Built-ins: ``tiled_maskrcnn`` (the paper detector) and ``blob`` (a trivial
threshold detector used as the test workhorse). Register your own with
:func:`register_detector` — see ``Detector`` for the ~10-line recipe.
"""

from semantic_kinematics.detect.base import (
    Detector,
    build_detector,
    get_detector,
    register_detector,
    registered_detectors,
)

# Import built-ins so they self-register.
from semantic_kinematics.detect import blob as _blob  # noqa: E402, F401
from semantic_kinematics.detect import maskrcnn as _maskrcnn  # noqa: E402, F401

__all__ = [
    "Detector",
    "build_detector",
    "get_detector",
    "register_detector",
    "registered_detectors",
]
