"""Tracking stage: pluggable trackers plus composable track transforms.

Built-in tracker: ``simple_correlation`` (the paper tracker — normalized
cross-correlation template matching validated by KD-tree association).
Built-in transforms: ``cull`` and ``merge`` (sensor space), ``smooth``
(world space; the legacy pipeline smoothed after calibration and the runner
preserves that ordering via each transform's ``space`` attribute).
"""

# Import built-ins so they self-register.
from semantic_kinematics.track import correlation as _correlation  # noqa: E402, F401
from semantic_kinematics.track import merging as _merging  # noqa: E402, F401
from semantic_kinematics.track import smoothing as _smoothing  # noqa: E402, F401
from semantic_kinematics.track import stitching as _stitching  # noqa: E402, F401
from semantic_kinematics.track.base import (
    Tracker,
    TrackTransform,
    build_tracker,
    build_transform,
    get_tracker,
    get_transform,
    register_tracker,
    register_transform,
    registered_trackers,
    registered_transforms,
)

__all__ = [
    "TrackTransform",
    "Tracker",
    "build_tracker",
    "build_transform",
    "get_tracker",
    "get_transform",
    "register_tracker",
    "register_transform",
    "registered_trackers",
    "registered_transforms",
]
