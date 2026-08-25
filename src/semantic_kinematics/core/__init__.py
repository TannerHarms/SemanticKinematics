"""Core data model: geometry contract, detections, tracks, calibration, video.

Everything downstream (detectors, trackers, kinematics, rendering) speaks the
types defined here. The coordinate contract lives in :mod:`.geometry` and is
deliberately the only place where (row, col) and (x, y) meet.
"""

from semantic_kinematics.core.calibration import CalibrationModel
from semantic_kinematics.core.detections import (
    DetectionSet,
    FrameDetections,
    InstanceMasks,
)
from semantic_kinematics.core.geometry import (
    expand_bbox_xyxy,
    rc_to_xy,
    xy_to_rc,
)
from semantic_kinematics.core.tracks import Space, Track, TrackSet
from semantic_kinematics.core.video import VideoSource

__all__ = [
    "CalibrationModel",
    "DetectionSet",
    "FrameDetections",
    "InstanceMasks",
    "Space",
    "Track",
    "TrackSet",
    "VideoSource",
    "expand_bbox_xyxy",
    "rc_to_xy",
    "xy_to_rc",
]
