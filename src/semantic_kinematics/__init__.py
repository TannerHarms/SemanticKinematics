"""SemanticKinematics: flow physics from tracked objects in video.

Detection (tiled Mask R-CNN), tracking (cross-correlation), camera
calibration, and Lagrangian gradient regression (via the external ``lgr``
package), driven by a single validated config file.

``PRIMARY_API`` lists the supported entry points; everything else is
implementation detail and may move between releases.
"""

from __future__ import annotations

from semantic_kinematics.config import PipelineConfig, load_config
from semantic_kinematics.core import (
    CalibrationModel,
    DetectionSet,
    FrameDetections,
    Track,
    TrackSet,
    VideoSource,
)
from semantic_kinematics.detect import Detector, register_detector
from semantic_kinematics.kinematics import (
    KinematicsResult,
    register_window_metric,
    run_kinematics,
)
from semantic_kinematics.pipeline import run_pipeline
from semantic_kinematics.track import (
    Tracker,
    TrackTransform,
    register_tracker,
    register_transform,
)

__version__ = "0.1.0"

PRIMARY_API: tuple[str, ...] = (
    "load_config",
    "run_pipeline",
    "run_kinematics",
    "Detector",
    "Tracker",
    "TrackTransform",
    "register_detector",
    "register_tracker",
    "register_transform",
    "register_window_metric",
    "CalibrationModel",
    "TrackSet",
    "VideoSource",
)

__all__ = [
    "CalibrationModel",
    "DetectionSet",
    "Detector",
    "FrameDetections",
    "KinematicsResult",
    "PRIMARY_API",
    "PipelineConfig",
    "Track",
    "TrackSet",
    "TrackTransform",
    "Tracker",
    "VideoSource",
    "__version__",
    "load_config",
    "register_detector",
    "register_tracker",
    "register_transform",
    "register_window_metric",
    "run_kinematics",
    "run_pipeline",
]
