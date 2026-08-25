"""Kinematics: the bridge from tracked objects to LCS metrics via lgr.

This subpackage replaces the vendored ``legacy/src/LGR`` with calls into the
maintained ``lgr`` package, keeping the legacy *semantics* (windowing
epsilon, composition-based FTLE, the paper-era radial-Gaussian kernel) while
shedding its bugs — each deviation is documented at the definition that
makes it. Import boundary: nothing here imports torch or cv2.
"""

from __future__ import annotations

from semantic_kinematics.kinematics.adapter import (
    analysis_windows,
    to_trajectory_data,
)
from semantic_kinematics.kinematics.engine import KinematicsResult, run_kinematics
from semantic_kinematics.kinematics.kernels import (
    LegacyRadialGaussianRegression,
    build_regression,
)
from semantic_kinematics.kinematics.metrics import (
    WindowMetric,
    get_window_metric,
    register_window_metric,
    registered_window_metrics,
)

__all__ = [
    "KinematicsResult",
    "LegacyRadialGaussianRegression",
    "WindowMetric",
    "analysis_windows",
    "build_regression",
    "get_window_metric",
    "register_window_metric",
    "registered_window_metrics",
    "run_kinematics",
    "to_trajectory_data",
]
