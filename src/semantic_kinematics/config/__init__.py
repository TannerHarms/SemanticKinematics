"""Config system: pydantic-validated pipeline configuration, YAML or JSON.

One file drives the whole pipeline. Scheme-bearing sections (detection,
tracking, post-processing) carry ``{scheme, params}`` where ``params`` is
validated against the registered scheme's own config model at build time, so
third-party schemes get exactly the validation built-ins get.
"""

from semantic_kinematics.config.loading import load_config
from semantic_kinematics.config.models import (
    CalibrationConfig,
    KinematicsConfig,
    ModelSpec,
    PipelineConfig,
    RegressionConfig,
    SchemeConfig,
    TrackingConfig,
    VideoConfig,
    VisualizationConfig,
)

__all__ = [
    "CalibrationConfig",
    "KinematicsConfig",
    "ModelSpec",
    "PipelineConfig",
    "RegressionConfig",
    "SchemeConfig",
    "TrackingConfig",
    "VideoConfig",
    "VisualizationConfig",
    "load_config",
]
