"""Pydantic v2 models for the pipeline configuration.

The tree mirrors a cleaned-up version of the legacy JSON parameter files
(file_structure / recording / detection / tracking / lgr / output), with the
machine-specific absolute paths replaced by model-registry names and the
misleading knobs renamed (``analysis_increment`` was in fact the finite-time
horizon; it is ``window_time`` here).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = [
    "CalibrationConfig",
    "KinematicsConfig",
    "MetricStyle",
    "ModelSpec",
    "PipelineConfig",
    "RegressionConfig",
    "SchemeConfig",
    "TrackingConfig",
    "VideoConfig",
    "VisualizationConfig",
]


class ModelSpec(BaseModel):
    """Where a model's weights come from: registry name, local path, or URL.

    Exactly one of ``name``/``path``/``url`` must be set. ``sha256`` is
    required with ``url`` and optional (extra verification) with ``path``.
    """

    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    path: Path | None = None
    url: str | None = None
    sha256: str | None = None
    options: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _exactly_one_source(self) -> ModelSpec:
        sources = [s for s in (self.name, self.path, self.url) if s is not None]
        if len(sources) != 1:
            raise ValueError("exactly one of name/path/url must be set")
        if self.url is not None and self.sha256 is None:
            raise ValueError("a url source requires sha256")
        return self


class SchemeConfig(BaseModel):
    """A pluggable scheme selection: registry key plus scheme-owned params.

    ``params`` is validated against the scheme's declared config model when
    the scheme is built, not here — that keeps the scheme set open to
    third-party registrations while still rejecting unknown keys.
    """

    model_config = ConfigDict(extra="forbid")

    scheme: str
    params: dict[str, Any] = Field(default_factory=dict)


class VideoConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: Path
    #: Frames per second. None probes the container metadata; set it
    #: explicitly for scientific runs (container fps is often approximate).
    frame_rate: float | None = None
    #: (start, stop), stop exclusive; None = the whole file.
    frame_range: tuple[int, int] | None = None


class CalibrationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    camera_matrix: list[list[float]] | None = None
    distortion_coefficients: list[float] | None = None
    homography_matrix: list[list[float]] | None = None
    rotation: list[list[float]] | None = None
    center_translation: tuple[float, float] = (0.0, 0.0)
    #: Flip the world y-axis so +y points up and vorticity signs agree with
    #: physical rotation. Set false to reproduce legacy world coordinates.
    world_y_up: bool = True

    def to_model(self, frame_rate: float):
        """Build the runtime :class:`~semantic_kinematics.core.CalibrationModel`."""
        from semantic_kinematics.core.calibration import CalibrationModel

        def arr(value, dtype=np.float64):
            return None if value is None else np.array(value, dtype=dtype)

        rotation = arr(self.rotation)
        return CalibrationModel(
            camera_matrix=arr(self.camera_matrix),
            distortion=arr(self.distortion_coefficients),
            homography=arr(self.homography_matrix),
            rotation=np.eye(2) if rotation is None else rotation,
            translation=np.array(self.center_translation, dtype=np.float64),
            frame_rate=frame_rate,
            world_y_up=self.world_y_up,
        )


class TrackingConfig(SchemeConfig):
    model_config = ConfigDict(extra="forbid")

    #: Tracks shorter than this are culled (unless still active in the
    #: current frame, matching the legacy rule).
    min_track_length: int = 3
    #: Named track transforms applied in order; the runner inserts the
    #: sensor->world calibration between sensor-space and world-space ops.
    postprocess: list[SchemeConfig] = Field(default_factory=list)


class RegressionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal[
        "pseudoinverse",
        "gaussian",
        "legacy_radial_gaussian",
        "library",
    ] = "pseudoinverse"
    regularization: float = 0.0
    #: Kernel bandwidth for the gaussian family; None = estimate from data
    #: (legacy: std of neighbor separation norms).
    sigma: float | None = None
    #: Polynomial order for kind="library" (lgr.fit_library_deformation).
    order: int = 1


class KinematicsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    #: World-time interval (seconds) to analyze; None = all observed times.
    flow_time_domain: tuple[float, float] | None = None
    #: Finite-time horizon Tmax per analysis window (the legacy
    #: `analysis_increment`), in seconds.
    window_time: float = 1.0
    k_neighbors: int = 25
    regression: RegressionConfig = Field(default_factory=RegressionConfig)
    metrics: list[str] = Field(
        default_factory=lambda: ["vort", "ftle", "lavd", "dra"]
    )
    #: Reproduce the legacy vorticity sign (a `-1**c` precedence accident
    #: made it the negative of the standard convention).
    legacy_vorticity_sign: bool = False


class MetricStyle(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cmap: str = "bwr"
    #: (lo, hi); either side None = auto from data statistics.
    clim: tuple[float | None, float | None] = (None, None)


class VisualizationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    #: SAM checkpoint for mask overlays; None disables the sam_masks renderer.
    sam: ModelSpec | None = None
    sam_model_type: Literal["vit_h", "vit_l", "vit_b"] = "vit_h"
    #: SAM masks larger than this (pixels) are discarded as background grabs.
    mask_size_threshold: int = 10000
    #: Renderer ops applied in order per frame.
    renderers: list[str] = Field(
        default_factory=lambda: ["darken", "field_overlay", "dots"]
    )
    image_format: Literal["png", "jpeg"] = "png"
    jpeg_quality: int = 90
    metrics: dict[str, MetricStyle] = Field(default_factory=dict)
    #: scipy RBFInterpolator options for the world-space field overlay.
    field_interpolation: dict[str, Any] = Field(
        default_factory=lambda: {"kernel": "linear", "smoothing": 0.02}
    )
    #: Binary image masking the flow region in the frame; None = whole frame.
    flow_mask: Path | None = None
    output_framerate: float | None = None


class PipelineConfig(BaseModel):
    """Root configuration: one file drives the full pipeline."""

    model_config = ConfigDict(extra="forbid")

    name: str
    #: All relative paths in this config resolve against the config file's
    #: directory joined with base_dir.
    base_dir: Path = Path(".")
    artifacts_dir: Path = Path("artifacts")
    device: str = "auto"
    #: Modules imported before scheme lookup so third-party detectors and
    #: trackers can register themselves.
    plugins: list[str] = Field(default_factory=list)

    video: VideoConfig
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    detection: SchemeConfig
    tracking: TrackingConfig
    kinematics: KinematicsConfig = Field(default_factory=KinematicsConfig)
    visualization: VisualizationConfig = Field(default_factory=VisualizationConfig)

    @model_validator(mode="after")
    def _validate_device(self) -> PipelineConfig:
        d = self.device
        if d not in ("auto", "cpu", "cuda") and not d.startswith("cuda:"):
            hint = (
                " (the legacy value 'gpu' was never valid — use 'cuda' or 'auto')"
                if d == "gpu" else ""
            )
            raise ValueError(f"device must be auto/cpu/cuda[:N], got {d!r}{hint}")
        return self
