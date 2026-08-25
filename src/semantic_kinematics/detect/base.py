"""Detector ABC and registry.

A custom detector is ~10 lines::

    import pydantic
    from semantic_kinematics.detect import Detector, register_detector

    class MyConfig(pydantic.BaseModel):
        threshold: float = 0.5

    @register_detector
    class MyDetector(Detector):
        name = "mine"
        config_model = MyConfig

        def detect_frame(self, frame, frame_index):
            ...  # return a FrameDetections with sensor (x, y) centroids

then select it in config as ``detection: {scheme: mine, params: {...}}``.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import ClassVar

import numpy as np
import pydantic

from semantic_kinematics.config.models import SchemeConfig
from semantic_kinematics.core.detections import DetectionSet, FrameDetections
from semantic_kinematics.core.video import VideoSource

__all__ = [
    "Detector",
    "build_detector",
    "get_detector",
    "register_detector",
    "registered_detectors",
]

logger = logging.getLogger("semantic_kinematics.detect")


class Detector(ABC):
    """Per-frame object detector.

    Subclasses declare ``name`` (the registry key) and ``config_model`` (a
    pydantic model validating their ``params`` section). ``detect_frame``
    receives ``(H, W, 3)`` uint8 RGB and must return centroids in sensor
    ``(x, y)`` per the package coordinate contract.
    """

    name: ClassVar[str]
    config_model: ClassVar[type[pydantic.BaseModel]]

    def __init__(self, config: pydantic.BaseModel, *, device=None) -> None:
        self.config = config
        self.device = device

    @abstractmethod
    def detect_frame(self, frame: np.ndarray, frame_index: int) -> FrameDetections:
        ...

    def iter_frames(self, video: VideoSource) -> Iterator[FrameDetections]:
        """Stream detections; override for batched inference."""
        for index, frame in video:
            yield self.detect_frame(frame, index)

    def run(self, video: VideoSource, *, frame_rate: float | None = None
            ) -> DetectionSet:
        """Detect over the whole (ranged) video and assemble a DetectionSet."""
        frames = tuple(self.iter_frames(video))
        return DetectionSet(
            frames=frames,
            video_fingerprint=video.fingerprint,
            frame_shape=video.shape,
            frame_rate=frame_rate if frame_rate is not None else video.fps,
        )


_REGISTRY: dict[str, type[Detector]] = {}


def register_detector(cls: type[Detector]) -> type[Detector]:
    """Class decorator adding a Detector subclass to the registry."""
    for attr in ("name", "config_model"):
        if not hasattr(cls, attr):
            raise TypeError(f"{cls.__name__} must declare `{attr}`")
    if cls.name in _REGISTRY and _REGISTRY[cls.name] is not cls:
        raise ValueError(f"detector {cls.name!r} is already registered")
    _REGISTRY[cls.name] = cls
    return cls


def get_detector(name: str) -> type[Detector]:
    if name not in _REGISTRY:
        known = ", ".join(sorted(_REGISTRY)) or "(none)"
        raise KeyError(f"unknown detector {name!r}; registered: {known}")
    return _REGISTRY[name]


def registered_detectors() -> list[str]:
    return sorted(_REGISTRY)


def build_detector(scheme: SchemeConfig, *, device=None) -> Detector:
    """Instantiate the selected detector with fully validated params."""
    cls = get_detector(scheme.scheme)
    try:
        params = cls.config_model.model_validate(scheme.params)
    except pydantic.ValidationError as err:
        raise ValueError(
            f"invalid params for detector {scheme.scheme!r}:\n{err}"
        ) from err
    logger.info("detector %s: %s", scheme.scheme, params)
    return cls(params, device=device)
