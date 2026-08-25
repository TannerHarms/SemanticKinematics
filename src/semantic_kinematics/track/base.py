"""Tracker and TrackTransform ABCs and registries."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import ClassVar

import pydantic

from semantic_kinematics.config.models import SchemeConfig
from semantic_kinematics.core.detections import DetectionSet
from semantic_kinematics.core.tracks import Space, TrackSet
from semantic_kinematics.core.video import VideoSource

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

logger = logging.getLogger("semantic_kinematics.track")


class Tracker(ABC):
    """Associates detections across frames into sensor-space tracks.

    Implementations should stream frames via ``video.pairs()`` when they
    need pixels (the correlation tracker does) and must not mutate
    ``detections``. Trackers that work purely on detections may ignore
    ``video``.
    """

    name: ClassVar[str]
    config_model: ClassVar[type[pydantic.BaseModel]]

    def __init__(self, config: pydantic.BaseModel, *,
                 min_track_length: int = 3) -> None:
        self.config = config
        self.min_track_length = min_track_length

    @abstractmethod
    def track(self, video: VideoSource, detections: DetectionSet) -> TrackSet:
        ...


class TrackTransform(ABC):
    """A named, composable operation on a TrackSet (cull, merge, smooth, ...).

    ``space`` declares which coordinate space the op must run in; the
    pipeline runner groups sensor-space ops before calibration and
    world-space ops after it, preserving each group's configured order.
    """

    name: ClassVar[str]
    config_model: ClassVar[type[pydantic.BaseModel]]
    space: ClassVar[Space]

    def __init__(self, config: pydantic.BaseModel) -> None:
        self.config = config

    @abstractmethod
    def __call__(self, tracks: TrackSet) -> TrackSet:
        ...


_TRACKERS: dict[str, type[Tracker]] = {}
_TRANSFORMS: dict[str, type[TrackTransform]] = {}


def register_tracker(cls: type[Tracker]) -> type[Tracker]:
    for attr in ("name", "config_model"):
        if not hasattr(cls, attr):
            raise TypeError(f"{cls.__name__} must declare `{attr}`")
    if cls.name in _TRACKERS and _TRACKERS[cls.name] is not cls:
        raise ValueError(f"tracker {cls.name!r} is already registered")
    _TRACKERS[cls.name] = cls
    return cls


def register_transform(cls: type[TrackTransform]) -> type[TrackTransform]:
    for attr in ("name", "config_model", "space"):
        if not hasattr(cls, attr):
            raise TypeError(f"{cls.__name__} must declare `{attr}`")
    if cls.name in _TRANSFORMS and _TRANSFORMS[cls.name] is not cls:
        raise ValueError(f"track transform {cls.name!r} is already registered")
    _TRANSFORMS[cls.name] = cls
    return cls


def get_tracker(name: str) -> type[Tracker]:
    if name not in _TRACKERS:
        known = ", ".join(sorted(_TRACKERS)) or "(none)"
        raise KeyError(f"unknown tracker {name!r}; registered: {known}")
    return _TRACKERS[name]


def get_transform(name: str) -> type[TrackTransform]:
    if name not in _TRANSFORMS:
        known = ", ".join(sorted(_TRANSFORMS)) or "(none)"
        raise KeyError(f"unknown track transform {name!r}; registered: {known}")
    return _TRANSFORMS[name]


def registered_trackers() -> list[str]:
    return sorted(_TRACKERS)


def registered_transforms() -> list[str]:
    return sorted(_TRANSFORMS)


def _validated(cls, scheme: SchemeConfig, kind: str) -> pydantic.BaseModel:
    try:
        return cls.config_model.model_validate(scheme.params)
    except pydantic.ValidationError as err:
        raise ValueError(
            f"invalid params for {kind} {scheme.scheme!r}:\n{err}"
        ) from err


def build_tracker(scheme: SchemeConfig, *, min_track_length: int = 3) -> Tracker:
    cls = get_tracker(scheme.scheme)
    params = _validated(cls, scheme, "tracker")
    logger.info("tracker %s: %s", scheme.scheme, params)
    return cls(params, min_track_length=min_track_length)


def build_transform(scheme: SchemeConfig) -> TrackTransform:
    cls = get_transform(scheme.scheme)
    params = _validated(cls, scheme, "track transform")
    return cls(params)
