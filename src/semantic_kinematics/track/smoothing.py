"""Trajectory smoothing and batch culling transforms.

``smooth`` ports ``trajectory.smooth`` from ``legacy/src/Trajectory``: a
median filter to knock out single-sample association glitches, then a
gaussian to round off pixel-quantization jitter, each applied per axis with
the legacy clamping (filter size never exceeds the track length; the clamped
``gaussian_filter`` value is passed as the *sigma*, exactly as the original
did). It is declared world-space because the legacy pipeline smoothed after
calibration — the runner preserves that ordering.

``cull`` is the batch form of the length filter (no keep-if-active clause —
that rule only exists inside the tracker's per-step loop).
"""

from __future__ import annotations

import logging

import numpy as np
import pydantic
from scipy.ndimage import gaussian_filter1d, median_filter

from semantic_kinematics.core.tracks import Track, TrackSet
from semantic_kinematics.track.base import TrackTransform, register_transform

__all__ = ["CullConfig", "CullTransform", "SmoothConfig", "SmoothTransform"]

logger = logging.getLogger("semantic_kinematics.track")


class SmoothConfig(pydantic.BaseModel):
    """Filter sizes; either set to 0 disables that filter (legacy truthiness)."""

    model_config = pydantic.ConfigDict(extra="forbid")

    median_filter: int = 5
    #: Gaussian sigma in samples (legacy passed the clamped size as sigma).
    gaussian_filter: float = 10.0


@register_transform
class SmoothTransform(TrackTransform):
    """Median-then-gaussian smoothing of each track's x and y series."""

    name = "smooth"
    config_model = SmoothConfig
    space = "world"

    def __call__(self, tracks: TrackSet) -> TrackSet:
        cfg: SmoothConfig = self.config
        smoothed = []
        for trk in tracks:
            x = trk.positions[:, 0].copy()
            y = trk.positions[:, 1].copy()
            n = len(trk)
            if cfg.median_filter:
                size = int(min(cfg.median_filter, n))
                x = median_filter(x, size, mode="nearest")
                y = median_filter(y, size, mode="nearest")
            if cfg.gaussian_filter:
                sigma = int(min(cfg.gaussian_filter, n))
                x = gaussian_filter1d(x, sigma, mode="nearest")
                y = gaussian_filter1d(y, sigma, mode="nearest")
            smoothed.append(Track(
                track_id=trk.track_id,
                frames=trk.frames,
                positions=np.column_stack((x, y)).astype(np.float64),
            ))
        return tracks.with_tracks(smoothed)


class CullConfig(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid")

    min_length: int = 3


@register_transform
class CullTransform(TrackTransform):
    """Drop tracks shorter than ``min_length`` samples."""

    name = "cull"
    config_model = CullConfig
    space = "sensor"

    def __call__(self, tracks: TrackSet) -> TrackSet:
        cfg: CullConfig = self.config
        kept = [t for t in tracks if len(t) >= cfg.min_length]
        if len(kept) != len(tracks):
            logger.info(
                "cull: dropped %d of %d tracks shorter than %d",
                len(tracks) - len(kept), len(tracks), cfg.min_length,
            )
        return tracks.with_tracks(kept)
