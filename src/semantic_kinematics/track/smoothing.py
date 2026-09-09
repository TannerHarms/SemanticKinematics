"""Trajectory smoothing and batch culling transforms.

``smooth`` ports ``trajectory.smooth`` from ``legacy/src/Trajectory``: a
median filter to knock out single-sample association glitches, then a
gaussian to round off pixel-quantization jitter, each applied per axis with
the legacy clamping (filter size never exceeds the track length; the clamped
``gaussian_filter`` value is passed as the *sigma*, exactly as the original
did). It is declared world-space because the legacy pipeline smoothed after
calibration — the runner preserves that ordering.

That sigma reading is faithful but is very likely a 2024 defect rather than
a design choice: the original named its local variable ``gauss_size`` and
then handed it to ``gaussian_filter1d``, whose second positional argument is
the sigma. At the paper's ``gaussian_filter: 10`` the result is an 81-tap
kernel spanning 2.7 s at 30 fps — a third of an 8 s analysis window — which
on the TurtlePonds run moves each position 0.84 mm (1.6x the 0.54 mm noise
amplitude it removes), destroys 26% of total path length, and passes only
74% of a 2.7 s orbital signal. A kernel whose *support* is 10 samples
(``gaussian_filter: 1.667`` with ``gaussian_radius: 5``) passes 99%. Both
are reachable from config; the paper run is the former.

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
    #: Kernel half-width in samples. ``None`` leaves scipy's ``truncate=4.0``,
    #: which at the legacy sigma of 10 spans 81 taps -- 2.7 s at 30 fps, a
    #: third of an 8 s analysis window. Set it to express a filter whose
    #: support is the number the 2024 parameter file appears to have meant.
    gaussian_radius: int | None = None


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
                # float, not int: the field is typed float, and int() here
                # silently truncated any fractional sigma (10/6 -> 1). For
                # the legacy integer setting the two agree exactly, so this
                # does not disturb the 2024 reproduction.
                sigma = float(min(cfg.gaussian_filter, n))
                extra = ({} if cfg.gaussian_radius is None
                         else {"radius": int(cfg.gaussian_radius)})
                x = gaussian_filter1d(x, sigma, mode="nearest", **extra)
                y = gaussian_filter1d(y, sigma, mode="nearest", **extra)
            smoothed.append(Track(
                track_id=trk.track_id,
                frames=trk.frames,
                positions=np.column_stack((x, y)).astype(np.float64),
                observed=trk.observed,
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
