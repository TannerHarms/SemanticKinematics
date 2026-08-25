"""Trajectory containers.

One :class:`Track`/:class:`TrackSet` pair replaces the legacy dual
representation (a list-based ``trajectory`` built by the tracker and a
numpy-based ``SimpleParticle`` rebuilt by every loader). Tracks are ragged
and identity-preserving; the dense array form that LGR wants is produced by
the adapter in :mod:`semantic_kinematics.kinematics`, not stored here.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

__all__ = ["Space", "Track", "TrackSet"]

Space = Literal["sensor", "world"]


@dataclass(frozen=True, eq=False)
class Track:
    """One tracked object.

    ``frames`` are global frame indices (int64, strictly increasing, gaps
    allowed); ``positions`` are ``(T, 2)`` float64 in the owning set's
    coordinate space.
    """

    track_id: int
    frames: np.ndarray
    positions: np.ndarray

    def __post_init__(self) -> None:
        if self.frames.ndim != 1:
            raise ValueError(f"frames must be 1-D, got shape {self.frames.shape}")
        if self.positions.shape != (self.frames.size, 2):
            raise ValueError(
                f"positions must be ({self.frames.size}, 2), "
                f"got {self.positions.shape}"
            )
        if self.frames.size > 1 and not np.all(np.diff(self.frames) > 0):
            raise ValueError("frames must be strictly increasing")

    def __len__(self) -> int:
        return int(self.frames.size)

    @property
    def start_frame(self) -> int:
        return int(self.frames[0])

    @property
    def end_frame(self) -> int:
        return int(self.frames[-1])


@dataclass(frozen=True, eq=False)
class TrackSet:
    """A set of tracks in one coordinate space.

    ``frame_range`` is ``(first, last)`` inclusive over the frames the
    tracker processed (not merely the frames where tracks exist).
    """

    tracks: tuple[Track, ...]
    space: Space
    frame_rate: float
    frame_range: tuple[int, int]

    @property
    def n_tracks(self) -> int:
        return len(self.tracks)

    def lengths(self) -> np.ndarray:
        return np.array([len(t) for t in self.tracks], dtype=np.int64)

    def times(self, track: Track) -> np.ndarray:
        """World time (seconds) of one track's samples: ``frames / frame_rate``."""
        return track.frames.astype(np.float64) / self.frame_rate

    def with_tracks(self, tracks: Iterable[Track], *, space: Space | None = None
                    ) -> TrackSet:
        """A copy holding ``tracks``, optionally moved to another space."""
        new = replace(self, tracks=tuple(tracks))
        if space is not None:
            new = replace(new, space=space)
        return new

    def __iter__(self):
        return iter(self.tracks)

    def __len__(self) -> int:
        return len(self.tracks)
