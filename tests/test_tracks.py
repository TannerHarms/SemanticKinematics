"""Track/TrackSet invariants."""

from __future__ import annotations

import numpy as np
import pytest

from semantic_kinematics.core.tracks import Track, TrackSet


def _track(track_id: int, frames: list[int]) -> Track:
    f = np.array(frames, dtype=np.int64)
    return Track(track_id=track_id, frames=f,
                 positions=np.column_stack([f.astype(float), f.astype(float)]))


def test_track_invariants() -> None:
    t = _track(0, [2, 3, 5])
    assert len(t) == 3 and t.start_frame == 2 and t.end_frame == 5
    with pytest.raises(ValueError, match="strictly increasing"):
        _track(0, [2, 2, 3])
    with pytest.raises(ValueError, match="positions"):
        Track(track_id=0, frames=np.array([1, 2]), positions=np.zeros((3, 2)))


def test_trackset_times_and_lengths() -> None:
    ts = TrackSet(tracks=(_track(0, [0, 1]), _track(1, [0, 1, 2])),
                  space="sensor", frame_rate=10.0, frame_range=(0, 2))
    assert ts.lengths().tolist() == [2, 3]
    assert np.allclose(ts.times(ts.tracks[1]), [0.0, 0.1, 0.2])


def test_with_tracks_moves_space() -> None:
    ts = TrackSet(tracks=(_track(0, [0, 1]),), space="sensor",
                  frame_rate=10.0, frame_range=(0, 1))
    world = ts.with_tracks(ts.tracks, space="world")
    assert world.space == "world" and ts.space == "sensor"
