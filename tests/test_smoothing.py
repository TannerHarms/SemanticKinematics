"""SmoothTransform's filter chain and clamping; CullTransform's length filter."""

from __future__ import annotations

import numpy as np

from semantic_kinematics.core.tracks import Track, TrackSet
from semantic_kinematics.track.smoothing import (
    CullConfig,
    CullTransform,
    SmoothConfig,
    SmoothTransform,
)


def make_track(track_id: int, positions, start: int = 0) -> Track:
    positions = np.asarray(positions, dtype=np.float64).reshape(-1, 2)
    frames = start + np.arange(len(positions), dtype=np.int64)
    return Track(track_id=track_id, frames=frames, positions=positions)


def make_set(tracks: list[Track], space: str = "world") -> TrackSet:
    return TrackSet(
        tracks=tuple(tracks),
        space=space,
        frame_rate=1.0,
        frame_range=(0, max(t.end_frame for t in tracks)),
    )


def test_spike_on_straight_line_is_attenuated() -> None:
    # y is constant 5 with a single 45-px spike: the size-5 median filter
    # removes it entirely, and the gaussian preserves the constant, so the
    # smoothed y is flat again.
    x = np.arange(21, dtype=np.float64)
    y = np.full(21, 5.0)
    y[10] = 50.0
    track = make_track(0, np.column_stack((x, y)))

    out = SmoothTransform(SmoothConfig())(make_set([track]))

    assert out.n_tracks == 1
    smoothed = out.tracks[0]
    assert np.array_equal(smoothed.frames, track.frames)
    assert np.allclose(smoothed.positions[:, 1], 5.0, atol=1e-6)


def test_short_tracks_do_not_crash_the_clamping() -> None:
    # Filter sizes clamp to the track length: a 2-sample track gets a
    # median size of 2 and a gaussian sigma of 2; a 1-sample track gets 1.
    two = make_track(0, [(0.0, 0.0), (1.0, 1.0)])
    one = make_track(1, [(3.0, 4.0)])

    out = SmoothTransform(SmoothConfig())(make_set([two, one]))

    assert [len(t) for t in out] == [2, 1]
    for track in out:
        assert np.all(np.isfinite(track.positions))
    # A single sample has nothing to smooth against; it must be unchanged.
    assert np.allclose(out.tracks[1].positions, [(3.0, 4.0)])


def test_cull_drops_short_tracks() -> None:
    line = [(float(i), 0.0) for i in range(6)]
    tracks = [
        make_track(0, line[:2]),
        make_track(1, line[:3]),
        make_track(2, line[:5]),
    ]

    out = CullTransform(CullConfig(min_length=3))(
        make_set(tracks, space="sensor")
    )

    assert out.n_tracks == 2
    assert [t.track_id for t in out] == [1, 2]
    assert min(len(t) for t in out) == 3
