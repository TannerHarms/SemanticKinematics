"""The global symmetric stitcher."""

from __future__ import annotations

import numpy as np

from semantic_kinematics.core.tracks import Track, TrackSet
from semantic_kinematics.track.stitching import StitchConfig, stitch_tracks


def _track(track_id: int, frames: np.ndarray, positions: np.ndarray) -> Track:
    return Track(track_id=track_id, frames=frames.astype(np.int64),
                 positions=positions.astype(np.float64))


def _set(*tracks: Track) -> TrackSet:
    frames = np.concatenate([t.frames for t in tracks])
    return TrackSet(tracks=tuple(tracks), space="sensor", frame_rate=30.0,
                    frame_range=(int(frames.min()), int(frames.max())))


def test_rejoins_a_split_trajectory_across_a_gap() -> None:
    frames = np.arange(40)
    path = np.column_stack([2.0 * frames, 100.0 + 0.5 * frames])
    a = _track(0, frames[:18], path[:18])
    b = _track(1, frames[24:], path[24:])  # 6-frame gap
    stitched, joins = stitch_tracks(_set(a, b), StitchConfig())
    assert joins == 1 and len(stitched) == 1
    track = stitched.tracks[0]
    # Gap filled: frames contiguous, interpolated positions on the line.
    assert np.array_equal(track.frames, frames)
    np.testing.assert_allclose(track.positions, path, atol=1e-9)


def test_chains_join_in_one_call() -> None:
    frames = np.arange(60)
    path = np.column_stack([3.0 * frames, 50.0 + frames])
    parts = [_track(i, frames[s], path[s]) for i, s in enumerate(
        [slice(0, 15), slice(18, 33), slice(36, 60)])]
    stitched, joins = stitch_tracks(_set(*parts), StitchConfig())
    assert joins == 2 and len(stitched) == 1
    assert np.array_equal(stitched.tracks[0].frames, frames)


def test_velocity_gate_rejects_a_crossing_decoy() -> None:
    frames = np.arange(30)
    a = _track(0, frames[:14],
               np.column_stack([2.0 * frames[:14], np.full(14, 100.0)]))
    # Decoy starts near a's extrapolated position but moves the other way.
    decoy_frames = frames[17:]
    decoy = _track(1, decoy_frames,
                   np.column_stack([34.0 - 2.0 * (decoy_frames - 17),
                                    np.full(len(decoy_frames), 100.0)]))
    stitched, joins = stitch_tracks(_set(a, decoy), StitchConfig())
    assert joins == 0 and len(stitched) == 2


def test_never_joins_time_overlapping_tracks() -> None:
    frames = np.arange(20)
    a = _track(0, frames, np.column_stack([frames * 1.0, frames * 0.0 + 5]))
    b = _track(1, frames + 10,
               np.column_stack([10.0 + frames, np.full(20, 5.0)]))
    stitched, joins = stitch_tracks(_set(a, b), StitchConfig())
    assert joins == 0


def test_registered_as_transform() -> None:
    from semantic_kinematics.track import get_transform

    cls = get_transform("stitch")
    assert cls.space == "sensor"
