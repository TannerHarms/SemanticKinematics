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


def test_gap_fill_is_flagged_not_observed() -> None:
    frames = np.arange(40)
    path = np.column_stack([2.0 * frames, 100.0 + 0.5 * frames])
    a = _track(0, frames[:18], path[:18])
    b = _track(1, frames[24:], path[24:])          # frames 18..23 invented
    stitched, _ = stitch_tracks(_set(a, b), StitchConfig())
    track = stitched.tracks[0]
    assert track.n_interpolated == 6
    expected = np.ones(40, dtype=bool)
    expected[18:24] = False
    assert np.array_equal(track.observed_mask, expected)


def test_untouched_tracks_keep_a_null_observed_mask() -> None:
    frames = np.arange(20)
    a = _track(0, frames, np.column_stack([frames * 1.0, np.full(20, 5.0)]))
    stitched, joins = stitch_tracks(_set(a), StitchConfig())
    assert joins == 0
    assert stitched.tracks[0].observed is None
    assert stitched.tracks[0].n_interpolated == 0


def test_finds_a_fast_continuation_beyond_the_tolerance_ball() -> None:
    """The search ball must reach the forward extrapolation, not the tail.

    At 3 px/frame across a 20-frame gap the continuation starts 60 px from
    the tail — well outside tol0 + tol_per_frame * gap_max = 34 px — yet it
    is the same object on the same straight line.
    """
    frames = np.arange(60)
    path = np.column_stack([3.0 * frames, 200.0 - 1.0 * frames])
    a = _track(0, frames[:20], path[:20])
    b = _track(1, frames[40:], path[40:])          # 20-frame gap, 60 px away
    stitched, joins = stitch_tracks(_set(a, b), StitchConfig(dv_max=1.0))
    assert joins == 1 and len(stitched) == 1
    np.testing.assert_allclose(stitched.tracks[0].positions, path, atol=1e-9)


def test_endpoint_velocity_ignores_a_previous_pass_gap_fill() -> None:
    """A chain must not let invented samples set the next pass's velocity.

    The first fragment is joined to the second on pass 1; the fill between
    them is a straight line. On pass 2 the tail velocity is fitted from the
    tail's own measured samples, which curve, so the extrapolation follows
    the data rather than the fill.
    """
    frames = np.arange(90)
    path = np.column_stack([2.0 * frames, 100.0 + 0.01 * frames ** 2])
    parts = [_track(i, frames[s], path[s]) for i, s in enumerate(
        [slice(0, 20), slice(28, 50), slice(58, 90)])]
    stitched, joins = stitch_tracks(_set(*parts), StitchConfig(dv_max=1.5))
    assert joins == 2 and len(stitched) == 1
    track = stitched.tracks[0]
    assert np.array_equal(track.frames, frames)
    # Only the two bridged gaps are invented.
    assert track.n_interpolated == 8 + 8
