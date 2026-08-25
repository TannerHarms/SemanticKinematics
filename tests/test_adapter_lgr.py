"""Adapter tests: ragged tracks to lgr TrajectoryData, and window semantics.

The windowing cases pin the legacy ``while T <= Tmax + 0.001`` behavior:
an exactly reachable horizon overshoots by one step, a time landing inside
the 1e-3 epsilon does not end the window, and tail starts whose accumulation
runs off the record are excluded.
"""

from __future__ import annotations

import numpy as np
import pytest
from lgr.array_api import TrajectoryData

from semantic_kinematics.core.tracks import Track, TrackSet
from semantic_kinematics.kinematics import analysis_windows, to_trajectory_data

FRAME_RATE = 30.0


def make_track(track_id: int, frames, positions) -> Track:
    return Track(
        track_id=track_id,
        frames=np.asarray(frames, dtype=np.int64),
        positions=np.asarray(positions, dtype=np.float64),
    )


def make_set(*tracks: Track, frame_rate: float = FRAME_RATE) -> TrackSet:
    all_frames = np.concatenate([t.frames for t in tracks])
    return TrackSet(
        tracks=tuple(tracks),
        space="world",
        frame_rate=frame_rate,
        frame_range=(int(all_frames.min()), int(all_frames.max())),
    )


def linear_positions(frames) -> np.ndarray:
    frames = np.asarray(frames, dtype=np.float64)
    return np.column_stack([frames * 0.5, frames * -0.25 + 1.0])


@pytest.fixture
def gappy_tracks() -> TrackSet:
    track_a = make_track(0, range(6), linear_positions(range(6)))
    track_b = make_track(1, range(2, 8), linear_positions(range(2, 8)) + 10.0)
    track_c = make_track(2, [0, 3], linear_positions([0, 3]) - 5.0)  # gap inside
    track_d = make_track(3, [4], linear_positions([4]))  # single sample: dropped
    return make_set(track_a, track_b, track_c, track_d)


class TestToTrajectoryData:
    def test_shapes_times_and_observed_mask(self, gappy_tracks) -> None:
        traj = to_trajectory_data(gappy_tracks, t_range=None)

        assert isinstance(traj, TrajectoryData)
        # Union of observed frames 0..7; track_d dropped (1 sample).
        assert traj.positions.shape == (3, 8, 2)
        assert traj.positions.dtype == np.float64
        assert traj.observed_mask.shape == (3, 8)
        np.testing.assert_array_equal(
            traj.times, np.arange(8, dtype=np.float64) / FRAME_RATE
        )
        assert traj.metadata["track_ids"] == (0, 1, 2)

        expected_mask = np.array([
            [1, 1, 1, 1, 1, 1, 0, 0],   # track_a: frames 0..5
            [0, 0, 1, 1, 1, 1, 1, 1],   # track_b: frames 2..7
            [1, 0, 0, 1, 0, 0, 0, 0],   # track_c: frames 0 and 3 (gap kept)
        ], dtype=bool)
        np.testing.assert_array_equal(traj.observed_mask, expected_mask)

        # Observed samples carry the track positions; off-support is NaN.
        np.testing.assert_array_equal(
            traj.positions[0, :6], linear_positions(range(6))
        )
        np.testing.assert_array_equal(
            traj.positions[1, 2:], linear_positions(range(2, 8)) + 10.0
        )
        np.testing.assert_array_equal(
            traj.positions[2, [0, 3]], linear_positions([0, 3]) - 5.0
        )
        assert np.all(np.isnan(traj.positions[~traj.observed_mask]))

    def test_t_range_clips_inclusively_and_drops_thin_tracks(
        self, gappy_tracks
    ) -> None:
        # Frames 2..5 exactly: endpoints are inclusive, as in legacy
        # generateDF. track_c keeps only frame 3 -> one sample -> dropped.
        t_range = (2 / FRAME_RATE, 5 / FRAME_RATE)
        traj = to_trajectory_data(gappy_tracks, t_range=t_range)

        assert traj.positions.shape == (2, 4, 2)
        np.testing.assert_array_equal(
            traj.times, np.arange(2, 6, dtype=np.float64) / FRAME_RATE
        )
        assert traj.metadata["track_ids"] == (0, 1)
        assert np.all(traj.observed_mask)
        np.testing.assert_array_equal(
            traj.positions[0], linear_positions(range(2, 6))
        )

    def test_all_tracks_too_short_raises(self) -> None:
        tracks = make_set(
            make_track(0, range(6), linear_positions(range(6))),
            make_track(1, range(2, 8), linear_positions(range(2, 8))),
        )
        # A range containing a single frame time: no track keeps two
        # in-range samples. Since the phantom-column fix, per-track
        # filtering happens before the axis is built, so this surfaces as
        # the no-surviving-tracks error.
        with pytest.raises(ValueError, match="two or more samples"):
            to_trajectory_data(
                tracks, t_range=(3 / FRAME_RATE, 3 / FRAME_RATE + 1e-6)
            )

    def test_no_surviving_tracks_raises(self) -> None:
        # Two frames survive the clip but each track observes only one.
        tracks = make_set(
            make_track(0, [0, 2], linear_positions([0, 2])),
            make_track(1, [1, 3], linear_positions([1, 3])),
        )
        with pytest.raises(ValueError, match="two or more samples"):
            to_trajectory_data(
                tracks, t_range=(1 / FRAME_RATE, 2 / FRAME_RATE)
            )

    def test_inverted_t_range_raises(self, gappy_tracks) -> None:
        with pytest.raises(ValueError, match="lo < hi"):
            to_trajectory_data(gappy_tracks, t_range=(0.5, 0.1))

    def test_empty_trackset_raises(self) -> None:
        empty = TrackSet(
            tracks=(), space="world", frame_rate=FRAME_RATE, frame_range=(0, 0)
        )
        with pytest.raises(ValueError, match="empty"):
            to_trajectory_data(empty, t_range=None)


class TestAnalysisWindows:
    def test_uniform_times_exact_horizon_overshoots(self) -> None:
        # t[2]-t[0] = 1.0 == Tmax exactly: legacy keeps accumulating on
        # equality (T <= Tmax + 1e-3), so the window takes one more step.
        times = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
        assert analysis_windows(times, 1.0) == ((0, 3), (1, 4))

    def test_epsilon_boundary_inside_is_not_enough(self) -> None:
        # 1.0005 - 0.0 exceeds Tmax but sits inside the 1e-3 epsilon, so the
        # window must run to the next time.
        times = np.array([0.0, 1.0005, 2.0])
        assert analysis_windows(times, 1.0) == ((0, 2),)

    def test_epsilon_boundary_outside_ends_window(self) -> None:
        # 1.0020 - 0.0 clears Tmax + 1e-3, so it ends the window at once;
        # the second start needs a time beyond 1.0020 + 1.001.
        times = np.array([0.0, 1.0020, 2.5])
        assert analysis_windows(times, 1.0) == ((0, 1), (1, 2))

    def test_nonuniform_times_and_tail_exclusion(self) -> None:
        times = np.array([0.0, 0.1, 0.4, 1.0, 1.05, 2.0])
        # i=0: first time > 1.001 is t[4]=1.05; i=1: > 1.101 -> t[5];
        # i=2: > 1.401 -> t[5]; i=3..5: accumulation runs off the record.
        assert analysis_windows(times, 1.0) == ((0, 4), (1, 5), (2, 5))

    def test_no_window_fits(self) -> None:
        assert analysis_windows(np.array([0.0, 0.5]), 1.0) == ()

    def test_validation(self) -> None:
        with pytest.raises(ValueError, match="strictly increasing"):
            analysis_windows(np.array([0.0, 0.5, 0.5]), 1.0)
        with pytest.raises(ValueError, match="positive"):
            analysis_windows(np.array([0.0, 0.5, 1.0]), 0.0)
        with pytest.raises(ValueError, match="1-D"):
            analysis_windows(np.zeros((2, 2)), 1.0)
