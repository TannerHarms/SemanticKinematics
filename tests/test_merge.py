"""MergeTransform: rejoining, gap interpolation, rejection, and the y-fit flag.

The expected numbers below were derived from the ported legacy arithmetic:
the gap ramp spans ``gap + 1`` local steps (the preserved legacy stretch, so
interior points sit at fractions j/(gap+1) of the jump), junction
accelerations come from ``np.gradient`` over the interpolated window, and the
``legacy_fit_window`` scenario's extrapolation targets are y=112.7 (fixed,
15-sample fit) versus y=156.0 (legacy, 4-sample exact cubic) — putting the
true continuation inside or outside the k=4 KD-tree shortlist respectively.
"""

from __future__ import annotations

import numpy as np

from semantic_kinematics.core.tracks import Track, TrackSet
from semantic_kinematics.track.merging import MergeConfig, MergeTransform

FRAME_RATE = 10.0  # dt = 0.1 s


def make_track(track_id: int, frames, positions) -> Track:
    return Track(
        track_id=track_id,
        frames=np.asarray(frames, dtype=np.int64),
        positions=np.asarray(positions, dtype=np.float64).reshape(-1, 2),
    )


def make_set(tracks: list[Track]) -> TrackSet:
    return TrackSet(
        tracks=tuple(tracks),
        space="sensor",
        frame_rate=FRAME_RATE,
        frame_range=(min(t.start_frame for t in tracks),
                     max(t.end_frame for t in tracks)),
    )


def quadratic_path(t: np.ndarray) -> np.ndarray:
    x = 2.0 * t + 0.05 * t**2
    y = 100.0 + 1.5 * t - 0.03 * t**2
    return np.column_stack((x, y))


def test_merge_rejoins_split_quadratic_and_rejects_infeasible_decoy() -> None:
    path = quadratic_path(np.arange(30, dtype=np.float64))
    part_a = make_track(0, np.arange(15), path[:15])
    part_b = make_track(1, np.arange(18, 30), path[18:])
    # Decoy starting at the same frame, offset (+30, -25): its implied jump
    # velocity differs from the track's recent velocity by far more than
    # that velocity's magnitude, so the feasibility test rejects it.
    decoy = make_track(2, np.arange(18, 24),
                       path[18] + np.array([30.0, -25.0])
                       + np.outer(np.arange(6), [3.0, 0.0]))

    out = MergeTransform(MergeConfig())(make_set([part_a, part_b, decoy]))

    assert out.n_tracks == 2
    merged = next(t for t in out if len(t) == 30)
    assert np.array_equal(merged.frames, np.arange(30))

    # Head and tail are carried over verbatim.
    assert np.allclose(merged.positions[:15], path[:15])
    assert np.allclose(merged.positions[19:], path[19:])

    # The gap frames 15..17 exist and — with frame 18 — lie on the legacy
    # stretched ramp: fraction j/5 of the jump p(14) -> p(18), not j/4.
    jump = path[18] - path[14]
    for j in range(1, 5):
        assert np.allclose(merged.positions[14 + j],
                           path[14] + (j / 5.0) * jump)

    # The decoy survives untouched as its own track.
    survivor = next(t for t in out if len(t) == 6)
    assert survivor.start_frame == 18
    assert np.allclose(survivor.positions[0],
                       path[18] + np.array([30.0, -25.0]))


def test_wild_acceleration_candidate_rejected_by_threshold() -> None:
    # Linear motion at +3 px/frame; the candidate starts 23 px ahead after a
    # 4-frame gap. Its jump velocity passes feasibility (27.5 < 30), and the
    # junction acceleration is 80 px/s^2: merged under the default
    # threshold, rejected when the threshold is tightened below 80.
    t = np.arange(15, dtype=np.float64)
    part_a = make_track(0, np.arange(15),
                        np.column_stack((10.0 + 3.0 * t, np.full(15, 50.0))))
    decoy = make_track(1, np.arange(18, 23),
                       np.column_stack((75.0 + 3.0 * np.arange(5),
                                        np.full(5, 50.0))))

    accepted = MergeTransform(MergeConfig())(make_set([part_a, decoy]))
    assert accepted.n_tracks == 1
    assert np.array_equal(accepted.tracks[0].frames, np.arange(23))

    rejected = MergeTransform(MergeConfig(acc_threshold=50.0))(
        make_set([part_a, decoy])
    )
    assert rejected.n_tracks == 2
    assert sorted(len(t) for t in rejected) == [5, 15]
    intact = next(t for t in rejected if len(t) == 15)
    assert intact.end_frame == 14


def test_legacy_fit_window_changes_candidate_shortlist() -> None:
    # x is linear; y is flat except for a kink in the last two samples
    # (…100, 101, 104). The fixed 15-sample cubic extrapolates y to ~112.7,
    # shortlisting the true continuation at y=105; the legacy 4-sample exact
    # cubic extrapolates to 156.0, so the k=4 shortlist holds only decoys —
    # all velocity-infeasible — and no merge happens.
    t = np.arange(15, dtype=np.float64)
    y = np.full(15, 100.0)
    y[13], y[14] = 101.0, 104.0
    part_a = make_track(0, np.arange(15),
                        np.column_stack((10.0 + 3.0 * t, y)))
    continuation = make_track(1, np.arange(18, 26),
                              np.column_stack((64.0 + 3.0 * np.arange(8),
                                               105.0 + 1.0 * np.arange(8))))
    decoys = [
        make_track(2 + i, np.arange(18, 21),
                   np.column_stack((64.0 + 3.0 * np.arange(3),
                                    np.full(3, y0))))
        for i, y0 in enumerate([140.0, 145.0, 150.0, 155.0, 160.0])
    ]
    tracks = [part_a, continuation, *decoys]

    fixed = MergeTransform(MergeConfig())(make_set(tracks))
    assert fixed.n_tracks == 6
    merged = next(t for t in fixed if len(t) == 26)
    assert np.array_equal(merged.frames, np.arange(26))
    assert np.allclose(merged.positions[19:], continuation.positions[1:])

    legacy = MergeTransform(MergeConfig(legacy_fit_window=True))(
        make_set(tracks)
    )
    assert legacy.n_tracks == 7
    assert not any(len(t) == 26 for t in legacy)
    intact = next(t for t in legacy if len(t) == 15)
    assert intact.end_frame == 14
    assert np.allclose(intact.positions, part_a.positions)
