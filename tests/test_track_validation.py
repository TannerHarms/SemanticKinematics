"""End-to-end scenarios for the correlation tracker's validation rules.

Synthetic frames carry high-contrast 20x20 textures on a flat background so
correlation peaks are exact (score 1.0 at the true integer shift); particles
stay >95 px from every edge so search windows are unclipped. Detections are
scripted per frame, which lets each test steer one rule: snap-to-detection,
correlation-accept, the velocity and acceleration gates, the per-step cull's
keep-if-active clause, and first-frame seeding versus ``legacy_no_seed``.
"""

from __future__ import annotations

import numpy as np

from semantic_kinematics.core.detections import DetectionSet, FrameDetections
from semantic_kinematics.track.correlation import (
    CorrelationConfig,
    SimpleCorrelationTracker,
)

SHAPE_HW = (320, 420)
BACKGROUND = 20
PARTICLE = 20  # texture side length; even, so bboxes center exactly


class FakeVideo:
    """Just enough of VideoSource for the tracker: pairs() and frame_range."""

    def __init__(self, frames: list[np.ndarray], start: int = 0) -> None:
        self._frames = list(frames)
        self.frame_range = (start, start + len(self._frames))

    def pairs(self):
        for i in range(len(self._frames) - 1):
            yield (self.frame_range[0] + i, self._frames[i],
                   self._frames[i + 1])


def make_texture(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.integers(0, 2, size=(PARTICLE, PARTICLE)).astype(np.uint8)
            * 200 + np.uint8(30))


def make_frame(particles: list[tuple[np.ndarray, tuple[int, int]]]
               ) -> np.ndarray:
    """RGB frame with each texture centered at its integer (cx, cy)."""
    frame = np.full((*SHAPE_HW, 3), BACKGROUND, dtype=np.uint8)
    for texture, (cx, cy) in particles:
        h, w = texture.shape
        y0 = int(cy) - h // 2
        x0 = int(cx) - w // 2
        frame[y0:y0 + h, x0:x0 + w] = texture[..., None]
    return frame


def frame_dets(frame_index: int, centers: list[tuple[float, float]]
               ) -> FrameDetections:
    centers_xy = np.array(centers, dtype=np.float64).reshape(-1, 2)
    half = PARTICLE / 2.0
    bboxes = np.column_stack([
        centers_xy[:, 0] - half, centers_xy[:, 1] - half,
        centers_xy[:, 0] + half, centers_xy[:, 1] + half,
    ]).reshape(-1, 4)
    return FrameDetections(
        frame_index=frame_index,
        centroids_xy=centers_xy,
        bboxes_xyxy=bboxes,
        scores=np.ones(len(centers_xy)),
    )


def detection_set(frames: list[FrameDetections],
                  frame_rate: float = 1.0) -> DetectionSet:
    return DetectionSet(
        frames=tuple(frames),
        video_fingerprint="synthetic",
        frame_shape=SHAPE_HW,
        frame_rate=frame_rate,
    )


def make_tracker(min_track_length: int = 2,
                 **overrides) -> SimpleCorrelationTracker:
    return SimpleCorrelationTracker(
        CorrelationConfig(**overrides), min_track_length=min_track_length
    )


def test_snap_to_detection_within_nearness() -> None:
    # The particle truly moves (+7, +3); the frame-1 detection sits 2 px off
    # the correlation peak, inside nearness_threshold, so the track snaps to
    # the detection rather than keeping the peak.
    texture = make_texture(1)
    video = FakeVideo([
        make_frame([(texture, (150, 120))]),
        make_frame([(texture, (157, 123))]),
    ])
    dets = detection_set([
        frame_dets(0, [(150.0, 120.0)]),
        frame_dets(1, [(159.0, 123.0)]),
    ])
    tracks = make_tracker().track(video, dets)
    assert tracks.space == "sensor"
    assert tracks.frame_range == (0, 1)
    assert tracks.n_tracks == 1
    track = tracks.tracks[0]
    assert np.array_equal(track.frames, [0, 1])
    assert np.allclose(track.positions[0], (150.0, 120.0))
    assert np.allclose(track.positions[1], (159.0, 123.0))  # snapped
    assert not np.allclose(track.positions[1], (157.0, 123.0))


def test_correlation_accept_beyond_nearness() -> None:
    # The only frame-1 detection is far away, so no snap is possible; the
    # exact-match peak (score 1.0 > 0.95) is accepted at the true location.
    texture = make_texture(2)
    video = FakeVideo([
        make_frame([(texture, (150, 120))]),
        make_frame([(texture, (157, 123))]),
    ])
    dets = detection_set([
        frame_dets(0, [(150.0, 120.0)]),
        frame_dets(1, [(280.0, 260.0)]),
    ])
    tracks = make_tracker().track(video, dets)
    assert tracks.n_tracks == 1
    track = tracks.tracks[0]
    assert np.allclose(track.positions[1], (157.0, 123.0), atol=1e-6)
    assert not np.allclose(track.positions[1], (280.0, 260.0))


def test_velocity_gate_rejects() -> None:
    # Same true motion (speed ~7.6 px/frame at 1 fps) but a 5 px/s velocity
    # threshold: the association is rejected outright and nothing survives.
    texture = make_texture(3)
    video = FakeVideo([
        make_frame([(texture, (150, 120))]),
        make_frame([(texture, (157, 123))]),
    ])
    dets = detection_set([
        frame_dets(0, [(150.0, 120.0)]),
        frame_dets(1, [(157.0, 123.0)]),
    ])
    tracks = make_tracker(velocity_threshold=5.0).track(video, dets)
    assert tracks.n_tracks == 0


def test_acceleration_gate_rejects_and_splits() -> None:
    # Steps of +5 then +15 px give |a| = 10 px/s^2. Below the gate the track
    # runs 0..2; above it, the legacy rule kicks in: the extension is
    # refused AND the rejected association seeds a new two-point track.
    texture = make_texture(4)
    centers = [(150, 120), (155, 120), (170, 120)]
    video = FakeVideo([make_frame([(texture, c)]) for c in centers])
    dets = detection_set(
        [frame_dets(i, [c]) for i, c in enumerate(centers)]
    )

    smooth = make_tracker().track(video, dets)
    assert smooth.n_tracks == 1
    assert np.array_equal(smooth.tracks[0].frames, [0, 1, 2])

    split = make_tracker(acceleration_threshold=5.0).track(video, dets)
    assert split.n_tracks == 2
    spans = {(t.start_frame, t.end_frame) for t in split}
    assert spans == {(0, 1), (1, 2)}
    tail = next(t for t in split if t.start_frame == 1)
    assert np.allclose(tail.positions, [(155.0, 120.0), (170.0, 120.0)])


def test_per_step_cull_keeps_active_tracks() -> None:
    # Q exists on all four frames; P appears only from frame 1. When P's
    # track is two frames long it is below min_track_length=3, but it is
    # active in the current frame, so the per-step cull must keep it — the
    # only way it can reach length 3 and survive the final cull.
    tex_q, tex_p = make_texture(5), make_texture(6)
    q = [(120, 120), (123, 120), (126, 120), (129, 120)]
    p = [None, (300, 200), (303, 200), (306, 200)]
    video = FakeVideo([
        make_frame([(tex_q, q[0])]),
        make_frame([(tex_q, q[1]), (tex_p, p[1])]),
        make_frame([(tex_q, q[2]), (tex_p, p[2])]),
        make_frame([(tex_q, q[3]), (tex_p, p[3])]),
    ])
    dets = detection_set([
        frame_dets(0, [q[0]]),
        frame_dets(1, [q[1], p[1]]),
        frame_dets(2, [q[2], p[2]]),
        frame_dets(3, [q[3], p[3]]),
    ])
    tracks = make_tracker(min_track_length=3).track(video, dets)
    assert tracks.n_tracks == 2
    by_start = {t.start_frame: t for t in tracks}
    assert np.array_equal(by_start[0].frames, [0, 1, 2, 3])
    assert np.allclose(by_start[0].positions, np.array(q, dtype=np.float64))
    assert np.array_equal(by_start[1].frames, [1, 2, 3])
    assert np.allclose(by_start[1].positions,
                       np.array(p[1:], dtype=np.float64))


def test_first_frame_seeding_vs_legacy_no_seed() -> None:
    # A frame-0 detection with no continuation (frame 1 is empty) survives
    # only through seeding. Legacy discarded the seeding result, so with
    # legacy_no_seed the detection leaves no track at all.
    texture = make_texture(8)
    video = FakeVideo([
        make_frame([(texture, (150, 120))]),
        make_frame([]),
    ])
    dets = detection_set([
        frame_dets(0, [(150.0, 120.0)]),
        frame_dets(1, []),
    ])

    seeded = make_tracker(min_track_length=1).track(video, dets)
    assert seeded.n_tracks == 1
    assert np.array_equal(seeded.tracks[0].frames, [0])
    assert np.allclose(seeded.tracks[0].positions[0], (150.0, 120.0))

    legacy = make_tracker(min_track_length=1,
                          legacy_no_seed=True).track(video, dets)
    assert legacy.n_tracks == 0
