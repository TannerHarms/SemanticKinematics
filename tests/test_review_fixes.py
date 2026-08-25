"""Regression tests for the adversarial-review findings (2026-08-24 pass).

Each test pins a confirmed finding's failure scenario after the fix.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from semantic_kinematics.config.models import KinematicsConfig, RegressionConfig
from semantic_kinematics.core.detections import (
    DetectionSet,
    FrameDetections,
    InstanceMasks,
)
from semantic_kinematics.core.tracks import Track, TrackSet
from semantic_kinematics.kinematics import run_kinematics, to_trajectory_data
from semantic_kinematics.pipeline.io import load_detections, save_detections


def _grid_tracks(frames: list[int], *, n: int = 25, extra: list[Track] = ()
                 ) -> TrackSet:
    rng = np.random.default_rng(7)
    side = int(np.sqrt(n))
    xs, ys = np.meshgrid(np.arange(side) * 2.0, np.arange(side) * 2.0)
    base = np.column_stack([xs.ravel(), ys.ravel()])[:n]
    f = np.array(frames, dtype=np.int64)
    tracks = [
        Track(track_id=i, frames=f,
              positions=base[i] + 0.05 * np.arange(f.size)[:, None]
              + rng.normal(0, 0.01, (f.size, 2)))
        for i in range(n)
    ]
    tracks.extend(extra)
    all_frames = np.concatenate([t.frames for t in tracks])
    return TrackSet(tracks=tuple(tracks), space="world", frame_rate=10.0,
                    frame_range=(int(all_frames.min()), int(all_frames.max())))


def test_dropped_track_leaves_no_phantom_time_column() -> None:
    """A spurious single-detection track must not reshape the time axis.

    Before the fix, its lone frame inserted a column no kept track observes,
    invalidating both adjacent deformation pairs for every particle.
    """
    observed_frames = [0, 1, 2, 3, 4, 6, 7, 8, 9]  # frame 5 lost
    spurious = Track(track_id=99, frames=np.array([5], dtype=np.int64),
                     positions=np.array([[1.0, 1.0]]))
    with_spurious = _grid_tracks(observed_frames, extra=[spurious])
    trajectory = to_trajectory_data(with_spurious, t_range=None)
    assert 0.5 not in trajectory.times.tolist()
    assert trajectory.times.size == len(observed_frames)

    result = run_kinematics(with_spurious, KinematicsConfig(
        window_time=0.3, k_neighbors=6,
        regression=RegressionConfig(kind="pseudoinverse"),
        metrics=["vort", "ftle"],
    ))
    for name, values in result.metrics.items():
        assert np.isfinite(values).mean() > 0.9, (
            f"{name}: phantom column NaN-ed the windows"
        )


def test_isolated_particle_degrades_instead_of_crashing() -> None:
    """Gaussian-kernel weight underflow yields an invalid fit, not LinAlgError."""
    companion = Track(
        track_id=98, frames=np.array([0, 1, 2, 3, 4], dtype=np.int64),
        positions=np.tile([0.011, 0.011], (5, 1))
        + 0.05 * np.arange(5)[:, None],
    )
    tracks = _grid_tracks([0, 1, 2, 3, 4], extra=[companion])
    result = run_kinematics(tracks, KinematicsConfig(
        window_time=0.2, k_neighbors=6,
        regression=RegressionConfig(kind="gaussian", sigma=0.03,
                                    regularization=0.0),
        metrics=["vort"],
    ))
    # The run completes; isolated-neighborhood fits are simply NaN.
    assert result.metrics["vort"].shape[0] == 26


def test_mixed_mask_frames_round_trip(tmp_path: Path) -> None:
    """Masks on some frames only: NULL rows load as mask-less frames."""
    mask = np.zeros((8, 8), dtype=bool)
    mask[2:4, 2:4] = True
    with_mask = FrameDetections(
        frame_index=0,
        centroids_xy=np.array([[2.5, 2.5]]),
        bboxes_xyxy=np.array([[2, 2, 4, 4]], dtype=np.float32),
        scores=np.array([0.9], dtype=np.float32),
        masks=InstanceMasks.from_masks([mask]),
    )
    without_mask = FrameDetections(
        frame_index=1,
        centroids_xy=np.array([[5.0, 5.0]]),
        bboxes_xyxy=np.array([[4, 4, 6, 6]], dtype=np.float32),
        scores=np.array([0.8], dtype=np.float32),
        masks=None,
    )
    original = DetectionSet(frames=(with_mask, without_mask),
                            video_fingerprint="x", frame_shape=(8, 8),
                            frame_rate=10.0)
    path = tmp_path / "mixed.parquet"
    save_detections(original, path)
    loaded = load_detections(path)
    assert loaded.frames[0].masks is not None
    assert np.array_equal(loaded.frames[0].masks.instance_mask(0), mask)
    assert loaded.frames[1].masks is None
    assert len(loaded.frames[1]) == 1


def test_gaussian_kernel_still_correct_when_healthy() -> None:
    """The safe wrapper must not change well-posed gaussian fits."""
    tracks = _grid_tracks([0, 1, 2, 3, 4])
    safe = run_kinematics(tracks, KinematicsConfig(
        window_time=0.2, k_neighbors=8,
        regression=RegressionConfig(kind="gaussian", sigma=5.0,
                                    regularization=1e-9),
        metrics=["vort"],
    ))
    assert np.isfinite(safe.metrics["vort"]).mean() == pytest.approx(1.0)
