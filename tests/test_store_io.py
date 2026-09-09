"""Artifact serialization round-trips."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from semantic_kinematics.core.detections import (
    DetectionSet,
    FrameDetections,
    InstanceMasks,
)
from semantic_kinematics.core.tracks import Track, TrackSet
from semantic_kinematics.pipeline.io import (
    load_detections,
    load_tracks,
    save_detections,
    save_tracks,
)


def _detections_with_masks() -> DetectionSet:
    mask_a = np.zeros((10, 12), dtype=bool)
    mask_a[2:5, 3:6] = True
    mask_b = np.zeros((10, 12), dtype=bool)
    mask_b[7:9, 0:2] = True
    frame0 = FrameDetections(
        frame_index=0,
        centroids_xy=np.array([[4.0, 3.0], [0.5, 7.5]]),
        bboxes_xyxy=np.array([[3, 2, 6, 5], [0, 7, 2, 9]], dtype=np.float32),
        scores=np.array([0.9, 0.8], dtype=np.float32),
        masks=InstanceMasks.from_masks([mask_a, mask_b]),
    )
    # Frame 1 has ZERO detections and must survive the long format.
    frame1 = FrameDetections(
        frame_index=1,
        centroids_xy=np.empty((0, 2)),
        bboxes_xyxy=np.empty((0, 4), dtype=np.float32),
        scores=np.empty(0, dtype=np.float32),
    )
    frame2 = FrameDetections(
        frame_index=2,
        centroids_xy=np.array([[6.0, 6.0]]),
        bboxes_xyxy=np.array([[5, 5, 7, 7]], dtype=np.float32),
        scores=np.array([0.7], dtype=np.float32),
        masks=InstanceMasks.from_masks([mask_b]),
    )
    return DetectionSet(frames=(frame0, frame1, frame2),
                        video_fingerprint="f00d", frame_shape=(10, 12),
                        frame_rate=30.0)


def test_detections_round_trip(tmp_path: Path) -> None:
    original = _detections_with_masks()
    path = tmp_path / "detections.parquet"
    save_detections(original, path)
    loaded = load_detections(path)
    assert loaded.video_fingerprint == "f00d"
    assert loaded.frame_shape == (10, 12)
    assert loaded.n_frames == 3
    assert len(loaded.frames[1]) == 0
    assert np.allclose(loaded.frames[0].centroids_xy,
                       original.frames[0].centroids_xy)
    assert np.allclose(loaded.frames[0].bboxes_xyxy,
                       original.frames[0].bboxes_xyxy)
    assert np.allclose(loaded.frames[0].scores, original.frames[0].scores)
    assert loaded.frames[0].masks is not None
    assert np.array_equal(
        loaded.frames[0].masks.instance_mask(0),
        original.frames[0].masks.instance_mask(0),
    )


def test_detections_round_trip_without_masks(tmp_path: Path) -> None:
    frame = FrameDetections(
        frame_index=0,
        centroids_xy=np.array([[1.0, 2.0]]),
        bboxes_xyxy=np.array([[0, 1, 2, 3]], dtype=np.float32),
        scores=np.array([1.0], dtype=np.float32),
    )
    original = DetectionSet(frames=(frame,), video_fingerprint="x",
                            frame_shape=(5, 5), frame_rate=10.0)
    path = tmp_path / "d.parquet"
    save_detections(original, path)
    loaded = load_detections(path)
    assert loaded.frames[0].masks is None


def _track_pair() -> tuple[TrackSet, TrackSet]:
    frames_a = np.array([0, 1, 2], dtype=np.int64)
    frames_b = np.array([1, 2], dtype=np.int64)
    sensor = TrackSet(
        tracks=(
            Track(track_id=0, frames=frames_a,
                  positions=np.array([[0.0, 0.0], [1.0, 0.5], [2.0, 1.0]])),
            Track(track_id=1, frames=frames_b,
                  positions=np.array([[5.0, 5.0], [6.0, 6.0]])),
        ),
        space="sensor", frame_rate=20.0, frame_range=(0, 2),
    )
    world = sensor.with_tracks(
        [Track(track_id=t.track_id, frames=t.frames,
               positions=t.positions * 0.1) for t in sensor],
        space="world",
    )
    return sensor, world


def test_tracks_round_trip(tmp_path: Path) -> None:
    sensor, world = _track_pair()
    path = tmp_path / "tracks.parquet"
    save_tracks(sensor, world, path)
    loaded_sensor, loaded_world = load_tracks(path)
    assert loaded_sensor.space == "sensor" and loaded_world.space == "world"
    assert loaded_sensor.frame_rate == 20.0
    assert loaded_sensor.frame_range == (0, 2)
    assert [t.track_id for t in loaded_sensor] == [0, 1]
    for orig, back in zip(sensor, loaded_sensor, strict=True):
        assert np.array_equal(orig.frames, back.frames)
        assert np.allclose(orig.positions, back.positions)
    assert np.allclose(loaded_world.tracks[0].positions,
                       world.tracks[0].positions)


def test_tracks_round_trip_carries_per_sample_provenance(tmp_path: Path) -> None:
    frames = np.arange(6, dtype=np.int64)
    observed = np.array([True, True, False, False, True, True])
    sensor = TrackSet(
        tracks=(Track(track_id=3, frames=frames,
                      positions=np.column_stack([frames * 1.0, frames * 2.0]),
                      observed=observed),
                Track(track_id=4, frames=frames,
                      positions=np.column_stack([frames * 3.0, frames * 4.0]))),
        space="sensor", frame_rate=30.0, frame_range=(0, 5))
    world = sensor.with_tracks(
        [Track(track_id=t.track_id, frames=t.frames,
               positions=t.positions * 0.01, observed=t.observed)
         for t in sensor], space="world")
    path = tmp_path / "tracks.parquet"
    save_tracks(sensor, world, path)
    loaded_sensor, loaded_world = load_tracks(path)
    assert np.array_equal(loaded_sensor.tracks[0].observed_mask, observed)
    assert np.array_equal(loaded_world.tracks[0].observed_mask, observed)
    # A wholly observed track round-trips back to the None sentinel.
    assert loaded_sensor.tracks[1].observed is None
    assert loaded_sensor.tracks[0].n_interpolated == 2


def test_tracks_load_without_the_observed_column(tmp_path: Path) -> None:
    """Artifacts written before per-sample provenance still load."""
    import pyarrow.parquet as pq

    frames = np.arange(4, dtype=np.int64)
    sensor = TrackSet(
        tracks=(Track(track_id=1, frames=frames,
                      positions=np.column_stack([frames * 1.0, frames * 2.0])),),
        space="sensor", frame_rate=30.0, frame_range=(0, 3))
    path = tmp_path / "tracks.parquet"
    save_tracks(sensor, sensor.with_tracks(sensor.tracks, space="world"), path)
    table = pq.read_table(path)
    legacy = table.drop_columns(["observed"]).replace_schema_metadata(
        table.schema.metadata)
    pq.write_table(legacy, path)
    loaded, _ = load_tracks(path)
    assert loaded.tracks[0].observed is None
    assert loaded.tracks[0].observed_mask.all()
