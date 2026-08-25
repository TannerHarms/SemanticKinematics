"""The single sensor-to-world implementation."""

from __future__ import annotations

import numpy as np
import pytest

from semantic_kinematics.core.calibration import CalibrationModel
from semantic_kinematics.core.tracks import Track, TrackSet


def test_identity_is_passthrough() -> None:
    cal = CalibrationModel(frame_rate=10.0, world_y_up=False)
    points = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert np.allclose(cal.sensor_to_world(points), points)
    assert cal.is_identity


def test_world_y_up_flips_y_only() -> None:
    cal = CalibrationModel(frame_rate=10.0, world_y_up=True)
    out = cal.sensor_to_world(np.array([[1.0, 2.0]]))
    assert np.allclose(out, [[1.0, -2.0]])


def test_single_point_keeps_shape() -> None:
    cal = CalibrationModel(frame_rate=1.0, world_y_up=False)
    out = cal.sensor_to_world(np.array([[5.0, 6.0]]))
    assert out.shape == (1, 2)


def test_homography_known_mapping() -> None:
    # Pure scaling homography: world = 0.1 * sensor.
    h = np.diag([0.1, 0.1, 1.0])
    cal = CalibrationModel(homography=h, frame_rate=1.0, world_y_up=False)
    out = cal.sensor_to_world(np.array([[10.0, 20.0]]))
    assert np.allclose(out, [[1.0, 2.0]])


def test_rotation_2x2_after_homography() -> None:
    # Legacy branch: (p - c) @ R with a 90-degree rotation.
    r = np.array([[0.0, -1.0], [1.0, 0.0]])
    cal = CalibrationModel(
        homography=np.eye(3), rotation=r,
        translation=np.array([1.0, 1.0]), frame_rate=1.0, world_y_up=False,
    )
    out = cal.sensor_to_world(np.array([[2.0, 1.0]]))
    # (2,1) - (1,1) = (1,0); (1,0) @ R = (0,-1)
    assert np.allclose(out, [[0.0, -1.0]])


def test_rotation_3x3_premultiplies_and_translates() -> None:
    # Legacy branch: H' = R @ H, then + translation.
    r = np.eye(3)
    cal = CalibrationModel(
        homography=np.diag([2.0, 2.0, 1.0]), rotation=r,
        translation=np.array([0.5, -0.5]), frame_rate=1.0, world_y_up=False,
    )
    out = cal.sensor_to_world(np.array([[1.0, 1.0]]))
    assert np.allclose(out, [[2.5, 1.5]])


def test_no_homography_skips_rotation_translation() -> None:
    # Legacy branch structure: without a homography, rotation/translation
    # are not applied.
    r = np.array([[0.0, -1.0], [1.0, 0.0]])
    cal = CalibrationModel(rotation=r, translation=np.array([9.0, 9.0]),
                           frame_rate=1.0, world_y_up=False)
    points = np.array([[1.0, 2.0]])
    assert np.allclose(cal.sensor_to_world(points), points)


def test_undistort_identity_camera() -> None:
    # With no distortion, undistortPoints(P=K) is the identity map.
    k = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]])
    cal = CalibrationModel(camera_matrix=k, distortion=np.zeros(4),
                           frame_rate=1.0, world_y_up=False)
    points = np.array([[10.0, 20.0], [60.0, 70.0]])
    assert np.allclose(cal.sensor_to_world(points), points, atol=1e-9)


def test_calibrate_trackset() -> None:
    cal = CalibrationModel(homography=np.diag([0.5, 0.5, 1.0]),
                           frame_rate=10.0, world_y_up=False)
    frames = np.array([0, 1], dtype=np.int64)
    ts = TrackSet(
        tracks=(Track(track_id=7, frames=frames,
                      positions=np.array([[2.0, 4.0], [6.0, 8.0]])),),
        space="sensor", frame_rate=10.0, frame_range=(0, 1),
    )
    world = cal.calibrate(ts)
    assert world.space == "world"
    assert world.tracks[0].track_id == 7
    assert np.allclose(world.tracks[0].positions, [[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValueError, match="sensor"):
        cal.calibrate(world)


def test_frames_to_seconds() -> None:
    cal = CalibrationModel(frame_rate=20.0)
    assert np.allclose(cal.frames_to_seconds(np.array([0, 10])), [0.0, 0.5])
