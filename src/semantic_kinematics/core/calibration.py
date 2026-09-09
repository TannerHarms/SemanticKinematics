"""Sensor-to-world calibration — the single implementation.

The legacy code carried four copies of this transform (track.py,
simple_correlation.py, viz.py, testResults.py). This module is the only one.

The operation order is preserved exactly from the original
``Calibrate/calibrate.py``:

1. ``cv2.undistortPoints(..., P=camera_matrix)`` when a camera matrix is
   given (``P=K`` prevents normalization), else pass-through.
2. ``cv2.perspectiveTransform`` with the homography when given, else
   pass-through — in which case rotation/translation are *not* applied,
   matching the original branch structure.
3. With a 2x2 rotation: ``(p - center_translation) @ R``.
   With a 3x3 rotation: the homography is pre-multiplied (``R @ H``) before
   the transform and ``center_translation`` is *added* afterwards.

One deliberate change from the legacy code: outputs keep the ``(N, 2)``
shape for any N (the old ``.squeeze()`` collapsed single points to 1-D).
``world_y_up`` (new, default true) flips the world y-axis once so the
standard vorticity sign convention agrees with physical rotation; set it
false to reproduce legacy world coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from semantic_kinematics.core.tracks import Track, TrackSet

__all__ = ["CalibrationModel"]


def _eye2() -> np.ndarray:
    return np.eye(2)


def _zeros2() -> np.ndarray:
    return np.zeros(2)


@dataclass(frozen=True, eq=False)
class CalibrationModel:
    """Frozen camera model mapping sensor pixels to world coordinates."""

    camera_matrix: np.ndarray | None = None
    distortion: np.ndarray | None = None
    homography: np.ndarray | None = None
    rotation: np.ndarray = field(default_factory=_eye2)
    translation: np.ndarray = field(default_factory=_zeros2)
    frame_rate: float = 1.0
    world_y_up: bool = True

    def __post_init__(self) -> None:
        if self.camera_matrix is not None and self.camera_matrix.shape != (3, 3):
            raise ValueError(
                f"camera_matrix must be (3, 3), got {self.camera_matrix.shape}"
            )
        if self.homography is not None and self.homography.shape != (3, 3):
            raise ValueError(
                f"homography must be (3, 3), got {self.homography.shape}"
            )
        if self.rotation.shape not in ((2, 2), (3, 3)):
            raise ValueError(
                f"rotation must be (2, 2) or (3, 3), got {self.rotation.shape}"
            )
        if self.frame_rate <= 0:
            raise ValueError(f"frame_rate must be positive, got {self.frame_rate}")

    @property
    def is_identity(self) -> bool:
        """True when sensor and world coordinates differ at most by the y flip."""
        return (
            self.camera_matrix is None
            and self.homography is None
        )

    def undistort(self, points_xy: np.ndarray) -> np.ndarray:
        """Step 1: lens undistortion in sensor pixels. ``(N, 2) -> (N, 2)``."""
        points_xy = np.asarray(points_xy, dtype=np.float64)
        if self.camera_matrix is None or len(points_xy) == 0:
            return points_xy.copy()
        undistorted = cv2.undistortPoints(
            points_xy.reshape(-1, 1, 2),
            self.camera_matrix,
            self.distortion,
            P=self.camera_matrix,  # prevent normalization
        )
        return undistorted.reshape(-1, 2)

    def sensor_to_world(self, points_xy: np.ndarray) -> np.ndarray:
        """Full transform. ``(N, 2)`` sensor pixels -> ``(N, 2)`` world."""
        points_xy = np.asarray(points_xy, dtype=np.float64)
        if points_xy.ndim != 2 or points_xy.shape[1] != 2:
            raise ValueError(f"expected (N, 2) points, got {points_xy.shape}")
        out = self.undistort(points_xy)
        if self.homography is not None and len(out):
            if self.rotation.shape[0] == 3:
                homography = self.rotation @ self.homography
                out = cv2.perspectiveTransform(
                    out.reshape(-1, 1, 2), homography
                ).reshape(-1, 2)
                out = out + self.translation
            else:
                out = cv2.perspectiveTransform(
                    out.reshape(-1, 1, 2), self.homography
                ).reshape(-1, 2)
                out = (out - self.translation) @ self.rotation
        if self.world_y_up:
            out = out * np.array([1.0, -1.0])
        return out

    def frames_to_seconds(self, frames: np.ndarray) -> np.ndarray:
        return np.asarray(frames, dtype=np.float64) / self.frame_rate

    def calibrate(self, tracks: TrackSet) -> TrackSet:
        """Map a sensor-space :class:`TrackSet` to world space."""
        if tracks.space != "sensor":
            raise ValueError(f"expected sensor-space tracks, got {tracks.space!r}")
        world = [
            Track(
                track_id=t.track_id,
                frames=t.frames,
                positions=self.sensor_to_world(t.positions),
                observed=t.observed,
            )
            for t in tracks
        ]
        return tracks.with_tracks(world, space="world")
