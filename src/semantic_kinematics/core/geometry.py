"""The coordinate contract.

All public positions in this package are ``(x, y)`` float64:

- **Sensor space**: ``x = column``, ``y = row``, origin at the top-left of the
  frame, +y pointing *down*, units of pixels.
- **World space**: whatever units the calibration homography produces
  (typically meters). If ``CalibrationModel.world_y_up`` is true (the
  default), the calibrated y-axis is flipped once so +y points up and the
  standard vorticity sign convention agrees with physical rotation.

Array indexing is ``(row, col)`` and appears only inside detection and
rendering internals (mask pixels, label images). The single flip between the
two conventions happens through the helpers here — never ad hoc downstream.

Bounding boxes are always ``xyxy = (x0, y0, x1, y1)`` in sensor pixels.
"""

from __future__ import annotations

import numpy as np

__all__ = ["expand_bbox_xyxy", "rc_to_xy", "xy_to_rc"]


def rc_to_xy(points_rc: np.ndarray) -> np.ndarray:
    """Convert ``(N, 2)`` array-index points ``(row, col)`` to ``(x, y)``."""
    points_rc = np.asarray(points_rc, dtype=np.float64)
    if points_rc.ndim != 2 or points_rc.shape[1] != 2:
        raise ValueError(f"expected (N, 2) points, got shape {points_rc.shape}")
    return points_rc[:, ::-1].copy()


def xy_to_rc(points_xy: np.ndarray) -> np.ndarray:
    """Convert ``(N, 2)`` sensor points ``(x, y)`` to array indices ``(row, col)``."""
    points_xy = np.asarray(points_xy, dtype=np.float64)
    if points_xy.ndim != 2 or points_xy.shape[1] != 2:
        raise ValueError(f"expected (N, 2) points, got shape {points_xy.shape}")
    return points_xy[:, ::-1].copy()


def expand_bbox_xyxy(
    bbox: np.ndarray,
    factor: float,
    image_shape: tuple[int, int],
) -> np.ndarray:
    """Expand an ``xyxy`` box about its center and clip to the image.

    ``image_shape`` is ``(height, width)`` — the array shape of the frame.
    Returns integer pixel bounds suitable for slicing:
    ``frame[y0:y1, x0:x1]``.

    Both edges truncate toward zero (``int()``), matching the legacy
    template-crop arithmetic exactly — the correlation tracker's parity
    with 2024 runs depends on this, so a fractional margin does NOT grow
    the max edge until it accumulates past the next integer.
    """
    x0, y0, x1, y1 = np.asarray(bbox, dtype=np.float64)
    height, width = image_shape
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    half_w, half_h = (x1 - x0) * factor / 2.0, (y1 - y0) * factor / 2.0
    out = np.array(
        [
            np.clip(np.trunc(cx - half_w), 0, width),
            np.clip(np.trunc(cy - half_h), 0, height),
            np.clip(np.trunc(cx + half_w), 0, width),
            np.clip(np.trunc(cy + half_h), 0, height),
        ],
        dtype=np.int64,
    )
    return out
