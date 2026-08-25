"""The coordinate contract helpers."""

from __future__ import annotations

import numpy as np
import pytest

from semantic_kinematics.core.geometry import expand_bbox_xyxy, rc_to_xy, xy_to_rc


def test_rc_xy_round_trip() -> None:
    points = np.array([[1.5, 2.5], [10.0, 0.0]])
    assert np.array_equal(xy_to_rc(rc_to_xy(points)), points)


def test_rc_to_xy_swaps_columns() -> None:
    out = rc_to_xy(np.array([[3.0, 7.0]]))
    assert out.tolist() == [[7.0, 3.0]]


def test_shape_validation() -> None:
    with pytest.raises(ValueError, match=r"\(N, 2\)"):
        rc_to_xy(np.zeros(3))


def test_expand_bbox_grows_and_clips() -> None:
    out = expand_bbox_xyxy(np.array([10, 10, 20, 20]), 1.1, (25, 100))
    x0, y0, x1, y1 = out
    assert x0 < 10 and y0 < 10 and x1 > 20
    assert y1 <= 25 and x1 <= 100
    assert out.dtype == np.int64


def test_expand_bbox_identity_factor() -> None:
    out = expand_bbox_xyxy(np.array([2.0, 3.0, 8.0, 9.0]), 1.0, (100, 100))
    assert out.tolist() == [2, 3, 8, 9]
