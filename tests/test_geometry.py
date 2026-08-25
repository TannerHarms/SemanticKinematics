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
    # 20-wide box, 10% margin = 2 px per side: comfortably integral.
    out = expand_bbox_xyxy(np.array([10, 10, 30, 30]), 1.2, (35, 100))
    x0, y0, x1, y1 = out
    assert x0 == 8 and y0 == 8 and x1 == 32
    assert y1 == 32 and y1 <= 35
    assert out.dtype == np.int64


def test_expand_bbox_truncates_like_legacy() -> None:
    # Legacy int() truncation: a fractional margin does not move the max
    # edge until it accumulates past the next integer (10-wide box, 5%
    # margin = 0.5 px -> unchanged max edge, min edge drops by 1 via floor
    # of 9.5 -> 9).
    out = expand_bbox_xyxy(np.array([10, 10, 20, 20]), 1.1, (100, 100))
    assert out.tolist() == [9, 9, 20, 20]


def test_expand_bbox_identity_factor() -> None:
    out = expand_bbox_xyxy(np.array([2.0, 3.0, 8.0, 9.0]), 1.0, (100, 100))
    assert out.tolist() == [2, 3, 8, 9]
