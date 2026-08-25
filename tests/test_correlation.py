"""The correlation-peak helper: shift recovery, both arithmetic modes, score.

The geometry is chosen so every quantity is exact: a 20-pixel-wide bbox makes
the 1.1x template expansion symmetric-integer (template center == bbox
center), the bbox sits far enough from the frame edge that the search window
is unclipped (window center == bbox center), and the shifted copy in frame 2
is pixel-identical — so the programmed integer shift is recovered exactly and
the peak score is 1.0.
"""

from __future__ import annotations

import numpy as np

from semantic_kinematics.core.geometry import expand_bbox_xyxy
from semantic_kinematics.track.correlation import correlation_peak

FRAME_SHAPE = (200, 300)
BACKGROUND = 20
BBOX = np.array([140.0, 90.0, 160.0, 110.0])  # 20x20, center (150, 100)
CENTER = np.array([150.0, 100.0])
SHIFT = np.array([7.0, -5.0])  # (x, y)


def _texture(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.integers(0, 2, size=(20, 20)).astype(np.uint8) * 200
            + np.uint8(30))


def _place(texture: np.ndarray, center_xy: np.ndarray) -> np.ndarray:
    frame = np.full(FRAME_SHAPE, BACKGROUND, dtype=np.uint8)
    h, w = texture.shape
    x0 = int(center_xy[0]) - w // 2
    y0 = int(center_xy[1]) - h // 2
    frame[y0:y0 + h, x0:x0 + w] = texture
    return frame


def _template(frame1: np.ndarray) -> np.ndarray:
    tx0, ty0, tx1, ty1 = expand_bbox_xyxy(BBOX, 1.1, FRAME_SHAPE)
    return frame1[ty0:ty1, tx0:tx1]


def test_fixed_arithmetic_recovers_programmed_shift() -> None:
    texture = _texture()
    frame1 = _place(texture, CENTER)
    frame2 = _place(texture, CENTER + SHIFT)

    peak, translation, score = correlation_peak(
        _template(frame1), frame2, CENTER, BBOX,
        pix_add=75, iterations=1, legacy_arithmetic=False,
    )
    assert np.allclose(translation, SHIFT)
    assert np.allclose(peak, CENTER + SHIFT)
    assert score > 0.99


def test_legacy_arithmetic_differs_by_exactly_the_translation() -> None:
    texture = _texture()
    frame1 = _place(texture, CENTER)
    frame2 = _place(texture, CENTER + SHIFT)
    template = _template(frame1)

    peak_fixed, translation, _ = correlation_peak(
        template, frame2, CENTER, BBOX,
        pix_add=75, iterations=1, legacy_arithmetic=False,
    )
    peak_legacy, translation_legacy, _ = correlation_peak(
        template, frame2, CENTER, BBOX,
        pix_add=75, iterations=1, legacy_arithmetic=True,
    )
    # Same measured translation; the legacy bug adds it in twice.
    assert np.allclose(translation_legacy, translation)
    assert np.allclose(peak_legacy - peak_fixed, translation)
    assert np.allclose(peak_legacy, CENTER + 2.0 * SHIFT)


def test_score_threshold_rejects_noise() -> None:
    texture = _texture()
    frame1 = _place(texture, CENTER)
    # Frame 2 does not contain the pattern at all: for a high-contrast
    # template over a flat window, TM_CCORR_NORMED tops out near
    # mean(T)/rms(T) (~0.8 here), well under the 0.95 acceptance threshold.
    frame2 = np.full(FRAME_SHAPE, BACKGROUND, dtype=np.uint8)

    _, _, score = correlation_peak(
        _template(frame1), frame2, CENTER, BBOX, pix_add=75, iterations=1,
    )
    assert score < 0.9
