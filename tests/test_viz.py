"""Rendering stage tests: colormaps, renderer ops, and file output.

Everything here is synthetic and CPU-light; SAM inference is never run
(the sam_masks renderer is exercised only through its predictor-less no-op
and its lazy-import error path).
"""

from __future__ import annotations

import importlib.util
import logging

import cv2
import matplotlib as mpl
import numpy as np
import pytest

from semantic_kinematics.config.models import VisualizationConfig
from semantic_kinematics.core.calibration import CalibrationModel
from semantic_kinematics.viz import (
    RenderContext,
    ensure_colormaps,
    registered_renderers,
    render_frame,
    stitch_colormaps,
    write_frame,
)

HAS_SAM = importlib.util.find_spec("segment_anything") is not None


def make_context(
    frame: np.ndarray,
    positions_xy: np.ndarray,
    values: np.ndarray,
    *,
    metric: str = "vort",
    clim: tuple[float, float] = (0.0, 1.0),
    flow_mask: np.ndarray | None = None,
    config: VisualizationConfig | None = None,
) -> RenderContext:
    return RenderContext(
        frame_index=0,
        frame_rgb=frame,
        positions_xy=np.asarray(positions_xy, dtype=np.float64),
        values={metric: np.asarray(values, dtype=np.float64)},
        metric=metric,
        cmap=mpl.colormaps["viridis"],
        clim=clim,
        calibration=CalibrationModel(),
        flow_mask=flow_mask,
        sam_predictor=None,
        config=config if config is not None else VisualizationConfig(),
    )


# --------------------------------------------------------------------------- #
# colormaps
# --------------------------------------------------------------------------- #


def test_ensure_colormaps_idempotent() -> None:
    ensure_colormaps()
    ensure_colormaps()  # second call must not raise
    for name in (
        "gray2cool_lite",
        "gray2cool_lite_r",
        "gray2hot_lite",
        "gray2hot_lite_r",
    ):
        assert name in mpl.colormaps
        rgba = mpl.colormaps[name](0.5)
        assert len(rgba) == 4


def test_ensure_colormaps_includes_lgr_family() -> None:
    ensure_colormaps()
    for name in ("gray2cool", "gray2hot", "highContrast_b2r_white"):
        assert name in mpl.colormaps


def test_stitch_colormaps_returns_usable_cmap() -> None:
    data = np.linspace(-1.0, 1.0, 50)
    cmap = stitch_colormaps(data, "viridis", "plasma", name="test_stitch")
    rgba = np.asarray(cmap(np.array([0.0, 0.5, 1.0])))
    assert rgba.shape == (3, 4)
    assert np.all((rgba >= 0.0) & (rgba <= 1.0))
    # A stitch point inside the data range must also work.
    cmap2 = stitch_colormaps(data, "viridis", "plasma", stitch_at=0.5)
    assert len(cmap2(0.25)) == 4


# --------------------------------------------------------------------------- #
# renderers
# --------------------------------------------------------------------------- #


def test_builtin_renderers_registered() -> None:
    names = registered_renderers()
    for name in ("darken", "dots", "field_overlay", "sam_masks"):
        assert name in names


def test_darken_darkens() -> None:
    frame = np.full((16, 16, 3), 100, dtype=np.uint8)
    ctx = make_context(frame, np.empty((0, 2)), np.empty((0,)))
    out = render_frame(frame, ctx, ["darken"])
    assert out.dtype == np.uint8
    assert np.all(out == 75)  # 100 * the legacy 0.75


def test_dots_marks_pixels_near_position() -> None:
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    ctx = make_context(frame, np.array([[20.0, 30.0]]), np.array([1.0]))
    out = render_frame(frame, ctx, ["dots"])
    # A ring of radius 5, thickness 3 around (x=20, y=30): some pixels in
    # the surrounding window must be colored...
    window = out[22:39, 12:29]
    assert np.any(window > 0)
    # ...and the far corner untouched.
    assert np.all(out[50:, 50:] == 0)


def test_field_overlay_respects_flow_mask() -> None:
    frame = np.full((40, 40, 3), 100, dtype=np.uint8)
    positions = np.array([[10.0, 10.0], [30.0, 10.0], [20.0, 30.0]])
    values = np.array([0.0, 1.0, 2.0])
    mask = np.zeros((40, 40), dtype=bool)
    mask[:, :20] = True  # left half only
    config = VisualizationConfig(
        field_interpolation={"kernel": "linear", "smoothing": 0.0}
    )
    ctx = make_context(
        frame, positions, values, clim=(0.0, 2.0), flow_mask=mask, config=config
    )
    out = render_frame(frame, ctx, ["field_overlay"])
    assert out.shape == frame.shape
    # Outside the mask: bit-exact pass-through.
    np.testing.assert_array_equal(out[~mask], frame[~mask])
    # Inside the mask: the 0.7/0.3 blend with the colormapped field changes
    # pixels away from uniform gray.
    assert np.any(out[mask] != 100)


def test_sam_masks_renderer_is_noop_without_predictor(caplog) -> None:
    frame = np.full((8, 8, 3), 50, dtype=np.uint8)
    ctx = make_context(frame, np.array([[4.0, 4.0]]), np.array([0.5]))
    with caplog.at_level(logging.WARNING, logger="semantic_kinematics.viz"):
        out = render_frame(frame, ctx, ["sam_masks"])
    np.testing.assert_array_equal(out, frame)
    assert any("sam_masks" in record.getMessage() for record in caplog.records)


# --------------------------------------------------------------------------- #
# file output
# --------------------------------------------------------------------------- #


def test_write_frame_png_roundtrip(tmp_path) -> None:
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
    path = write_frame(image, tmp_path / "frame", "png", 90)
    assert path.suffix == ".png"
    back_bgr = cv2.imread(str(path))
    assert back_bgr is not None
    back_rgb = cv2.cvtColor(back_bgr, cv2.COLOR_BGR2RGB)
    np.testing.assert_array_equal(back_rgb, image)  # png is lossless


def test_write_frame_jpeg_decodable(tmp_path) -> None:
    rng = np.random.default_rng(1)
    image = rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
    path = write_frame(image, tmp_path / "frame", "jpeg", 90)
    assert path.suffix == ".jpg"
    back = cv2.imread(str(path))
    assert back is not None
    assert back.shape == image.shape


def test_write_frame_rejects_unknown_format(tmp_path) -> None:
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="png"):
        write_frame(image, tmp_path / "frame", "tiff", 90)


# --------------------------------------------------------------------------- #
# clim statistics
# --------------------------------------------------------------------------- #


def test_auto_clim_matches_legacy_statistics() -> None:
    from semantic_kinematics.viz import auto_clim

    values = np.array([0.0, 1.0, 2.0, 3.0, np.nan])
    std = float(np.std(np.array([0.0, 1.0, 2.0, 3.0])))
    lo, hi = auto_clim(values, "ftle")
    assert lo == pytest.approx(0.0 + 0.25 * std)
    assert hi == pytest.approx(3.0 - 0.25 * std)
    # lavd gets the hard lower bound of 0.
    lo_lavd, hi_lavd = auto_clim(values, "lavd")
    assert lo_lavd == 0.0
    assert hi_lavd == pytest.approx(3.0 - 0.25 * std)
    # Explicitly set sides are preserved; only None sides are filled.
    lo2, hi2 = auto_clim(values, "ftle", (None, 5.0))
    assert hi2 == 5.0
    assert lo2 == pytest.approx(0.25 * std)


# --------------------------------------------------------------------------- #
# SAM (installed separately)
# --------------------------------------------------------------------------- #


@pytest.mark.skipif(HAS_SAM, reason="segment_anything is installed")
def test_sam_missing_import_error_says_how_to_install() -> None:
    from semantic_kinematics.viz.sam_overlay import make_predictor

    with pytest.raises(ImportError, match=r"segment-anything\.git"):
        make_predictor(object(), np.zeros((4, 4, 3), dtype=np.uint8))
