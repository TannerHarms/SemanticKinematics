"""The detector registry: discovery, validated building, extension points."""

from __future__ import annotations

import numpy as np
import pydantic
import pytest

import semantic_kinematics.detect as detect
from semantic_kinematics.config.models import SchemeConfig
from semantic_kinematics.core.detections import FrameDetections
from semantic_kinematics.detect import base as detect_base


class TestBuiltins:
    def test_builtins_registered_on_import(self) -> None:
        names = detect.registered_detectors()
        assert {"blob", "tiled_maskrcnn"} <= set(names)
        assert names == sorted(names)

    def test_get_detector(self) -> None:
        assert detect.get_detector("blob").name == "blob"
        assert detect.get_detector("tiled_maskrcnn").name == "tiled_maskrcnn"

    def test_get_unknown_names_the_known(self) -> None:
        with pytest.raises(KeyError, match="blob"):
            detect.get_detector("does_not_exist")


class TestBuildDetector:
    def test_build_blob_with_params(self) -> None:
        scheme = SchemeConfig(
            scheme="blob", params={"threshold": 60, "min_area": 1}
        )
        detector = detect.build_detector(scheme)
        assert isinstance(detector, detect.get_detector("blob"))
        assert detector.config.threshold == 60
        assert detector.config.min_area == 1
        assert detector.config.invert is False  # default preserved

    def test_unknown_param_raises_naming_scheme(self) -> None:
        scheme = SchemeConfig(scheme="blob", params={"bogus": 1})
        with pytest.raises(ValueError, match="blob"):
            detect.build_detector(scheme)

    def test_maskrcnn_builds_without_torch(self) -> None:
        # Construction must not import torch or touch weights: the model
        # resolves lazily on the first detect_frame call.
        scheme = SchemeConfig(
            scheme="tiled_maskrcnn",
            params={"model": {"name": "some-registry-name"}},
        )
        detector = detect.build_detector(scheme, device=None)
        assert isinstance(detector, detect.get_detector("tiled_maskrcnn"))
        assert detector.config.tiling.pix_x == 400
        assert detector.config.tiling.pix_y == 400
        assert detector.config.tiling.overlap == pytest.approx(0.2)
        assert detector.config.objectness_threshold == pytest.approx(0.8)
        assert detector.config.mask_pixel_threshold == 175
        assert detector.config.save_masks is False

    def test_maskrcnn_requires_model(self) -> None:
        scheme = SchemeConfig(scheme="tiled_maskrcnn", params={})
        with pytest.raises(ValueError, match="tiled_maskrcnn"):
            detect.build_detector(scheme)

    def test_maskrcnn_unknown_param_raises(self) -> None:
        scheme = SchemeConfig(
            scheme="tiled_maskrcnn",
            params={"model": {"name": "x"}, "bogus": 1},
        )
        with pytest.raises(ValueError, match="tiled_maskrcnn"):
            detect.build_detector(scheme)


class _NullConfig(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid")

    gain: float = 1.0


def _make_detector_class(name: str) -> type[detect.Detector]:
    class _Custom(detect.Detector):
        config_model = _NullConfig

        def detect_frame(self, frame, frame_index):
            return FrameDetections(
                frame_index=frame_index,
                centroids_xy=np.zeros((0, 2)),
                bboxes_xyxy=np.zeros((0, 4)),
                scores=np.zeros((0,)),
            )

    _Custom.name = name
    return _Custom


class TestExtension:
    def test_custom_detector_registers_and_builds(self) -> None:
        name = "custom_test_detector"
        try:
            cls = detect.register_detector(_make_detector_class(name))
            assert name in detect.registered_detectors()
            detector = detect.build_detector(
                SchemeConfig(scheme=name, params={"gain": 2.5})
            )
            assert isinstance(detector, cls)
            assert detector.config.gain == pytest.approx(2.5)
            det = detector.detect_frame(
                np.zeros((8, 8, 3), dtype=np.uint8), 3
            )
            assert det.frame_index == 3 and len(det) == 0
        finally:
            detect_base._REGISTRY.pop(name, None)

    def test_duplicate_registration_raises(self) -> None:
        name = "dup_test_detector"
        try:
            first = detect.register_detector(_make_detector_class(name))
            # Re-registering the SAME class is tolerated (module reimport).
            assert detect.register_detector(first) is first
            with pytest.raises(ValueError, match=name):
                detect.register_detector(_make_detector_class(name))
            assert detect.get_detector(name) is first
        finally:
            detect_base._REGISTRY.pop(name, None)

    def test_missing_declarations_rejected(self) -> None:
        class Incomplete(detect.Detector):
            def detect_frame(self, frame, frame_index):
                raise NotImplementedError

        with pytest.raises(TypeError, match="name"):
            detect.register_detector(Incomplete)
