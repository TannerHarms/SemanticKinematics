"""Config validation and loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from semantic_kinematics.config import load_config
from semantic_kinematics.config.models import ModelSpec, PipelineConfig

REPO = Path(__file__).resolve().parents[1]
EXAMPLES = REPO / "configs" / "examples"


@pytest.mark.parametrize("name", ["alldebris_short.yaml", "pond_debris_test.yaml"])
def test_committed_examples_load_strict(name: str) -> None:
    config = load_config(EXAMPLES / name, strict_paths=True)
    assert config.video.path.is_absolute()
    assert config.video.path.is_file(), f"fixture missing: {config.video.path}"
    assert config.detection.scheme == "tiled_maskrcnn"


def test_device_gpu_rejected_with_hint() -> None:
    with pytest.raises(ValueError, match="legacy value 'gpu'"):
        PipelineConfig.model_validate({
            "name": "x", "device": "gpu",
            "video": {"path": "v.avi"},
            "detection": {"scheme": "blob"},
            "tracking": {"scheme": "simple_correlation"},
        })


def test_unknown_top_level_key_rejected() -> None:
    with pytest.raises(ValueError, match="extra"):
        PipelineConfig.model_validate({
            "name": "x", "surprise": 1,
            "video": {"path": "v.avi"},
            "detection": {"scheme": "blob"},
            "tracking": {"scheme": "simple_correlation"},
        })


def test_model_spec_exactly_one_source() -> None:
    ModelSpec(name="maskrcnn_lab_debris")
    with pytest.raises(ValueError, match="exactly one"):
        ModelSpec(name="a", path=Path("b.pth"))
    with pytest.raises(ValueError, match="exactly one"):
        ModelSpec()
    with pytest.raises(ValueError, match="sha256"):
        ModelSpec(url="https://example.com/w.pth")


def test_relative_paths_resolve_against_config_dir(tmp_path: Path) -> None:
    (tmp_path / "data").mkdir()
    video = tmp_path / "data" / "v.avi"
    video.write_bytes(b"")
    (tmp_path / "run.yaml").write_text(
        """
name: t
video: {path: data/v.avi, frame_rate: 10}
detection: {scheme: blob}
tracking: {scheme: simple_correlation}
""",
        encoding="utf-8",
    )
    config = load_config(tmp_path / "run.yaml")
    assert config.video.path == video.resolve()
    assert config.artifacts_dir == (tmp_path / "artifacts").resolve()


def test_absolute_path_fails_strict(tmp_path: Path) -> None:
    (tmp_path / "run.yaml").write_text(
        f"""
name: t
video: {{path: '{tmp_path.as_posix()}/v.avi', frame_rate: 10}}
detection: {{scheme: blob}}
tracking: {{scheme: simple_correlation}}
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="absolute"):
        load_config(tmp_path / "run.yaml", strict_paths=True)


def test_json_config_accepted(tmp_path: Path) -> None:
    (tmp_path / "run.json").write_text(
        '{"name": "t", "video": {"path": "v.avi", "frame_rate": 10},'
        ' "detection": {"scheme": "blob"},'
        ' "tracking": {"scheme": "simple_correlation"}}',
        encoding="utf-8",
    )
    config = load_config(tmp_path / "run.json")
    assert config.name == "t"
