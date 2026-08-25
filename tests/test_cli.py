"""CLI surface smoke tests."""

from __future__ import annotations

from typer.testing import CliRunner

from semantic_kinematics.cli import app

runner = CliRunner()


def test_help() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in ("run", "validate", "info", "models", "registry"):
        assert command in result.output


def test_models_list() -> None:
    result = runner.invoke(app, ["models", "list"])
    assert result.exit_code == 0
    assert "maskrcnn_pond_debris" in result.output
    assert "sam_vit_h" in result.output


def test_registry_lists_builtins() -> None:
    result = runner.invoke(app, ["registry"])
    assert result.exit_code == 0
    assert "tiled_maskrcnn" in result.output
    assert "simple_correlation" in result.output
    assert "blob" in result.output


def test_train_is_declared_stub() -> None:
    result = runner.invoke(app, ["train", "x.yaml"])
    assert result.exit_code != 0
    assert isinstance(result.exception, NotImplementedError)
