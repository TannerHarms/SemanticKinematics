"""Config loading: YAML/JSON parsing and path resolution.

Committed configs contain only relative paths; everything resolves against
the config file's directory joined with ``base_dir``, so a config travels
with its data and never encodes a machine.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import yaml

from semantic_kinematics.config.models import PipelineConfig

__all__ = ["load_config"]

logger = logging.getLogger("semantic_kinematics.config")


def _read(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        data = yaml.safe_load(text)
    elif path.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        raise ValueError(
            f"unsupported config format {path.suffix!r} (use .yaml/.yml/.json)"
        )
    if not isinstance(data, dict):
        raise ValueError(f"config root must be a mapping, got {type(data).__name__}")
    return data


def load_config(path: Path | str, *, strict_paths: bool = False) -> PipelineConfig:
    """Load, validate, and path-resolve a pipeline config.

    With ``strict_paths`` (used on the committed example configs in CI),
    absolute paths anywhere in the file are an error instead of a warning.
    """
    path = Path(path).resolve()
    config = PipelineConfig.model_validate(_read(path))

    root = (path.parent / config.base_dir).resolve()

    def resolve(p: Path | None, label: str) -> Path | None:
        if p is None:
            return None
        if p.is_absolute():
            message = (
                f"{label} is an absolute path ({p}); committed configs "
                f"should use paths relative to the config file"
            )
            if strict_paths:
                raise ValueError(message)
            logger.warning(message)
            return p
        return (root / p).resolve()

    update: dict[str, Any] = {
        "base_dir": root,
        "artifacts_dir": resolve(config.artifacts_dir, "artifacts_dir"),
        "video": config.video.model_copy(
            update={"path": resolve(config.video.path, "video.path")}
        ),
    }
    viz_update: dict[str, Any] = {}
    if config.visualization.flow_mask is not None:
        viz_update["flow_mask"] = resolve(
            config.visualization.flow_mask, "visualization.flow_mask"
        )
    if config.visualization.sam is not None and config.visualization.sam.path is not None:
        viz_update["sam"] = config.visualization.sam.model_copy(
            update={"path": resolve(config.visualization.sam.path,
                                    "visualization.sam.path")}
        )
    if viz_update:
        update["visualization"] = config.visualization.model_copy(update=viz_update)

    detection_model = config.detection.params.get("model")
    if isinstance(detection_model, dict) and detection_model.get("path"):
        params = dict(config.detection.params)
        model = dict(detection_model)
        model["path"] = str(resolve(Path(model["path"]), "detection.params.model.path"))
        params["model"] = model
        update["detection"] = config.detection.model_copy(update={"params": params})

    return config.model_copy(update=update)
