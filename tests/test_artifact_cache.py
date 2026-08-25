"""Content-addressed stage keys and manifest lifecycle."""

from __future__ import annotations

from pathlib import Path

from semantic_kinematics.pipeline.artifacts import (
    ArtifactStore,
    canonical_json,
    stage_key,
)


def test_canonical_json_is_order_insensitive() -> None:
    assert canonical_json({"b": 1, "a": 2}) == canonical_json({"a": 2, "b": 1})


def test_stage_key_stability_and_sensitivity() -> None:
    base = {"stage": "detect", "config": {"threshold": 0.8}, "io_schema": 1}
    assert stage_key(base) == stage_key(dict(base))
    changed = {**base, "config": {"threshold": 0.9}}
    assert stage_key(changed) != stage_key(base)
    assert len(stage_key(base)) == 12


def test_upstream_key_propagates() -> None:
    up_a = stage_key({"stage": "detect", "config": {"x": 1}})
    up_b = stage_key({"stage": "detect", "config": {"x": 2}})
    down_a = stage_key({"stage": "track", "upstream": [up_a]})
    down_b = stage_key({"stage": "track", "upstream": [up_b]})
    assert down_a != down_b


def test_manifest_lifecycle(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    key = "abc123def456"
    assert not store.is_complete("detect", key)
    directory = store.begin("detect", key, {"config": {"a": 1}})
    assert directory.is_dir()
    # running != complete: an interrupted run is recomputed, not trusted.
    assert not store.is_complete("detect", key)
    store.complete("detect", key)
    assert store.is_complete("detect", key)
    manifest = store.read_manifest("detect", key)
    assert manifest is not None and manifest["status"] == "complete"


def test_failed_manifest(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    store.begin("track", "k", {})
    store.fail("track", "k", "boom")
    assert not store.is_complete("track", "k")
    manifest = store.read_manifest("track", "k")
    assert manifest is not None and manifest["error"] == "boom"


def test_corrupt_manifest_treated_as_absent(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    directory = store.begin("viz", "k", {})
    (directory / "manifest.json").write_text("{not json", encoding="utf-8")
    assert store.read_manifest("viz", "k") is None
    assert not store.is_complete("viz", "k")
