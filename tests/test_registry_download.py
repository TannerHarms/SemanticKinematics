"""Model registry and downloader behavior. No network: file:// URLs only."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from semantic_kinematics.models import download as dl


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path: Path, monkeypatch) -> Path:
    cache = tmp_path / "cache"
    monkeypatch.setenv("SEMKIN_CACHE_DIR", str(cache))
    return cache


def test_registry_entries_are_complete() -> None:
    registry = dl.load_registry()
    assert {"maskrcnn_pond_debris", "maskrcnn_lab_debris",
            "maskrcnn_sheep_flow", "sam_vit_h"} <= set(registry)
    for name, entry in registry.items():
        assert entry["url"].startswith("https://"), name
        assert entry["sha256"] and len(entry["sha256"]) == 64, name
        assert entry["size_bytes"] > 0, name


def test_cache_dir_env_override(isolated_cache: Path) -> None:
    assert dl.cache_dir() == isolated_cache


def test_unknown_model_lists_known() -> None:
    with pytest.raises(KeyError, match="maskrcnn_lab_debris"):
        dl.fetch("nope")


def test_download_verifies_sha(tmp_path: Path, monkeypatch) -> None:
    payload = b"model weights bytes"
    source = tmp_path / "weights.pth"
    source.write_bytes(payload)
    url = source.resolve().as_uri()
    good = hashlib.sha256(payload).hexdigest()
    dest = tmp_path / "out" / "weights.pth"

    dl._download(url, dest, good, label="test")
    assert dest.read_bytes() == payload
    assert not dest.with_suffix(".pth.part").exists()

    bad_dest = tmp_path / "out" / "bad.pth"
    with pytest.raises(RuntimeError, match="SHA256 mismatch"):
        dl._download(url, bad_dest, "0" * 64, label="test")
    assert not bad_dest.exists()


def test_offline_mode_blocks_download(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SEMKIN_OFFLINE", "1")
    with pytest.raises(RuntimeError, match="SEMKIN_OFFLINE"):
        dl._download("https://example.com/w.pth", tmp_path / "w.pth",
                     "0" * 64, label="w")


def test_import_local_rejects_wrong_hash(tmp_path: Path) -> None:
    wrong = tmp_path / "wrong.pth"
    wrong.write_bytes(b"not the real weights")
    with pytest.raises(RuntimeError, match="does not match"):
        dl.import_local("maskrcnn_lab_debris", wrong)
    assert not dl.is_cached("maskrcnn_lab_debris")


def test_resolve_model_local_path(tmp_path: Path) -> None:
    from semantic_kinematics.config.models import ModelSpec

    weights = tmp_path / "local.pth"
    weights.write_bytes(b"abc")
    spec = ModelSpec(path=weights)
    assert dl.resolve_model(spec) == weights
    spec_checked = ModelSpec(path=weights,
                             sha256=hashlib.sha256(b"abc").hexdigest())
    assert dl.resolve_model(spec_checked) == weights
    with pytest.raises(RuntimeError, match="mismatch"):
        dl.resolve_model(ModelSpec(path=weights, sha256="0" * 64))
