"""Weight fetching, caching, and verification.

Cache root: ``platformdirs.user_cache_dir("semantic_kinematics")`` —
deliberately outside OneDrive on Windows — overridable with
``SEMKIN_CACHE_DIR``. Downloads stream to ``<file>.part``, are SHA256
verified, and land with an atomic rename; a file already present with the
right hash is a no-op. ``SEMKIN_OFFLINE=1`` turns any would-be download into
an error.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import urllib.request
from importlib import resources
from pathlib import Path
from typing import Any

import platformdirs

from semantic_kinematics.config.models import ModelSpec

__all__ = [
    "cache_dir",
    "fetch",
    "import_local",
    "is_cached",
    "load_registry",
    "resolve_model",
    "verify",
]

logger = logging.getLogger("semantic_kinematics.models")

_CHUNK = 1 << 20  # 1 MiB


def cache_dir() -> Path:
    override = os.environ.get("SEMKIN_CACHE_DIR")
    if override:
        return Path(override)
    return Path(platformdirs.user_cache_dir("semantic_kinematics"))


def load_registry() -> dict[str, dict[str, Any]]:
    """The shipped model registry: name -> entry."""
    text = (resources.files("semantic_kinematics.models") / "registry.json") \
        .read_text(encoding="utf-8-sig")
    data = json.loads(text)
    if data.get("schema_version") != 1:
        raise ValueError(f"unknown registry schema_version {data.get('schema_version')}")
    return data["models"]


def _entry(name: str) -> dict[str, Any]:
    registry = load_registry()
    if name not in registry:
        known = ", ".join(sorted(registry))
        raise KeyError(f"unknown model {name!r}; registry has: {known}")
    return registry[name]


def _model_path(name: str) -> Path:
    return cache_dir() / "models" / name / _entry(name)["filename"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def is_cached(name: str) -> bool:
    try:
        return _model_path(name).is_file()
    except KeyError:
        return False


def _download(url: str, dest: Path, sha256: str, *, label: str) -> None:
    if os.environ.get("SEMKIN_OFFLINE") == "1":
        raise RuntimeError(
            f"SEMKIN_OFFLINE=1 but {label} is not cached (would fetch {url})"
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    logger.info("fetching %s from %s", label, url)
    try:
        from tqdm import tqdm

        with urllib.request.urlopen(url) as response:  # noqa: S310
            total = int(response.headers.get("Content-Length") or 0)
            with part.open("wb") as out, tqdm(
                total=total, unit="B", unit_scale=True, desc=label,
                disable=not os.isatty(2),
            ) as bar:
                while chunk := response.read(_CHUNK):
                    out.write(chunk)
                    bar.update(len(chunk))
    except Exception:
        part.unlink(missing_ok=True)
        raise
    observed = _sha256(part)
    if observed != sha256:
        part.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA256 mismatch for {label}: expected {sha256}, got {observed} "
            f"(corrupt or tampered download)"
        )
    part.replace(dest)


def fetch(name: str, *, force: bool = False) -> Path:
    """Ensure the named registry model is cached and verified; return its path."""
    entry = _entry(name)
    dest = _model_path(name)
    if dest.is_file() and not force:
        return dest
    if entry["sha256"] is None:
        raise RuntimeError(
            f"registry entry {name!r} has no pinned sha256 yet (release not "
            f"published); use import_local() / `semkin models import` with a "
            f"local weights file instead"
        )
    _download(entry["url"], dest, entry["sha256"], label=name)
    return dest


def verify(name: str) -> bool:
    """Re-hash a cached model against the registry pin. False if not cached."""
    entry = _entry(name)
    dest = _model_path(name)
    if not dest.is_file():
        return False
    if entry["sha256"] is None:
        logger.warning("%s has no pinned sha256; cannot verify", name)
        return True
    observed = _sha256(dest)
    if observed != entry["sha256"]:
        raise RuntimeError(
            f"cached {name} is corrupt: expected {entry['sha256']}, got {observed}"
        )
    return True


def import_local(name: str, source: Path) -> Path:
    """Copy a locally held weights file into the cache slot for ``name``.

    The bridge while the release assets are unpublished, and the landing
    step for freshly trained weights. Verifies against the registry pin when
    one exists.
    """
    entry = _entry(name)
    source = Path(source)
    if not source.is_file():
        raise FileNotFoundError(source)
    if entry["sha256"] is not None:
        observed = _sha256(source)
        if observed != entry["sha256"]:
            raise RuntimeError(
                f"{source} does not match the registry pin for {name}: "
                f"expected {entry['sha256']}, got {observed}"
            )
    dest = _model_path(name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, dest)
    logger.info("imported %s -> %s", source, dest)
    return dest


def builder_kwargs_for(spec: ModelSpec) -> dict[str, Any]:
    """Constructor kwargs for a spec: registry-recorded, spec.options on top.

    The paper detectors were trained with non-default inference settings
    (min_size 256, rpn_score_thresh 0.75, ...) extracted from the original
    pickles and pinned in the registry; reproducing them is part of
    reproducing the paper.
    """
    kwargs: dict[str, Any] = {}
    if spec.name is not None:
        kwargs.update(_entry(spec.name).get("builder_kwargs") or {})
    kwargs.update(spec.options)
    return kwargs


def resolve_model(spec: ModelSpec) -> Path:
    """Resolve a config :class:`ModelSpec` to a local weights path."""
    if spec.name is not None:
        return fetch(spec.name)
    if spec.path is not None:
        if not spec.path.is_file():
            raise FileNotFoundError(spec.path)
        if spec.sha256 is not None:
            observed = _sha256(spec.path)
            if observed != spec.sha256:
                raise RuntimeError(
                    f"{spec.path} sha256 mismatch: expected {spec.sha256}, "
                    f"got {observed}"
                )
        return spec.path
    # url source (sha256 enforced by the ModelSpec validator)
    dest = cache_dir() / "models" / "adhoc" / Path(spec.url).name
    if not dest.is_file():
        _download(spec.url, dest, spec.sha256, label=Path(spec.url).name)
    return dest
