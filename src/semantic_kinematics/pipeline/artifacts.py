"""Content-addressed artifact store with sidecar manifests."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = ["ArtifactStore", "canonical_json", "stage_key"]

logger = logging.getLogger("semantic_kinematics.pipeline")

_MANIFEST = "manifest.json"


def canonical_json(payload: Any) -> str:
    """Deterministic JSON: sorted keys, no whitespace variance."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def stage_key(payload: dict[str, Any]) -> str:
    """First 12 hex chars of the SHA256 of the canonical payload.

    The payload must contain the stage config (as a plain dict), the keys of
    every upstream stage, the input fingerprint where the stage reads
    external data, and an ``io_schema`` version — so schema migrations also
    invalidate caches.
    """
    return hashlib.sha256(canonical_json(payload).encode()).hexdigest()[:12]


@dataclass(frozen=True)
class ArtifactStore:
    """Filesystem layout ``root/<stage>/<key>/`` plus manifest bookkeeping."""

    root: Path

    def stage_dir(self, stage: str, key: str) -> Path:
        return self.root / stage / key

    def _manifest_path(self, stage: str, key: str) -> Path:
        return self.stage_dir(stage, key) / _MANIFEST

    def begin(self, stage: str, key: str, manifest: dict[str, Any]) -> Path:
        """Create the stage dir and write a ``running`` manifest; return the dir."""
        directory = self.stage_dir(stage, key)
        directory.mkdir(parents=True, exist_ok=True)
        record = dict(manifest)
        record.update(status="running", stage=stage, key=key,
                      started=time.strftime("%Y-%m-%dT%H:%M:%S"))
        self._manifest_path(stage, key).write_text(
            json.dumps(record, indent=2, default=str), encoding="utf-8"
        )
        return directory

    def _update(self, stage: str, key: str, **fields: Any) -> None:
        path = self._manifest_path(stage, key)
        record = json.loads(path.read_text(encoding="utf-8"))
        record.update(fields)
        path.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")

    def complete(self, stage: str, key: str) -> None:
        self._update(stage, key, status="complete",
                     finished=time.strftime("%Y-%m-%dT%H:%M:%S"))

    def fail(self, stage: str, key: str, error: str) -> None:
        self._update(stage, key, status="failed", error=error)

    def read_manifest(self, stage: str, key: str) -> dict[str, Any] | None:
        path = self._manifest_path(stage, key)
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            logger.warning("unreadable manifest at %s; treating as absent", path)
            return None

    def is_complete(self, stage: str, key: str) -> bool:
        manifest = self.read_manifest(stage, key)
        return bool(manifest and manifest.get("status") == "complete")
