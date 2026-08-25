"""Guards against repeating the lgr repo's 461 MB .git: media stays out.

Every tracked file must be under 12 MB unless explicitly allowlisted, and
committed notebooks (if any ever land) must have stripped outputs.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
LIMIT = 12 * 1024 * 1024
ALLOWLIST: set[str] = set()


def _tracked_files() -> list[str]:
    result = subprocess.run(
        ["git", "ls-files"], cwd=REPO, capture_output=True, text=True,
        check=False,
    )
    if result.returncode != 0:
        pytest.skip("not a git checkout")
    return result.stdout.splitlines()


def test_no_large_tracked_files() -> None:
    offenders = []
    for name in _tracked_files():
        path = REPO / name
        if name in ALLOWLIST or not path.is_file():
            continue
        size = path.stat().st_size
        if size > LIMIT:
            offenders.append(f"{name} ({size / 1e6:.1f} MB)")
    assert not offenders, (
        "files exceed the 12 MB tracked-size limit (use the model registry "
        f"or release assets instead): {offenders}"
    )


def test_no_committed_notebook_outputs() -> None:
    dirty = []
    for name in _tracked_files():
        if not name.endswith(".ipynb"):
            continue
        cells = json.loads((REPO / name).read_text(encoding="utf-8")).get(
            "cells", []
        )
        if any(cell.get("outputs") for cell in cells):
            dirty.append(name)
    assert not dirty, f"notebooks with committed outputs: {dirty}"


def test_no_weights_or_media_tracked_outside_fixtures() -> None:
    bad = []
    for name in _tracked_files():
        suffix = Path(name).suffix.lower()
        if suffix in (".pth", ".nc"):
            bad.append(name)
        if suffix in (".avi", ".mp4", ".mov") and not name.startswith(
            "data/videos/"
        ):
            bad.append(name)
    assert not bad, f"binary artifacts tracked outside their homes: {bad}"
