"""Quickstart: the committed 6 MB lab-debris clip, end to end.

Run from the repo root (with the dev environment active):

    python examples/quickstart.py

First run fetches the 175 MB LabDebris detector into the local cache
(GitHub release asset, SHA256-verified). Expect a few minutes of CPU
inference on the short clip; a CUDA GPU speeds up detection substantially.
"""

from __future__ import annotations

from pathlib import Path

from semantic_kinematics.config import load_config
from semantic_kinematics.pipeline import run_pipeline

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    config = load_config(REPO / "configs" / "examples" / "alldebris_short.yaml")
    result = run_pipeline(config, to="viz", verbose=True)
    for stage, directory in result.dirs.items():
        print(f"{stage:<10} -> {directory}")
    viz_dir = result.dirs.get("viz")
    if viz_dir is not None:
        rendered = sorted(viz_dir.rglob("im_*.png"))
        if rendered:
            print(f"\nfirst rendered frame: {rendered[0]}")


if __name__ == "__main__":
    main()
