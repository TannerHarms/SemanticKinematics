"""Render the world-space trajectory figure for a pipeline run.

Usage:
    python scripts/plot_trajectories.py <config.yaml> [--min-length N] [--out PATH]

Loads the run's track artifact (the track stage must have completed),
rebuilds the calibration from the config, and draws trajectories colored by
normalized time over the flow-mask map. Output defaults to
<artifacts>/<name>/figures/trajectories.{png,pdf}.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--min-length", type=int, default=0,
                        help="drop tracks shorter than this many samples")
    parser.add_argument("--out", type=Path, default=None,
                        help="output stem (suffixes .png/.pdf are added)")
    args = parser.parse_args()

    import cv2

    from semantic_kinematics.config import load_config
    from semantic_kinematics.core.video import VideoSource
    from semantic_kinematics.pipeline import ArtifactStore
    from semantic_kinematics.pipeline.io import load_tracks
    from semantic_kinematics.pipeline.runner import _keys
    from semantic_kinematics.runtime import setup_logging
    from semantic_kinematics.viz.trajectories import plot_world_trajectories

    setup_logging(verbose=True)
    config = load_config(args.config)
    with VideoSource(config.video.path,
                     frame_range=config.video.frame_range) as video:
        keys = _keys(config, video.fingerprint)
        frame_shape = video.shape

    store = ArtifactStore(config.artifacts_dir / config.name)
    if not store.is_complete("track", keys["track"]):
        print(f"track stage not complete for key {keys['track']}; "
              f"run `semkin run {args.config} --to track` first")
        return 1
    tracks_path = store.stage_dir("track", keys["track"]) / "tracks.parquet"
    _, world = load_tracks(tracks_path)

    frame_rate = (config.video.frame_rate if config.video.frame_rate
                  else world.frame_rate)
    calibration = config.calibration.to_model(frame_rate)

    flow_mask = None
    if config.visualization.flow_mask is not None:
        mask_img = cv2.imread(str(config.visualization.flow_mask),
                              cv2.IMREAD_GRAYSCALE)
        if mask_img is None:
            raise FileNotFoundError(config.visualization.flow_mask)
        flow_mask = mask_img > 0

    out = args.out or (store.root / "figures" / "trajectories")
    plot_world_trajectories(
        world, calibration, frame_shape,
        flow_mask=flow_mask, min_length=args.min_length,
        # The 2024 figures negate the homography's y-down world frame for
        # display; a y-up calibration needs no flip.
        flip_y=not config.calibration.world_y_up,
        out_path=out,
    )
    print(f"figure: {Path(out).with_suffix('.png')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
