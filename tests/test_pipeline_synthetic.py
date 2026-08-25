"""The backbone integration test: full pipeline on a synthetic video.

Programmed blob motion through the blob detector exercises
detect -> track -> kinematics -> viz in seconds, with zero model downloads
and zero torch inference. Because the motion is known, tracking output is
checkable against ground truth.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from semantic_kinematics.config import load_config
from semantic_kinematics.pipeline import run_pipeline
from semantic_kinematics.pipeline.io import load_kinematics, load_tracks
from tests.synthetic import grid_positions, make_blob_video, rigid_rotation

OMEGA = 0.35  # rad/s
FPS = 10.0
N_FRAMES = 24


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("synthetic_run")
    initial = grid_positions(4, 4, spacing=28.0, origin=(110.0, 64.0))
    make_blob_video(root / "video.avi",
                    rigid_rotation(initial, (160.0, 106.0), OMEGA),
                    n_frames=N_FRAMES, size=(240, 320), fps=FPS,
                    blob_sigma=2.5)
    config = {
        "name": "synthetic",
        "base_dir": ".",
        "artifacts_dir": "artifacts",
        "device": "cpu",
        "video": {"path": "video.avi", "frame_rate": FPS},
        "calibration": {"world_y_up": False},
        "detection": {"scheme": "blob",
                      "params": {"threshold": 100, "min_area": 4}},
        "tracking": {
            "scheme": "simple_correlation",
            "min_track_length": 3,
            # search_added_pix must stay well under the 28 px blob spacing:
            # the blobs are identical Gaussians, and a window that reaches a
            # neighbor makes TM_CCORR_NORMED associations ambiguous.
            "params": {"search_added_pix": 8, "velocity_threshold": 500,
                       "acceleration_threshold": 5000,
                       "xcorr_coef_threshold": 0.8,
                       "nearness_threshold": 12},
            "postprocess": [
                {"scheme": "smooth",
                 "params": {"median_filter": 3, "gaussian_filter": 1}},
            ],
        },
        "kinematics": {
            "window_time": 0.5,
            "k_neighbors": 6,
            "regression": {"kind": "pseudoinverse"},
            "metrics": ["vort", "ftle", "lavd"],
        },
        "visualization": {
            "renderers": ["darken", "dots"],
            "image_format": "png",
        },
    }
    (root / "run.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    return root


def test_full_pipeline(run_dir: Path) -> None:
    config = load_config(run_dir / "run.yaml")
    result = run_pipeline(config, to="viz")

    tracks_path = result.dirs["track"] / "tracks.parquet"
    sensor, world = load_tracks(tracks_path)
    assert len(sensor) >= 12, "most of the 16 blobs should be tracked"
    lengths = sensor.lengths()
    assert lengths.max() >= N_FRAMES - 4, "long tracks expected on clean data"

    dataset = load_kinematics(result.dirs["kinematics"] / "kinematics.nc")
    vort = dataset["metric_vort"].values
    finite = np.isfinite(vort)
    assert finite.mean() > 0.9, "clean tracking should give near-full validity"
    # Rigid rotation at OMEGA: vorticity ~ 2*OMEGA (standard sign; these are
    # literal pixel coordinates, so no flip is involved).
    median = np.nanmedian(vort[finite])
    assert median == pytest.approx(2 * OMEGA, rel=0.05)

    rendered = list((result.dirs["viz"]).rglob("im_*.png"))
    assert rendered, "viz stage should write frames"


def test_rerun_is_cache_hit(run_dir: Path) -> None:
    config = load_config(run_dir / "run.yaml")
    result = run_pipeline(config, to="viz")
    assert result.skipped == {"detect", "track", "kinematics", "viz"}


def test_force_recomputes_downstream(run_dir: Path) -> None:
    config = load_config(run_dir / "run.yaml")
    result = run_pipeline(config, to="kinematics", force=["track"])
    assert "detect" in result.skipped
    assert "track" not in result.skipped
    assert "kinematics" not in result.skipped
