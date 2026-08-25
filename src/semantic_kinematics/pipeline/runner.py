"""The stage DAG and its runner.

Four stages — detect, track (calibration folded in), kinematics, viz — each
keyed by a content hash of its config, its upstream keys, and the video
fingerprint. A completed stage is a cache hit; ``force`` recomputes a stage
and everything downstream of it (because downstream keys hash the upstream
keys, forcing upstream necessarily re-keys downstream only when the
upstream *result location* changes — so force propagates explicitly).
"""

from __future__ import annotations

import logging
import traceback
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from semantic_kinematics.config.models import PipelineConfig
from semantic_kinematics.pipeline.artifacts import ArtifactStore, stage_key
from semantic_kinematics.pipeline.io import (
    IO_SCHEMA,
    load_detections,
    load_kinematics,
    load_tracks,
    save_detections,
    save_kinematics,
    save_tracks,
)
from semantic_kinematics.runtime import resolve_device, setup_logging

__all__ = ["STAGE_ORDER", "RunResult", "run_pipeline"]

logger = logging.getLogger("semantic_kinematics.pipeline")

STAGE_ORDER = ("detect", "track", "kinematics", "viz")


@dataclass
class RunResult:
    """Where each executed (or cache-hit) stage put its artifact."""

    keys: dict[str, str] = field(default_factory=dict)
    dirs: dict[str, Path] = field(default_factory=dict)
    skipped: set[str] = field(default_factory=set)


def _import_plugins(config: PipelineConfig) -> None:
    import importlib

    for module in config.plugins:
        importlib.import_module(module)


def _video(config: PipelineConfig):
    from semantic_kinematics.core.video import VideoSource

    return VideoSource(config.video.path, frame_range=config.video.frame_range)


def _frame_rate(config: PipelineConfig, video) -> float:
    return (config.video.frame_rate if config.video.frame_rate is not None
            else video.fps)


def _file_stamp(path) -> dict[str, int] | str | None:
    """A cheap content proxy for config-referenced files (weights, masks).

    Hashing paths alone would let an in-place file swap produce a stale
    cache hit; size + mtime_ns catches that without hashing 175 MB of
    weights on every run.
    """
    if path is None:
        return None
    try:
        stat = Path(path).stat()
    except OSError:
        return "missing"
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _keys(config: PipelineConfig, fingerprint: str) -> dict[str, str]:
    model = config.detection.params.get("model")
    model_path = model.get("path") if isinstance(model, dict) else None
    detect = stage_key({
        "stage": "detect", "io_schema": IO_SCHEMA,
        "config": config.detection.model_dump(mode="json"),
        "video": fingerprint,
        "frame_rate": config.video.frame_rate,
        "model_file": _file_stamp(model_path),
    })
    track = stage_key({
        "stage": "track", "io_schema": IO_SCHEMA,
        "config": config.tracking.model_dump(mode="json"),
        "calibration": config.calibration.model_dump(mode="json"),
        "upstream": [detect],
    })
    kinematics = stage_key({
        "stage": "kinematics", "io_schema": IO_SCHEMA,
        "config": config.kinematics.model_dump(mode="json"),
        "upstream": [track],
    })
    viz = stage_key({
        "stage": "viz", "io_schema": IO_SCHEMA,
        "config": config.visualization.model_dump(mode="json"),
        "upstream": [track, kinematics],
        "video": fingerprint,
        "flow_mask_file": _file_stamp(config.visualization.flow_mask),
    })
    return {"detect": detect, "track": track,
            "kinematics": kinematics, "viz": viz}


def _run_detect(config: PipelineConfig, video, out_dir: Path) -> None:
    from semantic_kinematics.detect import build_detector

    detector = build_detector(config.detection,
                              device=resolve_device(config.device))
    detections = detector.run(video, frame_rate=_frame_rate(config, video))
    save_detections(detections, out_dir / "detections.parquet")
    logger.info("detect: %d detections across %d frames",
                detections.total_detections, detections.n_frames)


def _run_track(config: PipelineConfig, video, detections_path: Path,
               out_dir: Path) -> None:
    from semantic_kinematics.track import build_tracker, build_transform

    detections = load_detections(detections_path)
    tracker = build_tracker(config.tracking,
                            min_track_length=config.tracking.min_track_length)
    sensor = tracker.track(video, detections)
    logger.info("track: %d raw tracks", len(sensor))

    transforms = [build_transform(s) for s in config.tracking.postprocess]
    for t in transforms:
        if t.space == "sensor":
            sensor = t(sensor)
    calibration = config.calibration.to_model(detections.frame_rate)
    world = calibration.calibrate(sensor)
    for t in transforms:
        if t.space == "world":
            world = t(world)
    save_tracks(sensor, world, out_dir / "tracks.parquet")
    logger.info("track: %d tracks after transforms", len(sensor))


def _run_kinematics(config: PipelineConfig, tracks_path: Path,
                    out_dir: Path) -> None:
    from semantic_kinematics.kinematics import run_kinematics

    _, world = load_tracks(tracks_path)
    result = run_kinematics(world, config.kinematics)
    save_kinematics(
        result, out_dir / "kinematics.nc",
        provenance={
            "config": config.model_dump(mode="json"),
            "n_tracks": len(world),
        },
    )
    n_windows = len(result.windows)
    logger.info("kinematics: %d particles, %d windows, metrics %s",
                result.trajectory.n_particles, n_windows,
                sorted(result.metrics))


def _run_viz(config: PipelineConfig, video, tracks_path: Path,
             kinematics_path: Path, out_dir: Path) -> None:
    import matplotlib

    from semantic_kinematics.config.models import MetricStyle
    from semantic_kinematics.viz import (
        RenderContext,
        auto_clim,
        ensure_colormaps,
        export_movie,
        render_frame,
        write_frame,
    )

    ensure_colormaps()
    sensor, _ = load_tracks(tracks_path)
    dataset = load_kinematics(kinematics_path)
    viz_cfg = config.visualization

    sam_predictor_model = None
    if "sam_masks" in viz_cfg.renderers and viz_cfg.sam is not None:
        from semantic_kinematics.models import (
            build_sam,
            load_registry,
            resolve_model,
        )

        model_type = viz_cfg.sam_model_type
        if viz_cfg.sam.name is not None:
            # The registry entry pinned next to the checkpoint wins over the
            # generic config default; the two would otherwise drift apart.
            entry = load_registry().get(viz_cfg.sam.name) or {}
            model_type = entry.get("sam_model_type", model_type)
        sam_predictor_model = build_sam(
            resolve_model(viz_cfg.sam), model_type,
            device=resolve_device(config.device),
        )

    flow_mask = None
    if viz_cfg.flow_mask is not None:
        import cv2

        mask_img = cv2.imread(str(viz_cfg.flow_mask), cv2.IMREAD_GRAYSCALE)
        if mask_img is None:
            raise FileNotFoundError(viz_cfg.flow_mask)
        # Legacy flow masks are 0/255 grayscale; nonzero means in-flow.
        flow_mask = mask_img > 0

    frame_rate = sensor.frame_rate
    calibration = config.calibration.to_model(frame_rate)
    track_ids = dataset["track_id"].values if "track_id" in dataset else None
    if track_ids is None:
        raise RuntimeError(
            "kinematics artifact lacks track_id mapping; regenerate it "
            "(older artifact schema)"
        )
    sensor_by_id = {t.track_id: t for t in sensor}
    observed = dataset["observed"].values.astype(bool)
    metric_names = [str(v)[len("metric_"):] for v in dataset.data_vars
                    if str(v).startswith("metric_")]

    written: dict[str, list[Path]] = {}
    for metric in metric_names:
        style = viz_cfg.metrics.get(metric, MetricStyle())
        values_all = dataset[f"metric_{metric}"].values
        if not np.isfinite(values_all).any():
            logger.warning(
                "viz: metric %r has no finite values (0 windows, or all "
                "particles invalid) — skipping its render", metric,
            )
            continue
        clim = auto_clim(values_all, metric, style.clim)
        cmap = matplotlib.colormaps[style.cmap]
        metric_dir = out_dir / metric
        metric_dir.mkdir(exist_ok=True)
        window_t0 = dataset["window_t0"].values
        window_start = dataset["window_start_index"].values
        for w, (t0, i0) in enumerate(zip(window_t0, window_start, strict=True)):
            frame_index = int(round(t0 * frame_rate))
            frame_rgb = video.read(frame_index)
            valid = observed[:, int(i0)] & np.isfinite(values_all[:, w])
            positions = []
            values = []
            for p in np.flatnonzero(valid):
                track = sensor_by_id.get(int(track_ids[p]))
                if track is None:
                    continue
                at = np.flatnonzero(track.frames == frame_index)
                if at.size == 0:
                    continue
                positions.append(track.positions[at[0]])
                values.append(values_all[p, w])
            if not positions:
                continue
            predictor = None
            if sam_predictor_model is not None:
                from semantic_kinematics.viz.sam_overlay import make_predictor

                predictor = make_predictor(sam_predictor_model, frame_rgb)
            ctx = RenderContext(
                frame_index=frame_index,
                frame_rgb=frame_rgb,
                positions_xy=np.asarray(positions),
                values={metric: np.asarray(values)},
                metric=metric,
                cmap=cmap,
                clim=clim,
                calibration=calibration,
                flow_mask=flow_mask,
                sam_predictor=predictor,
                config=viz_cfg,
            )
            image = render_frame(frame_rgb, ctx, viz_cfg.renderers)
            ext = "png" if viz_cfg.image_format == "png" else "jpg"
            path = metric_dir / f"im_{metric}_{frame_index:06d}.{ext}"
            write_frame(image, path, viz_cfg.image_format, viz_cfg.jpeg_quality)
            written.setdefault(metric, []).append(path)
        if written.get(metric):
            fps = viz_cfg.output_framerate or max(1.0, frame_rate / 4)
            export_movie(written[metric],
                         out_dir / f"0_video_{metric}.mp4", fps)
    logger.info("viz: wrote %s",
                {m: len(p) for m, p in written.items()} or "nothing")


def run_pipeline(
    config: PipelineConfig,
    *,
    to: str = "viz",
    force: Iterable[str] = (),
    force_all: bool = False,
    verbose: bool = False,
) -> RunResult:
    """Run stages in order up to ``to``, reusing complete artifacts."""
    if to not in STAGE_ORDER:
        raise ValueError(f"unknown stage {to!r}; stages: {STAGE_ORDER}")
    force = set(force)
    unknown = force - set(STAGE_ORDER)
    if unknown:
        raise ValueError(f"unknown stage(s) in force: {sorted(unknown)}")

    store = ArtifactStore(config.artifacts_dir / config.name)
    setup_logging(verbose=verbose,
                  logfile=store.root / "run.log")
    _import_plugins(config)

    video = _video(config)
    keys = _keys(config, video.fingerprint)
    result = RunResult(keys=keys)

    # Force propagates downstream.
    forcing = False
    forced: set[str] = set()
    for stage in STAGE_ORDER:
        if force_all or stage in force:
            forcing = True
        if forcing:
            forced.add(stage)

    upto = STAGE_ORDER[:STAGE_ORDER.index(to) + 1]
    for stage in upto:
        key = keys[stage]
        directory = store.stage_dir(stage, key)
        result.dirs[stage] = directory
        if store.is_complete(stage, key) and stage not in forced:
            logger.info("%s: cache hit (%s)", stage, key)
            result.skipped.add(stage)
            continue
        manifest = {
            "config": config.model_dump(mode="json"),
            "video_fingerprint": video.fingerprint,
            "upstream": {s: keys[s] for s in
                         STAGE_ORDER[:STAGE_ORDER.index(stage)]},
            "io_schema": IO_SCHEMA,
        }
        store.begin(stage, key, manifest)
        logger.info("%s: running (%s)", stage, key)
        try:
            if stage == "detect":
                _run_detect(config, video, directory)
            elif stage == "track":
                _run_track(
                    config, video,
                    store.stage_dir("detect", keys["detect"]) /
                    "detections.parquet",
                    directory,
                )
            elif stage == "kinematics":
                _run_kinematics(
                    config,
                    store.stage_dir("track", keys["track"]) / "tracks.parquet",
                    directory,
                )
            elif stage == "viz":
                _run_viz(
                    config, video,
                    store.stage_dir("track", keys["track"]) / "tracks.parquet",
                    store.stage_dir("kinematics", keys["kinematics"]) /
                    "kinematics.nc",
                    directory,
                )
        except Exception as err:
            store.fail(stage, key, f"{err}\n{traceback.format_exc()}")
            raise
        store.complete(stage, key)
    video.close()
    return result
