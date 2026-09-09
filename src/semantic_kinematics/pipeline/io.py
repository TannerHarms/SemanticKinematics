"""Artifact serialization: parquet for detections and tracks, netCDF for kinematics.

Long-format parquet suits the ragged data (no NaN padding, columnar,
readable by pandas/polars for analysis); xarray/netCDF suits the dense
kinematics arrays with labeled dims. Raw video frames appear in no artifact
— rendering re-reads the source file, guarded by its fingerprint. All
serialization routes through this one module so a future format migration
touches one file (bump ``IO_SCHEMA`` when shapes or names change: it is
hashed into every stage key, so old caches invalidate themselves).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from semantic_kinematics.core.detections import (
    DetectionSet,
    FrameDetections,
    InstanceMasks,
)
from semantic_kinematics.core.tracks import Track, TrackSet

__all__ = [
    "IO_SCHEMA",
    "load_detections",
    "load_kinematics",
    "load_tracks",
    "save_detections",
    "save_kinematics",
    "save_tracks",
]

IO_SCHEMA = 1


def _meta(**fields: Any) -> dict[bytes, bytes]:
    return {b"semantic_kinematics": json.dumps(fields, default=str).encode()}


def _read_meta(table: pa.Table) -> dict[str, Any]:
    raw = (table.schema.metadata or {}).get(b"semantic_kinematics")
    if raw is None:
        raise ValueError("parquet file lacks semantic_kinematics metadata")
    return json.loads(raw)


def save_detections(detections: DetectionSet, path: Path) -> None:
    frames: list[int] = []
    cx: list[float] = []
    cy: list[float] = []
    boxes: list[np.ndarray] = []
    scores: list[float] = []
    rle: list[bytes | None] = []
    have_masks = any(f.masks is not None for f in detections)
    for frame in detections:
        for i in range(len(frame)):
            frames.append(frame.frame_index)
            cx.append(float(frame.centroids_xy[i, 0]))
            cy.append(float(frame.centroids_xy[i, 1]))
            boxes.append(np.asarray(frame.bboxes_xyxy[i], dtype=np.float32))
            scores.append(float(frame.scores[i]))
            if have_masks:
                rle.append(
                    frame.masks.rle[i].astype(np.uint32).tobytes()
                    if frame.masks is not None else None
                )
    box_arr = (np.stack(boxes) if boxes
               else np.empty((0, 4), dtype=np.float32))
    columns: dict[str, pa.Array] = {
        "frame": pa.array(frames, pa.int32()),
        "cx": pa.array(cx, pa.float64()),
        "cy": pa.array(cy, pa.float64()),
        "x0": pa.array(box_arr[:, 0]),
        "y0": pa.array(box_arr[:, 1]),
        "x1": pa.array(box_arr[:, 2]),
        "y1": pa.array(box_arr[:, 3]),
        "score": pa.array(scores, pa.float32()),
    }
    if have_masks:
        columns["mask_rle"] = pa.array(rle, pa.binary())
    table = pa.table(columns).replace_schema_metadata(_meta(
        io_schema=IO_SCHEMA,
        video_fingerprint=detections.video_fingerprint,
        frame_shape=list(detections.frame_shape),
        frame_rate=detections.frame_rate,
        # Frames with zero detections must survive the long format.
        frame_indices=[f.frame_index for f in detections],
    ))
    pq.write_table(table, path)


def load_detections(path: Path) -> DetectionSet:
    table = pq.read_table(path)
    meta = _read_meta(table)
    data = {name: table[name].to_numpy(zero_copy_only=False)
            for name in table.column_names}
    frame_shape = (int(meta["frame_shape"][0]), int(meta["frame_shape"][1]))
    have_masks = "mask_rle" in data
    frames: list[FrameDetections] = []
    for index in meta["frame_indices"]:
        sel = data["frame"] == index
        n = int(sel.sum())
        masks = None
        if have_masks and n:
            raw = data["mask_rle"][sel]
            # A file where only some frames carry masks stores NULL rows for
            # the rest; such frames round-trip as mask-less.
            if all(b is not None for b in raw):
                runs = [np.frombuffer(b, dtype=np.uint32) for b in raw]
                masks = InstanceMasks(shape=frame_shape, rle=tuple(runs))
        frames.append(FrameDetections(
            frame_index=int(index),
            centroids_xy=np.column_stack([data["cx"][sel], data["cy"][sel]])
            if n else np.empty((0, 2)),
            bboxes_xyxy=np.column_stack(
                [data["x0"][sel], data["y0"][sel], data["x1"][sel], data["y1"][sel]]
            ).astype(np.float32) if n else np.empty((0, 4), dtype=np.float32),
            scores=data["score"][sel].astype(np.float32)
            if n else np.empty(0, dtype=np.float32),
            masks=masks,
        ))
    return DetectionSet(
        frames=tuple(frames),
        video_fingerprint=meta["video_fingerprint"],
        frame_shape=frame_shape,
        frame_rate=float(meta["frame_rate"]),
    )


def save_tracks(sensor: TrackSet, world: TrackSet, path: Path) -> None:
    if len(sensor) != len(world):
        raise ValueError(
            f"sensor/world track counts differ: {len(sensor)} vs {len(world)}"
        )
    ids: list[int] = []
    frames: list[int] = []
    xs: list[np.ndarray] = []
    ws: list[np.ndarray] = []
    obs: list[np.ndarray] = []
    for ts, tw in zip(sensor, world, strict=True):
        if ts.track_id != tw.track_id or len(ts) != len(tw):
            raise ValueError(
                f"track {ts.track_id}/{tw.track_id}: sensor and world sets "
                f"are not aligned"
            )
        ids.extend([ts.track_id] * len(ts))
        frames.extend(ts.frames.tolist())
        xs.append(ts.positions)
        ws.append(tw.positions)
        obs.append(ts.observed_mask)
    sensor_pos = np.vstack(xs) if xs else np.empty((0, 2))
    world_pos = np.vstack(ws) if ws else np.empty((0, 2))
    observed = np.concatenate(obs) if obs else np.empty(0, dtype=bool)
    # ``observed`` is written unconditionally but read defensively (see
    # load_tracks): it is an additive column, so artifacts written before it
    # existed still load. That is deliberate — IO_SCHEMA is hashed into
    # *every* stage key, so bumping it would invalidate the cached detection
    # stage as well, and re-detecting this dataset costs 15 hours.
    table = pa.table({
        "track_id": pa.array(ids, pa.int64()),
        "frame": pa.array(frames, pa.int64()),
        "x_sensor": pa.array(sensor_pos[:, 0]),
        "y_sensor": pa.array(sensor_pos[:, 1]),
        "x_world": pa.array(world_pos[:, 0]),
        "y_world": pa.array(world_pos[:, 1]),
        "observed": pa.array(observed, pa.bool_()),
    }).replace_schema_metadata(_meta(
        io_schema=IO_SCHEMA,
        frame_rate=sensor.frame_rate,
        frame_range=list(sensor.frame_range),
    ))
    pq.write_table(table, path)


def load_tracks(path: Path) -> tuple[TrackSet, TrackSet]:
    """Returns ``(sensor, world)`` track sets, aligned by id and order."""
    table = pq.read_table(path)
    meta = _read_meta(table)
    ids = table["track_id"].to_numpy()
    frames = table["frame"].to_numpy()
    columns = {name: table[name].to_numpy() for name in
               ("x_sensor", "y_sensor", "x_world", "y_world")}
    # Additive column: artifacts written before per-sample provenance
    # existed carry no "observed", and load as wholly observed.
    all_observed = (table["observed"].to_numpy().astype(bool)
                    if "observed" in table.column_names else None)
    sensor_tracks: list[Track] = []
    world_tracks: list[Track] = []
    # Preserve first-appearance order.
    _, first = np.unique(ids, return_index=True)
    for track_id in ids[np.sort(first)]:
        sel = ids == track_id
        f = frames[sel]
        order = np.argsort(f)
        observed = None
        if all_observed is not None:
            mask = all_observed[sel][order]
            observed = None if mask.all() else mask
        sensor_tracks.append(Track(
            track_id=int(track_id), frames=f[order].astype(np.int64),
            positions=np.column_stack(
                [columns["x_sensor"][sel][order], columns["y_sensor"][sel][order]]
            ),
            observed=observed,
        ))
        world_tracks.append(Track(
            track_id=int(track_id), frames=f[order].astype(np.int64),
            positions=np.column_stack(
                [columns["x_world"][sel][order], columns["y_world"][sel][order]]
            ),
            observed=observed,
        ))
    frame_rate = float(meta["frame_rate"])
    frame_range = (int(meta["frame_range"][0]), int(meta["frame_range"][1]))
    return (
        TrackSet(tracks=tuple(sensor_tracks), space="sensor",
                 frame_rate=frame_rate, frame_range=frame_range),
        TrackSet(tracks=tuple(world_tracks), space="world",
                 frame_rate=frame_rate, frame_range=frame_range),
    )


def save_kinematics(result, path: Path, *, provenance: dict[str, Any]) -> None:
    """Write a KinematicsResult to netCDF with provenance in the attrs."""
    import xarray as xr

    import semantic_kinematics

    trajectory = result.trajectory
    data_vars: dict[str, Any] = {
        "positions": (("particle", "time", "axis"), trajectory.positions),
        "observed": (("particle", "time"), trajectory.observed_mask.astype(np.int8)),
        "F": (("particle", "pair", "row", "col"), result.deformation.F),
        "valid_pair": (("particle", "pair"),
                       result.deformation.valid.astype(np.int8)),
        "dt": (("pair",), result.deformation.dt),
        "L": (("particle", "pair", "row", "col"), result.velocity_gradient),
        "window_t0": (("window",), result.window_times[:, 0]),
        "window_t1": (("window",), result.window_times[:, 1]),
        "window_start_index": (
            ("window",),
            np.array([w[0] for w in result.windows], dtype=np.int64),
        ),
        "window_end_index": (
            ("window",),
            np.array([w[1] for w in result.windows], dtype=np.int64),
        ),
    }
    for name, values in result.metrics.items():
        data_vars[f"metric_{name}"] = (("particle", "window"), values)
    track_ids = trajectory.metadata.get("track_ids")
    if track_ids is not None:
        data_vars["track_id"] = (("particle",),
                                 np.asarray(track_ids, dtype=np.int64))
    dataset = xr.Dataset(
        data_vars,
        coords={"time": ("time", trajectory.times)},
        attrs={
            "io_schema": IO_SCHEMA,
            "semantic_kinematics_version": semantic_kinematics.__version__,
            "provenance": json.dumps(provenance, default=str),
            "metrics": json.dumps(sorted(result.metrics)),
        },
    )
    dataset.to_netcdf(path)


def load_kinematics(path: Path):
    """The kinematics artifact as an xarray Dataset (lazy where possible)."""
    import xarray as xr

    return xr.load_dataset(path)
