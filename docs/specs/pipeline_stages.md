# Pipeline stages and artifacts

Four stages: `detect → track (calibration folded in) → kinematics → viz`.

## Caching

Each stage writes to `artifacts/<run-name>/<stage>/<key>/` where
`key = sha256(canonical_json({stage config, upstream keys, video
fingerprint, io_schema}))[:12]`. Any upstream parameter change re-keys
everything downstream. A stage directory counts as done only when its
`manifest.json` says `status: "complete"` — interrupted runs are recomputed,
never trusted. `semkin run -f <stage>` forces a stage and everything after
it; `semkin info <config>` shows keys and cache status without computing.

Manifests record: the full config echo, upstream keys, video fingerprint,
io_schema, timestamps, and (on failure) the traceback.

## Artifact schemas (io_schema = 1)

Consumers outside this repo (the lgr paper layer) rely on these staying
stable within a minor version; changes bump `IO_SCHEMA` in
`pipeline/io.py`, which re-keys all caches.

### `detect/<key>/detections.parquet`

Long table: `frame` (int32), `cx cy` (f64, sensor x/y), `x0 y0 x1 y1`
(f32, xyxy), `score` (f32), optional `mask_rle` (binary; uint32 run
lengths, row-major, zeros-first). Schema metadata (`semantic_kinematics`
key, JSON): `video_fingerprint`, `frame_shape`, `frame_rate`,
`frame_indices` (all processed frames — zero-detection frames survive).

### `track/<key>/tracks.parquet`

Long table: `track_id` (int64), `frame` (int64), `x_sensor y_sensor
x_world y_world` (f64). Metadata: `frame_rate`, `frame_range`. Sensor rows
are post-sensor-transforms (cull/merge); world rows are post-calibration
and post-world-transforms (smooth) — matching the legacy artifact.

### `kinematics/<key>/kinematics.nc`

xarray/netCDF. Dims: `particle, time, pair, window, row, col, axis`.
Variables: `positions` (particle,time,axis — world, NaN off-support),
`observed`, `F`, `valid_pair`, `dt`, `L` (velocity gradient `(F−I)/dt`),
`window_t0/window_t1/window_start_index/window_end_index`, one
`metric_<name>` (particle,window) per requested metric, and `track_id`
(particle) mapping rows back to tracks. Attrs: `io_schema`, package
version, `provenance` (config echo JSON), `metrics`.

### `viz/<key>/`

`<metric>/im_<metric>_<frame:06d>.{png|jpg}` plus `0_video_<metric>.mp4`.
Pure output — never an input to anything.
