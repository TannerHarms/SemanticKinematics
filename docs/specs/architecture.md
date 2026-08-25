# Architecture

## Coordinate contract

All public positions are `(x, y)` float64. Sensor space: `x = column`,
`y = row`, origin top-left, +y down, pixels. World space: whatever the
calibration homography produces; `calibration.world_y_up` (default true)
flips the world y-axis once so standard vorticity signs agree with physical
rotation (set false for parity with pre-2026 runs). Array indexing
`(row, col)` exists only inside detection and rendering internals; the one
flip happens in `core/geometry.py` helpers where centroids are computed.
Bounding boxes are always `xyxy` in sensor pixels.

## Data model (`core/`)

- `FrameDetections` / `DetectionSet` — per-frame centroids, boxes, scores,
  optional per-instance RLE masks (`InstanceMasks`, ~30-line numpy codec).
  Artifacts never embed video frames; the `DetectionSet` carries the video's
  content fingerprint instead.
- `Track` / `TrackSet` — ragged, identity-preserving trajectories with a
  `space` tag (`sensor` | `world`). The dense array form LGR wants is
  produced by the kinematics adapter, not stored.
- `CalibrationModel` — the single sensor→world implementation (the legacy
  code had four copies). Preserves the legacy operation order exactly.
- `VideoSource` — streaming frame access; `pairs()` keeps exactly two
  frames in memory; `fingerprint` identifies file + range for caching.

## Extension points

Every stage follows the lgr registry idiom (class decorator, `name` and
`config_model` classvars, `get_*`/`registered_*`):

| Stage | ABC | Registry | Built-ins |
|---|---|---|---|
| detect | `Detector` | `register_detector` | `tiled_maskrcnn`, `blob` |
| track | `Tracker` | `register_tracker` | `simple_correlation` |
| track post | `TrackTransform` (has `space`) | `register_transform` | `cull`, `merge`, `smooth` |
| kinematics | `WindowMetric` | `register_window_metric` | `vort ftle lavd dra ftq tism` |
| render | `FrameRenderer` | `register_renderer` | `darken dots field_overlay sam_masks` |

A scheme's `params` config section is validated against its own
`config_model` at build time, so third-party schemes (loaded via the
`plugins:` config list) get exactly the validation built-ins get.

## The lgr boundary (`kinematics/`)

lgr supplies trajectories (`TrajectoryData`), kNN neighbors, per-pair
deformation fitting (`fit_deformation` / `fit_library_deformation`), and
the regression-kernel ABC. SemanticKinematics owns the windowed metric
accumulation (`WindowMetric` registry) because lgr's array-first
`compute_lcs_metrics` currently implements only FTLE/Cauchy-Green — the
seam is deliberately narrow (`kinematics/metrics.py`) so metrics can be
upstreamed into lgr later by deletion. `LegacyRadialGaussianRegression`
reproduces the paper kernel's squared weights bit-identically (lgr's
Gaussian kernel deliberately switched to unsquared weights).

## Legacy parity flags

Fixed legacy bugs stay reproducible behind flags, all default-off:
`legacy_peak_arithmetic`, `legacy_no_seed`, `legacy_grayscale` (tracker),
`legacy_fit_window` (merge), `legacy_vorticity_sign` (kinematics),
`world_y_up: false` (calibration). The shipped example config turns on the
coordinate/sign parity flags only; the tracker bug flags stay off there
and exist for strict 2024 reproductions.

Two legacy behaviors were fixed *without* flags, deliberately:

- Cross-tile mask union kept stale "ghost" entries for absorbed instances,
  feeding duplicate detections to the tracker; the port emits only
  surviving instances. Anyone diffing against legacy detection artifacts
  must dedupe the legacy info against its final label image.
- The merge transform measures candidate gaps in true frames rather than
  observed-time-axis index steps; identical on dense data, more physical
  when intermediate frames are absent from every track.
