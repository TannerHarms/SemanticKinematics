# Testing policy

## Tiers

- **Fast (plain `pytest`, per-PR)**: unit tests over pure logic (tiling,
  stitching, correlation arithmetic, merge, smoothing, calibration, config,
  RLE codec, artifact store, downloader) plus the synthetic end-to-end
  pipeline. Runs in seconds, needs no models and no network.
- **Slow (`--runslow` or `SEMKIN_SLOW_TESTS=1`)**: real Mask R-CNN
  inference on the committed fixture clips. Weekly CI cron + manual
  dispatch, never per-PR.
- **Model-gated (`@pytest.mark.requires_model("<name>")`)**: auto-skips
  unless the checkpoint is already cached; tests never download implicitly
  (`SEMKIN_FETCH_IN_TESTS=1` overrides deliberately).

## The synthetic fixture (`tests/synthetic.py`)

Programmed Gaussian blobs written to an MJPG AVI: `grid_positions` +
`rigid_rotation`/`uniform_translation` give motion with closed-form
velocity gradients, so the full detect→track→kinematics chain is checked
against physics (rigid rotation at ω ⇒ vorticity 2ω; the e2e test requires
the median within 5%). Two properties are load-bearing:

- background noise is on by default — a black background makes
  `TM_CCORR_NORMED` spike on compression noise;
- the tracker's `search_added_pix` must stay under the blob spacing —
  identical Gaussians are indistinguishable to template matching, so a
  window reaching a neighbor produces plausible-but-wrong associations.
  (Real footage has distinct debris; the constraint is documented in the
  e2e test config.)

## Oracles and goldens

No legacy environment is ever stood up (the old requirements cannot run
the old code). Instead: micro-goldens captured by executing legacy pure
functions during porting (tiling fuzzed byte-identical over 4608 shape
combos; the legacy kernel bit-identical), physics-sanity tests on
closed-form flows, and lgr's legacy DataFrame path as a parity oracle for
the windowed metrics (`tests/test_metrics_parity.py`).

## Hygiene

`tests/test_repo_hygiene.py` fails on any tracked file over 12 MB, any
committed notebook output, and any weights/media outside their designated
homes — the guard against the sibling repo's 461 MB `.git`.
