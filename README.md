# SemanticKinematics

Video to flow physics: detect objects in video with a fine-tuned Mask R-CNN,
track them across frames, calibrate pixel coordinates to the world, and measure
Lagrangian flow features (vorticity, FTLE, LAVD, and more) from the tracked
group using [Lagrangian Gradient Regression (LGR)](https://github.com/TannerHarms/Lagrangian-Gradient-Regression).

This is the software behind Harms, Brunton & McKeon,
*Estimating Dynamic Flow Features in Groups of Tracked Objects*
(Physica D, 2026; [arXiv:2408.16190](https://arxiv.org/abs/2408.16190)).

```text
video ──> detect (tiled Mask R-CNN) ──> track (cross-correlation) ──> calibrate
      ──> kinematics (LGR: velocity gradients + Lagrangian metrics) ──> render
```

The pipeline is config-driven (one YAML file per experiment), every stage is
individually runnable and cached, and detection/tracking schemes are pluggable
registries — a custom detector is ~10 lines of code.

## Status

Under active modernization from the original research code. Interfaces may
shift until v0.1.0 is tagged.

## Installation

Python >= 3.10. Install torch first so you control the CUDA/CPU choice:

```bash
# CUDA (pick the index matching your driver) ...
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
# ... or CPU-only
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

pip install semantic-kinematics    # (not yet on PyPI; for now: pip install -e . from a clone)
pip install "semantic-kinematics[sam]"   # optional: SAM-based render overlays
```

The `lgr` dependency installs from GitHub automatically (it is not on PyPI).

## Quickstart

```bash
semkin models fetch maskrcnn_lab_debris
semkin run configs/examples/alldebris_short.yaml
```

<!-- TODO(P7): model zoo table generated from the registry; artifact layout;
     cache locations (SEMKIN_CACHE_DIR); development setup; full docs. -->

## Testing

```bash
pytest              # fast suite
pytest --runslow    # adds model-inference and render tests (needs cached models)
```

## Citation

See [CITATION.cff](CITATION.cff).

## License

MIT — see [LICENSE](LICENSE).
