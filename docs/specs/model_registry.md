# Model registry

`src/semantic_kinematics/models/registry.json` (ships in the wheel) is the
record of every distributable checkpoint: URL, SHA256, architecture,
num_classes, provenance. Weights are never committed to git.

## Hosting

Fine-tuned detectors: GitHub Release assets under the dedicated pre-release
tag `models-v1` (per-file limit 2 GB; URLs never churn with code releases —
retrained weights get `models-v2` and new registry entries, old URLs stay
valid). The stock SAM ViT-H checkpoint is never vendored: the registry
pins Meta's CDN URL and its SHA256.

## Cache

`platformdirs.user_cache_dir("semantic_kinematics")` — outside OneDrive on
Windows — override with `SEMKIN_CACHE_DIR`. Downloads stream to `.part`,
verify SHA256, rename atomically; `SEMKIN_OFFLINE=1` errors instead of
fetching. `semkin models list|fetch|verify|import`; `import` is the bridge
for locally held weights (still verified against the pin) and the landing
step for freshly trained ones.

## State_dicts only

The original training runs saved full-pickle models alongside state_dicts.
Pickles are a security and portability liability (arbitrary code on load,
refused by torch >= 2.6 defaults, pinned to the training-era torchvision
class layout) — only state_dicts are distributed. Architectures rebuild
from code: `models/builders.py` detects the torchvision variant from the
state_dict keys (the paper models are `maskrcnn_resnet50_fpn_v2` — found
by this detection, not assumed) and loads with `weights_only=True`. The
one-time pickle-equivalence check is `scripts/verify_state_dicts.py`;
results live in [../models.md](../models.md).
