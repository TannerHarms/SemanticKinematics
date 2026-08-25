# Model zoo

Fine-tuned detector weights are hosted as GitHub Release assets under the
`models-v1` tag and fetched on demand into the local cache
(`platformdirs.user_cache_dir("semantic_kinematics")`, override with
`SEMKIN_CACHE_DIR`). The registry of record is
`src/semantic_kinematics/models/registry.json`.

| Name | Architecture | Domain | Epochs | Size |
|---|---|---|---|---|
| `maskrcnn_pond_debris` | Mask R-CNN ResNet50-FPN v2 | field pond debris (TurtlePonds 2024-04-10, 35 mm lens) | 150 | 175 MB |
| `maskrcnn_lab_debris` | Mask R-CNN ResNet50-FPN v2 | lab debris (SplitFlow experiment) | 100 | 175 MB |
| `maskrcnn_sheep_flow` | Mask R-CNN ResNet50-FPN v2 | sheep herds (aerial) | 100 | 175 MB |
| `sam_vit_h` | SAM ViT-H | stock upstream checkpoint (Meta CDN, never vendored) | — | 2.45 GB |

The v2 architecture and the non-default inference settings in each entry's
`builder_kwargs` (min_size 256, rpn_score_thresh 0.75, rpn_nms_thresh 0.8,
max_size/detections_per_img per model) were **detected from the original
models, not assumed** — the builder reads the variant from the state_dict
keys and the registry pins the rest.

## State-dict verification log

Only state_dicts are distributed. The original full-pickle `.pth` files are
kept as a private archive and were verified equivalent before being dropped
from the distribution story:

Run 2026-08-24, torch 2.13.0+cu126, torchvision 0.28 (CUDA, RTX 3050 Ti),
`scripts/verify_state_dicts.py` on two real fixture frames per model.
Verdict for all three: **pickle == state_dict rebuild** — boxes within atol
1e-4, identical score ordering, mask IoU > 0.999. Two findings came out of
this run and are now encoded in the registry:

1. The models are `maskrcnn_resnet50_fpn_v2` (BatchNorm FPN, conv-FC box
   head), not the v1 default — the builder detects the variant from the
   state_dict keys.
2. Training used non-default inference settings, extracted from the pickles
   and pinned as each entry's `builder_kwargs`:
   rpn_score_thresh 0.75, rpn_nms_thresh 0.8, min_size 256 for all;
   max_size 1920 / detections_per_img 1000 (PondDebris, SheepFlow);
   max_size 1024 / detections_per_img 1500 (LabDebris).

- `maskrcnn_pond_debris` (150 ep): verified; sha256 `1e26b53a…74cc8ae`
- `maskrcnn_lab_debris` (100 ep): verified; sha256 `7b43562f…8a47759`
- `maskrcnn_sheep_flow` (100 ep): verified; sha256 `af5d19ea…6e9a995c`

The full-pickle `model_*.pth` files stay in the private OneDrive archive
and are never distributed.
