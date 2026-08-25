# Model zoo

Fine-tuned detector weights are hosted as GitHub Release assets under the
`models-v1` tag and fetched on demand into the local cache
(`platformdirs.user_cache_dir("semantic_kinematics")`, override with
`SEMKIN_CACHE_DIR`). The registry of record is
`src/semantic_kinematics/models/registry.json`.

| Name | Architecture | Domain | Epochs | Size |
|---|---|---|---|---|
| `maskrcnn_pond_debris` | Mask R-CNN ResNet50-FPN | field pond debris (TurtlePonds 2024-04-10, 35 mm lens) | 150 | 175 MB |
| `maskrcnn_lab_debris` | Mask R-CNN ResNet50-FPN | lab debris (SplitFlow experiment) | 100 | 175 MB |
| `maskrcnn_sheep_flow` | Mask R-CNN ResNet50-FPN | sheep herds (aerial) | 100 | 175 MB |
| `sam_vit_h` | SAM ViT-H | stock upstream checkpoint (Meta CDN, never vendored) | — | 2.45 GB |

## State-dict verification log

Only state_dicts are distributed. The original full-pickle `.pth` files are
kept as a private archive and were verified equivalent before being dropped
from the distribution story:

<!-- TODO(P1): record verify_state_dicts.py results here per model:
     date, torch/torchvision versions, num_classes read from the state_dict,
     box atol, mask IoU, and the SHA256 pinned into registry.json. -->

- `maskrcnn_pond_debris`: pending
- `maskrcnn_lab_debris`: pending
- `maskrcnn_sheep_flow`: pending
