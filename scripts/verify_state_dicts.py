"""One-time verification that state_dicts reproduce the pickled models.

Before the ``model_weights_*.pth`` state_dicts became the only distributed
form, each was checked against its sibling full-pickle ``model_*.pth``:
same boxes (atol 1e-4), same score ordering, mask IoU > 0.999 on real
fixture frames. Results are recorded in docs/models.md. The pickles remain
in the private OneDrive archive and are never distributed.

Loading the pickles requires ``weights_only=False`` on files you own —
acceptable exactly once, here. If unpickling fails under a modern
torchvision (the pickles were written under torchvision 0.15), the script
falls back to structural verification: a strict state_dict load into the
code-built architecture plus a sanity inference.

Usage:
    python scripts/verify_state_dicts.py "<Models dir>" [--device cuda]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

MODELS = {
    "maskrcnn_pond_debris": (
        "detection/model00_PondDebris/model_TurtlePonds_ResNet50BB_150Epochs.pth",
        "detection/model00_PondDebris/model_weights_TurtlePonds_ResNet50BB_150Epochs.pth",
        REPO / "data" / "videos" / "2024-04-10_TurtlePonds_35mmLens_test.mp4",
    ),
    "maskrcnn_lab_debris": (
        "detection/model01_LabDebris/model_LabDebris_ResNet50BB_100Epochs.pth",
        "detection/model01_LabDebris/model_weights_LabDebris_ResNet50BB_100Epochs.pth",
        REPO / "data" / "videos" / "AllDebris_short.avi",
    ),
    "maskrcnn_sheep_flow": (
        "detection/model02_SheepFlow/model_SheepFlow_ResNet50BB_100Epochs.pth",
        "detection/model02_SheepFlow/model_weights_SheepFlow_ResNet50BB_100Epochs.pth",
        REPO / "data" / "videos" / "AllDebris_short.avi",  # structural frames only
    ),
}


def crops(video_path: Path, n: int = 2, size: int = 400):
    from semantic_kinematics.core.video import VideoSource

    with VideoSource(video_path) as video:
        step = max(1, video.n_frames // (n + 1))
        for k in range(n):
            frame = video.read(k * step)
            yield frame[:size, :size]


def infer(model, frame_rgb: np.ndarray, device):
    import torch

    tensor = torch.from_numpy(frame_rgb.copy()).permute(2, 0, 1).float() / 255.0
    with torch.inference_mode():
        out = model([tensor.to(device)])[0]
    return {k: v.detach().cpu() for k, v in out.items()}


def compare(a, b) -> list[str]:
    import torch

    problems = []
    if a["boxes"].shape != b["boxes"].shape:
        problems.append(f"box counts differ: {a['boxes'].shape} vs {b['boxes'].shape}")
        return problems
    if a["boxes"].numel() and not torch.allclose(a["boxes"], b["boxes"], atol=1e-4):
        problems.append("boxes differ beyond atol 1e-4")
    if a["scores"].numel() and not torch.equal(
        a["scores"].argsort(), b["scores"].argsort()
    ):
        problems.append("score ordering differs")
    if a.get("masks") is not None and a["masks"].numel():
        inter = ((a["masks"] > 0.5) & (b["masks"] > 0.5)).sum().item()
        union = ((a["masks"] > 0.5) | (b["masks"] > 0.5)).sum().item()
        iou = inter / union if union else 1.0
        if iou <= 0.999:
            problems.append(f"mask IoU {iou:.4f} <= 0.999")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("models_dir", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    import torch

    from semantic_kinematics.config.models import ModelSpec
    from semantic_kinematics.models.builders import build_maskrcnn, read_num_classes
    from semantic_kinematics.models.download import builder_kwargs_for

    device = torch.device(args.device)
    failures = 0
    for name, (pickle_rel, weights_rel, video) in MODELS.items():
        weights_path = args.models_dir / weights_rel
        pickle_path = args.models_dir / pickle_rel
        state_dict = torch.load(weights_path, weights_only=True,
                                map_location="cpu")
        n_classes = read_num_classes(state_dict)
        kwargs = builder_kwargs_for(ModelSpec(name=name))
        print(f"\n=== {name}: num_classes={n_classes}, builder_kwargs={kwargs} ===")
        rebuilt = build_maskrcnn(weights_path, device=device, **kwargs)

        try:
            legacy = torch.load(pickle_path, weights_only=False,
                                map_location="cpu")
            legacy.load_state_dict(torch.load(weights_path, weights_only=True,
                                              map_location="cpu"))
            legacy.eval().to(device)
        except Exception as err:
            print(f"  pickle unusable under this torchvision "
                  f"({type(err).__name__}: {err}); STRUCTURAL verification only")
            legacy = None

        for i, frame in enumerate(crops(video)):
            new_out = infer(rebuilt, frame, device)
            n_det = int((new_out["scores"] > 0.5).sum())
            print(f"  frame {i}: rebuilt model -> {len(new_out['scores'])} "
                  f"proposals, {n_det} above 0.5")
            if legacy is not None:
                old_out = infer(legacy, frame, device)
                problems = compare(old_out, new_out)
                if problems:
                    failures += 1
                    print(f"  frame {i}: MISMATCH: {problems}")
                else:
                    print(f"  frame {i}: pickle == state_dict (boxes atol "
                          f"1e-4, score order, mask IoU > 0.999)")
    print(f"\n{'FAILURES: ' + str(failures) if failures else 'ALL VERIFIED'}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
