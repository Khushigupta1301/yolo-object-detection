r"""
Export trained models in models/registry/ to lightweight ONNX format for
zero-PyTorch cloud deployment (e.g., Render Free Tier — 512 MB RAM).

Exports:
- All Ultralytics YOLO models (YOLO11n, YOLOv8n) -> best.onnx (imgsz=320)
- Attempts SSDLite320 MobileNetV3-Large export (falls back cleanly if ONNX
  export rejects dynamic NMS ops)
- Copies the active winning model's best.onnx to models/best.onnx

Usage (Windows PowerShell):
  python ml\export_onnx.py
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODELS_DIR = PROJECT_ROOT / "models"
REGISTRY_DIR = MODELS_DIR / "registry"
IMG_SIZE = 320


def export_yolo_model(pt_path: Path, out_onnx: Path, imgsz: int = IMG_SIZE) -> bool:
    from ultralytics import YOLO

    print(f"\nExporting YOLO model: {pt_path}")
    model = YOLO(str(pt_path))
    exported = Path(model.export(format="onnx", imgsz=imgsz, opset=17, simplify=False, dynamic=False))
    if exported.resolve() != out_onnx.resolve():
        shutil.move(str(exported), str(out_onnx))
    size_mb = out_onnx.stat().st_size / (1024 * 1024)
    print(f"  -> Saved {out_onnx} ({size_mb:.2f} MB)")
    return True


def export_ssd_model(pt_path: Path, out_onnx: Path, imgsz: int = IMG_SIZE) -> bool:
    """Attempt TorchScript-free ONNX export of torchvision SSDLite320 MobileNetV3-Large."""
    import torch
    import torch.nn as nn
    from torchvision.models.detection import ssdlite320_mobilenet_v3_large

    from ml.classes import CLASS_NAMES

    print(f"\nAttempting ONNX export for SSD MobileNetV3: {pt_path}")
    ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    n_ssd = len(CLASS_NAMES) + 1
    ssd = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
    new_list = nn.ModuleList()
    for block in ssd.head.classification_head.module_list:
        old_conv: nn.Conv2d = block[1]
        num_anchors = old_conv.out_channels // 91
        new_conv = nn.Conv2d(
            old_conv.in_channels,
            num_anchors * n_ssd,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=(old_conv.bias is not None),
        )
        new_list.append(nn.Sequential(block[0], new_conv))
    ssd.head.classification_head.module_list = new_list
    ssd.head.classification_head.num_classes = n_ssd
    ssd.head.classification_head.num_columns = n_ssd
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    ssd.load_state_dict(state)
    ssd.eval()

    # Export raw backbone+head? torchvision detection models return list[dict]
    # and handle variable-length NMS; use a wrapper returning (boxes, scores, labels).
    class SSDWrapper(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, x: torch.Tensor):
            out = self.inner([x[0]])[0]
            return out["boxes"], out["scores"], out["labels"]

    wrapper = SSDWrapper(ssd)
    dummy = torch.randn(1, 3, imgsz, imgsz)
    try:
        torch.onnx.export(
            wrapper,
            dummy,
            str(out_onnx),
            opset_version=17,
            input_names=["images"],
            output_names=["boxes", "scores", "labels"],
            dynamo=False,
        )
        size_mb = out_onnx.stat().st_size / (1024 * 1024)
        print(f"  -> Saved {out_onnx} ({size_mb:.2f} MB)")
        return True
    except Exception as exc:
        print(f"  -> SSD ONNX export skipped (expected for torchvision dynamic NMS): {exc}")
        if out_onnx.exists():
            out_onnx.unlink(missing_ok=True)
        return False


def main() -> None:
    if not REGISTRY_DIR.exists():
        print("ERROR: models/registry/ not found.")
        sys.exit(1)

    results = {}
    for mdir in sorted(REGISTRY_DIR.iterdir()):
        if not mdir.is_dir():
            continue
        best_pt = mdir / "best.pt"
        if not best_pt.exists():
            continue
        out_onnx = mdir / "best.onnx"
        meta = {}
        meta_path = mdir / "model_metadata.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))

        is_ssd = meta.get("framework") == "torchvision" or "ssd" in mdir.name.lower()
        if is_ssd:
            ok = export_ssd_model(best_pt, out_onnx)
        else:
            ok = export_yolo_model(best_pt, out_onnx, imgsz=int(meta.get("imgsz", IMG_SIZE)))
        results[mdir.name] = ok

    # Promote active model's best.onnx to models/best.onnx
    active_id = "yolo11n_coco25"
    active_meta = MODELS_DIR / "model_metadata.json"
    if active_meta.exists():
        try:
            active_id = json.loads(active_meta.read_text(encoding="utf-8")).get("registry_id") or active_id
        except Exception:
            pass

    winner_onnx = REGISTRY_DIR / active_id / "best.onnx"
    if not winner_onnx.exists():
        winner_onnx = REGISTRY_DIR / "yolo11n_coco25" / "best.onnx"

    if winner_onnx.exists():
        shutil.copy2(winner_onnx, MODELS_DIR / "best.onnx")
        print(f"\nCopied active model ONNX to: {MODELS_DIR / 'best.onnx'}")

    print("\nExport summary:")
    for name, ok in results.items():
        print(f"  {name:<26}: {'OK' if ok else 'SKIPPED'}")


if __name__ == "__main__":
    main()
