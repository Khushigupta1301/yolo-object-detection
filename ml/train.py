r"""
Train a YOLOv8 or YOLO11 object detector on the real 25-class COCO dataset.

Usage examples (Windows PowerShell):
  # Train YOLO11n (recommended beginner default)
  python ml\train.py --model yolo11n.pt --epochs 50 --imgsz 640 --batch 16

  # Train YOLOv8n
  python ml\train.py --model yolov8n.pt --epochs 50 --imgsz 640 --batch 16

  # Smaller CPU test run (just to verify the pipeline works end-to-end)
  python ml\train.py --model yolo11n.pt --epochs 3 --imgsz 416 --batch 4 --device cpu

When training finishes successfully:
- Best weights are copied to: models/best.pt
- Training metadata is saved to: models/model_metadata.json
- You should then run: python ml\evaluate.py
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.classes import CLASS_NAMES, IMAGE_EXTENSIONS


def count_images(directory: Path) -> int:
    if not directory.exists():
        return 0
    return sum(1 for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def create_resolved_yaml(src_yaml: Path, out_yaml: Path) -> tuple[Path, int, int, int]:
    """Create a YAML file with absolute paths so Ultralytics works from any directory."""
    with src_yaml.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_path = Path(cfg.get("path", "./datasets/coco25"))
    dataset_root = raw_path if raw_path.is_absolute() else (PROJECT_ROOT / raw_path).resolve()

    train_imgs = count_images(dataset_root / cfg["train"])
    val_imgs = count_images(dataset_root / cfg["val"])
    test_imgs = count_images(dataset_root / cfg["test"]) if cfg.get("test") else 0

    resolved = dict(cfg)
    resolved["path"] = str(dataset_root)

    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    with out_yaml.open("w", encoding="utf-8") as f:
        yaml.safe_dump(resolved, f, sort_keys=False)

    return out_yaml, train_imgs, val_imgs, test_imgs


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLOv8/YOLO11 on custom 25-class dataset.")
    parser.add_argument(
        "--model",
        type=str,
        default="yolo11n.pt",
        help="Base checkpoint: yolo11n.pt, yolo11s.pt, yolov8n.pt, yolov8s.pt, etc.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "configs" / "data.yaml",
        help="Path to dataset YAML config.",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (lower to 4 or 8 if low RAM/VRAM).")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience.")
    parser.add_argument("--workers", type=int, default=2, help="DataLoader workers (2 is safest on Windows).")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Training device: 'auto', '0' (first NVIDIA GPU), or 'cpu'.",
    )
    parser.add_argument("--name", type=str, default="coco25_yolo", help="Run folder name under runs/detect/.")
    parser.add_argument("--lr0", type=float, default=0.01, help="Initial learning rate.")
    args = parser.parse_args()

    if not args.data.exists():
        print(f"ERROR: data.yaml not found at {args.data}")
        sys.exit(1)

    runs_dir = PROJECT_ROOT / "runs" / "detect"
    resolved_yaml, train_count, val_count, test_count = create_resolved_yaml(
        args.data, runs_dir / "resolved_data.yaml"
    )

    if train_count == 0 or val_count == 0:
        print("\nERROR: Cannot start training because real dataset images are missing!")
        print(f"  Train images found : {train_count}")
        print(f"  Val images found   : {val_count}")
        print("\nPlease place your real 25-class COCO 2017 YOLO dataset in datasets/coco25/")
        print("and run validation first:")
        print(r"  python ml\validate_dataset.py --data configs\data.yaml")
        sys.exit(1)

    if args.device == "auto":
        device = "0" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    print("=" * 70)
    print("Multi-Class Object Detection Training")
    print("=" * 70)
    print(f"Base model   : {args.model}")
    print(f"Device       : {device} (CUDA available: {torch.cuda.is_available()})")
    print(f"Dataset YAML : {resolved_yaml}")
    print(f"Train images : {train_count:,} | Val images: {val_count:,} | Test images: {test_count:,}")
    print(f"Epochs       : {args.epochs} | Image size: {args.imgsz} | Batch: {args.batch}")
    print(f"Classes      : {len(CLASS_NAMES)}")
    print("=" * 70)

    if device == "cpu" and args.epochs >= 20 and train_count > 1000:
        print(
            "\nNOTE: You are training on CPU with a large dataset. This can take many hours.\n"
            "Tip: Consider training on Google Colab (free T4 GPU) or using a smaller --imgsz/--epochs.\n"
        )

    started_at = datetime.now(timezone.utc).isoformat()
    model = YOLO(args.model)

    results = model.train(
        data=str(resolved_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        workers=args.workers,
        device=device,
        project=str(runs_dir),
        name=args.name,
        exist_ok=True,
        lr0=args.lr0,
        plots=True,
        save=True,
        verbose=True,
    )

    save_dir = Path(results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    target_best = models_dir / "best.pt"

    if best_pt.exists():
        shutil.copy2(best_pt, target_best)
        print(f"\nCopied best checkpoint to: {target_best}")
    else:
        print(f"\nWARNING: Expected best.pt not found at {best_pt}")

    finished_at = datetime.now(timezone.utc).isoformat()

    # Extract final real validation metrics reported by Ultralytics
    final_metrics = {}
    if hasattr(results, "results_dict") and isinstance(results.results_dict, dict):
        for k, v in results.results_dict.items():
            try:
                final_metrics[k] = round(float(v), 5)
            except (TypeError, ValueError):
                pass

    metadata = {
        "is_custom_trained": True,
        "base_model": args.model,
        "architecture": "YOLO11" if "11" in args.model else "YOLOv8" if "v8" in args.model else "YOLO",
        "weights_path": str(target_best),
        "run_dir": str(save_dir),
        "num_classes": len(CLASS_NAMES),
        "class_names": CLASS_NAMES,
        "epochs_requested": args.epochs,
        "imgsz": args.imgsz,
        "batch_size": args.batch,
        "learning_rate": args.lr0,
        "device_used": device,
        "dataset_counts": {
            "train": train_count,
            "val": val_count,
            "test": test_count,
        },
        "started_at": started_at,
        "finished_at": finished_at,
        "final_val_metrics": final_metrics,
    }
    meta_path = models_dir / "model_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved model metadata to: {meta_path}")

    print("\nTraining complete! Next step: run evaluation and generate all dashboard graphs:")
    print(rf"  python ml\evaluate.py --weights models\best.pt --run-dir {save_dir}")


if __name__ == "__main__":
    main()
