r"""
Evaluate the trained model on genuinely labelled difficult condition test sets:
  - daytime
  - nighttime
  - blurry
  - different_angles

This script NEVER fabricates metrics for empty folders and NEVER assumes COCO 2017
contains verified day/night/blurry labels.

Usage (Windows PowerShell):
  python ml\evaluate_conditions.py --weights models\best.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.classes import CLASS_NAMES, DIFFICULT_CONDITIONS, IMAGE_EXTENSIONS


def count_labelled_images(images_dir: Path, labels_dir: Path) -> tuple[int, int]:
    """Return (image_count, total_ground_truth_instances) for real image+label pairs."""
    if not images_dir.exists() or not labels_dir.exists():
        return 0, 0
    matched = 0
    instances = 0
    for p in images_dir.iterdir():
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            lbl = labels_dir / f"{p.stem}.txt"
            if lbl.exists():
                matched += 1
                text = lbl.read_text(encoding="utf-8", errors="ignore").strip()
                if text:
                    instances += len([ln for ln in text.splitlines() if len(ln.split()) == 5])
    return matched, instances


def plot_conditions_comparison(results: List[dict], out_path: Path) -> bool:
    evaluated = [r for r in results if r["status"] == "evaluated"]
    if not evaluated:
        return False

    labels = [r["label"] for r in evaluated]
    x = np.arange(len(labels))
    width = 0.2

    precision = [r["metrics"]["precision"] for r in evaluated]
    recall = [r["metrics"]["recall"] for r in evaluated]
    map50 = [r["metrics"]["map50"] for r in evaluated]
    map5095 = [r["metrics"]["map50_95"] for r in evaluated]

    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    ax.bar(x - 1.5 * width, precision, width, label="Precision", color="#2563EB")
    ax.bar(x - 0.5 * width, recall, width, label="Recall", color="#0D9488")
    ax.bar(x + 0.5 * width, map50, width, label="mAP@50", color="#7C3AED")
    ax.bar(x + 1.5 * width, map5095, width, label="mAP@50-95", color="#EA580C")

    ax.set_ylabel("Score (0.0 – 1.0)", fontsize=11, fontweight="bold")
    ax.set_title("Model Performance Across Verified Difficult Conditions", fontsize=13, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate model on difficult condition subsets.")
    parser.add_argument("--weights", type=Path, default=PROJECT_ROOT / "models" / "best.pt")
    parser.add_argument(
        "--conditions-dir",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "difficult_conditions",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    out_dir = PROJECT_ROOT / "runs" / "conditions"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.weights.exists():
        print(f"ERROR: Trained weights not found at {args.weights}")
        print("Train your model first: python ml\\train.py")
        sys.exit(1)

    device = ("0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    model = YOLO(str(args.weights))

    results_list: List[dict] = []

    for cond in DIFFICULT_CONDITIONS:
        key = cond["key"]
        label = cond["label"]
        cond_dir = args.conditions_dir / key
        images_dir = cond_dir / "images"
        labels_dir = cond_dir / "labels"

        img_count, inst_count = count_labelled_images(images_dir, labels_dir)
        if img_count == 0:
            print(f"[{label}] SKIPPED — no genuinely labelled images found in {images_dir}")
            results_list.append({
                "key": key,
                "label": label,
                "description": cond["description"],
                "status": "not_evaluated",
                "reason": f"Add labelled images and matching YOLO .txt files to datasets/difficult_conditions/{key}/",
                "images_count": 0,
                "instances_count": 0,
                "metrics": None,
            })
            continue

        print(f"\n[{label}] Evaluating on {img_count} genuinely labelled images ({inst_count} objects)...")
        temp_yaml = out_dir / f"{key}_data.yaml"
        yaml_cfg: Dict = {
            "path": str(cond_dir.resolve()),
            "train": "images",
            "val": "images",
            "nc": len(CLASS_NAMES),
            "names": {i: name for i, name in enumerate(CLASS_NAMES)},
        }
        with temp_yaml.open("w", encoding="utf-8") as f:
            yaml.safe_dump(yaml_cfg, f, sort_keys=False)

        val_res = model.val(
            data=str(temp_yaml),
            split="val",
            imgsz=args.imgsz,
            batch=args.batch,
            device=device,
            project=str(out_dir),
            name=f"eval_{key}",
            exist_ok=True,
            plots=False,
            verbose=False,
        )
        box = val_res.box
        metrics = {
            "precision": round(float(box.mp), 4),
            "recall": round(float(box.mr), 4),
            "map50": round(float(box.map50), 4),
            "map50_95": round(float(box.map), 4),
        }
        print(
            f"  -> Precision: {metrics['precision']:.4f} | Recall: {metrics['recall']:.4f} | "
            f"mAP@50: {metrics['map50']:.4f} | mAP@50-95: {metrics['map50_95']:.4f}"
        )
        results_list.append({
            "key": key,
            "label": label,
            "description": cond["description"],
            "status": "evaluated",
            "reason": None,
            "images_count": img_count,
            "instances_count": inst_count,
            "metrics": metrics,
        })

    chart_path = out_dir / "conditions_comparison.png"
    has_chart = plot_conditions_comparison(results_list, chart_path)

    payload = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "weights_path": str(args.weights),
        "conditions": results_list,
        "comparison_chart": "/api/eval/conditions-chart" if has_chart else None,
        "evaluated_count": sum(1 for r in results_list if r["status"] == "evaluated"),
        "total_conditions": len(results_list),
    }

    json_path = out_dir / "conditions_metrics.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved difficult conditions report to: {json_path}")
    if has_chart:
        print(f"Saved comparison chart to: {chart_path}")


if __name__ == "__main__":
    main()
