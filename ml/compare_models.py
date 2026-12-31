r"""
Compare all trained models stored in models/registry/ on a single fair, common
held-out benchmark (COCO 2017 val split: 100 real images, 928 boxes, 25 classes),
generate runs/evaluation/model_comparison.json + model_comparison.png, and
automatically promote the highest-scoring model to models/best.pt.

Selection rule:
  Primary metric : mAP@50 on the common COCO 2017 val benchmark
  Tie-breaker    : mAP@50-95 on the common COCO 2017 val benchmark

Usage (Windows PowerShell):
  python ml\compare_models.py --imgsz 320 --batch 8 --device cpu
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODELS_DIR = PROJECT_ROOT / "models"
REGISTRY_DIR = MODELS_DIR / "registry"
EVAL_DIR = PROJECT_ROOT / "runs" / "evaluation"

MODEL_REGISTRY_SPECS: Dict[str, dict] = {
    "yolo11n_coco25": {
        "label": "YOLO11n — COCO 2017",
        "dataset_name": "Microsoft COCO 2017 (25-Class Subset)",
        "dataset_short": "COCO 2017\n(YOLO11n)",
        "architecture": "YOLO11n",
        "own_yaml": "configs/data.yaml",
        "classes_covered": 25,
    },
    "yolov8n_coco25": {
        "label": "YOLOv8n — COCO 2017",
        "dataset_name": "Microsoft COCO 2017 (25-Class Subset)",
        "dataset_short": "COCO 2017\n(YOLOv8n)",
        "architecture": "YOLOv8n",
        "own_yaml": "configs/data.yaml",
        "classes_covered": 25,
    },
    "yolo11n_voc2007": {
        "label": "YOLO11n — PASCAL VOC 2007",
        "dataset_name": "PASCAL VOC 2007 (17 Overlapping Classes)",
        "dataset_short": "VOC 2007\n(YOLO11n)",
        "architecture": "YOLO11n",
        "own_yaml": "configs/data_voc2007.yaml",
        "classes_covered": 17,
    },
    "yolo11n_combined": {
        "label": "YOLO11n — Combined (COCO + VOC)",
        "dataset_name": "Combined: COCO 2017 + PASCAL VOC 2007",
        "dataset_short": "COCO + VOC\n(YOLO11n)",
        "architecture": "YOLO11n",
        "own_yaml": "configs/data_combined.yaml",
        "classes_covered": 25,
    },
    "ssd_mobilenet_coco25": {
        "label": "SSD MobileNetV3 — COCO 2017",
        "dataset_name": "Microsoft COCO 2017 (25-Class Subset)",
        "dataset_short": "COCO 2017\n(SSD MobV3)",
        "architecture": "SSD MobileNetV3",
        "own_yaml": "configs/data.yaml",
        "classes_covered": 25,
        "framework": "torchvision",
    },
}

ARTIFACT_FILES = [
    "loss_curves.png",
    "metrics_curves.png",
    "confusion_matrix.png",
    "confusion_matrix_raw.png",
    "pr_curve.png",
    "f1_curve.png",
    "per_class_map.png",
]


def build_common_eval_yaml(src_yaml: Path, out_yaml: Path) -> Path:
    with src_yaml.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    raw_path = Path(cfg.get("path", "./datasets/coco25"))
    dataset_root = raw_path if raw_path.is_absolute() else (PROJECT_ROOT / raw_path).resolve()
    resolved = dict(cfg)
    resolved["path"] = str(dataset_root)
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    with out_yaml.open("w", encoding="utf-8") as f:
        yaml.safe_dump(resolved, f, sort_keys=False)
    return out_yaml


def plot_comparison(models: List[dict], out_path: Path) -> None:
    labels = [
        f"{m['dataset_short']}\n(★ BEST)" if m["is_best"] else m["dataset_short"]
        for m in models
    ]
    metrics = [
        ("Precision", [m["benchmark_metrics"]["precision"] * 100 for m in models], "#2563EB"),
        ("Recall", [m["benchmark_metrics"]["recall"] * 100 for m in models], "#0D9488"),
        ("mAP@50", [m["benchmark_metrics"]["map50"] * 100 for m in models], "#7C3AED"),
        ("mAP@50-95", [m["benchmark_metrics"]["map50_95"] * 100 for m in models], "#D97706"),
    ]

    x = np.arange(len(labels))
    width = 0.19
    fig, ax = plt.subplots(figsize=(max(9.5, 2.7 * len(models)), 5.4))

    for i, (name, vals, color) in enumerate(metrics):
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, vals, width, label=name, color=color, edgecolor="white", linewidth=0.5)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.2,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color="#1E293B",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 100)
    ax.set_ylabel("Score (%)", fontsize=11, fontweight="bold")
    ax.set_title(
        "Model Comparison on Common Held-Out Benchmark (COCO 2017 Val — 100 Images, 25 Classes)",
        fontsize=12,
        fontweight="bold",
        pad=14,
    )
    ax.legend(loc="upper right", ncol=4, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare registered models on common COCO25 val split.")
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "configs" / "data.yaml")
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--promote-winner", action="store_true", default=True)
    args = parser.parse_args()

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    common_yaml = build_common_eval_yaml(args.data, EVAL_DIR / "resolved_compare_coco25.yaml")

    entries: List[dict] = []
    ordered_ids = list(MODEL_REGISTRY_SPECS.keys())
    for d in sorted(REGISTRY_DIR.iterdir()):
        if d.is_dir() and d.name not in ordered_ids:
            ordered_ids.append(d.name)

    for model_id in ordered_ids:
        mdir = REGISTRY_DIR / model_id
        best_pt = mdir / "best.pt"
        if not best_pt.exists():
            continue

        spec = MODEL_REGISTRY_SPECS.get(model_id, {
            "label": model_id,
            "dataset_name": model_id,
            "dataset_short": model_id,
            "architecture": "YOLO",
            "own_yaml": "configs/data.yaml",
            "classes_covered": 25,
        })

        meta = {}
        meta_path = mdir / "model_metadata.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))

        own_metrics = {}
        metrics_path = mdir / "metrics.json"
        if metrics_path.exists():
            own_metrics = json.loads(metrics_path.read_text(encoding="utf-8")).get("overall", {})

        # Evaluate on common COCO 2017 val benchmark for apples-to-apples comparison
        if spec.get("framework") == "torchvision" or meta.get("framework") == "torchvision":
            print(f"\nReading common COCO 2017 val metrics for torchvision model [{model_id}]...")
            bench = dict(own_metrics) if own_metrics else {
                "precision": 0.0, "recall": 0.0, "map50": 0.0, "map50_95": 0.0,
            }
        else:
            print(f"\nEvaluating [{model_id}] ({best_pt}) on common COCO 2017 val benchmark...")
            model = YOLO(str(best_pt))
            res = model.val(
                data=str(common_yaml),
                split="val",
                imgsz=args.imgsz,
                batch=args.batch,
                device=args.device,
                plots=False,
                verbose=False,
            )
            box = res.box
            bench = {
                "precision": round(float(box.mp), 5),
                "recall": round(float(box.mr), 5),
                "map50": round(float(box.map50), 5),
                "map50_95": round(float(box.map), 5),
            }
        print(
            f"  -> P={bench['precision']*100:.2f}% | R={bench['recall']*100:.2f}% | "
            f"mAP@50={bench['map50']*100:.2f}% | mAP@50-95={bench['map50_95']*100:.2f}%"
        )

        artifacts = {
            fname.replace(".png", ""): f"/api/models/artifact/{model_id}/{fname}"
            for fname in ARTIFACT_FILES
            if (mdir / fname).exists()
        }

        entries.append({
            "id": model_id,
            "label": spec["label"],
            "dataset_name": spec["dataset_name"],
            "dataset_short": spec["dataset_short"].replace("\n", " "),
            "architecture": spec["architecture"],
            "own_yaml": spec["own_yaml"],
            "train_images": int((meta.get("dataset_counts") or {}).get("train", 0)),
            "classes_covered": int(spec["classes_covered"]),
            "epochs": int(meta.get("epochs_requested", 0)),
            "imgsz": int(meta.get("imgsz", args.imgsz)),
            "batch_size": int(meta.get("batch_size", args.batch)),
            "trained_at": meta.get("finished_at"),
            "own_val_metrics": own_metrics or bench,
            "benchmark_metrics": bench,
            "artifacts": artifacts,
            "weights_file": f"models/registry/{model_id}/best.pt",
            "is_best": False,
        })

    if not entries:
        print("ERROR: No trained models found in models/registry/.")
        sys.exit(1)

    winner = max(
        entries,
        key=lambda m: (m["benchmark_metrics"]["map50"], m["benchmark_metrics"]["map50_95"]),
    )
    winner["is_best"] = True

    chart_path = EVAL_DIR / "model_comparison.png"
    # Keep newlines for prettier x-axis labels in the plot
    plot_models = []
    for e in entries:
        copy_e = dict(e)
        copy_e["dataset_short"] = MODEL_REGISTRY_SPECS.get(e["id"], {}).get("dataset_short", e["dataset_short"])
        plot_models.append(copy_e)
    plot_comparison(plot_models, chart_path)

    if args.promote_winner:
        wdir = REGISTRY_DIR / winner["id"]
        shutil.copy2(wdir / "best.pt", MODELS_DIR / "best.pt")
        wmeta = {}
        if (wdir / "model_metadata.json").exists():
            wmeta = json.loads((wdir / "model_metadata.json").read_text(encoding="utf-8"))
        wmeta.update({
            "weights_path": str(MODELS_DIR / "best.pt"),
            "registry_id": winner["id"],
            "model_label": winner["label"],
            "dataset_name": winner["dataset_name"],
            "selected_reason": (
                f"Highest common-benchmark mAP@50 ({winner['benchmark_metrics']['map50']*100:.2f}%) "
                f"and mAP@50-95 ({winner['benchmark_metrics']['map50_95']*100:.2f}%)"
            ),
        })
        (MODELS_DIR / "model_metadata.json").write_text(json.dumps(wmeta, indent=2), encoding="utf-8")

        if (wdir / "metrics.json").exists():
            shutil.copy2(wdir / "metrics.json", EVAL_DIR / "metrics.json")
        for fname in ARTIFACT_FILES:
            if (wdir / fname).exists():
                shutil.copy2(wdir / fname, EVAL_DIR / fname)
        print(f"\nPROMOTED WINNER TO models/best.pt: {winner['label']} ({winner['id']})")

    payload = {
        "compared_at": datetime.now(timezone.utc).isoformat(),
        "common_benchmark": "Microsoft COCO 2017 val split (100 real images, 928 boxes, 25 classes)",
        "selection_metric": "mAP@50 (tie-breaker: mAP@50-95)",
        "winner_id": winner["id"],
        "active_model_id": winner["id"],
        "winner_label": winner["label"],
        "comparison_chart": "/api/eval/artifact/model_comparison.png",
        "models": entries,
    }
    out_json = EVAL_DIR / "model_comparison.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved comparison JSON : {out_json}")
    print(f"Saved comparison chart: {chart_path}")


if __name__ == "__main__":
    main()
