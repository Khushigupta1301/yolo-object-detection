r"""
Evaluate the trained YOLOv8/YOLO11 model and generate real Matplotlib charts.

Outputs saved to runs/evaluation/:
  - metrics.json              (real Precision, Recall, mAP@50, mAP@50-95, per-class AP)
  - loss_curves.png           (real training & validation box/cls/dfl loss curves)
  - metrics_curves.png        (real P/R/mAP curves over epochs)
  - per_class_map.png         (real per-class mAP@50 horizontal bar chart)
  - confusion_matrix.png      (copied from Ultralytics validation output)
  - pr_curve.png              (copied from Ultralytics validation PR curve output)

Usage (Windows PowerShell):
  python ml\evaluate.py --weights models\best.pt --split val
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import yaml
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.classes import CLASS_NAMES, IMAGE_EXTENSIONS


def find_latest_results_csv(preferred_run_dir: Optional[Path]) -> Optional[Path]:
    if preferred_run_dir and (preferred_run_dir / "results.csv").exists():
        return preferred_run_dir / "results.csv"

    meta_path = PROJECT_ROOT / "models" / "model_metadata.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            run_dir = Path(meta.get("run_dir", ""))
            if (run_dir / "results.csv").exists():
                return run_dir / "results.csv"
        except Exception:
            pass

    detect_dir = PROJECT_ROOT / "runs" / "detect"
    if detect_dir.exists():
        candidates = sorted(
            detect_dir.rglob("results.csv"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            return candidates[0]
    return None


def plot_training_history(results_csv: Path, eval_dir: Path) -> tuple[list, bool, bool]:
    """Generate Matplotlib loss & metric curves from real Ultralytics results.csv."""
    df = pd.read_csv(results_csv)
    df.columns = [c.strip() for c in df.columns]
    epochs = df["epoch"].tolist() if "epoch" in df.columns else list(range(1, len(df) + 1))

    # 1. Training & Validation Loss Curves
    loss_pairs = [
        ("train/box_loss", "val/box_loss", "Box Loss (Localization)"),
        ("train/cls_loss", "val/cls_loss", "Classification Loss"),
        ("train/dfl_loss", "val/dfl_loss", "DFL Loss (Distribution Focal)"),
    ]
    has_loss = False
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (tr_col, va_col, title) in zip(axes, loss_pairs):
        if tr_col in df.columns:
            ax.plot(epochs, df[tr_col], label="Train", color="#2563EB", linewidth=2)
            has_loss = True
        if va_col in df.columns:
            ax.plot(epochs, df[va_col], label="Validation", color="#EA580C", linewidth=2, linestyle="--")
            has_loss = True
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend()
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    if has_loss:
        fig.suptitle("Training vs Validation Loss Curves", fontsize=13, fontweight="bold", y=1.02)
        fig.tight_layout()
        fig.savefig(eval_dir / "loss_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Precision, Recall, mAP@50, mAP@50-95 over epochs
    metric_cols = [
        ("metrics/precision(B)", "Precision", "#2563EB"),
        ("metrics/recall(B)", "Recall", "#0D9488"),
        ("metrics/mAP50(B)", "mAP@50", "#7C3AED"),
        ("metrics/mAP50-95(B)", "mAP@50-95", "#DC2626"),
    ]
    has_metrics = False
    fig2, ax2 = plt.subplots(figsize=(10, 5))
    for col, label, color in metric_cols:
        if col in df.columns:
            ax2.plot(epochs, df[col], label=label, color=color, linewidth=2.2)
            has_metrics = True
    if has_metrics:
        ax2.set_title("Validation Metrics Across Training Epochs", fontsize=13, fontweight="bold", pad=12)
        ax2.set_xlabel("Epoch", fontsize=11)
        ax2.set_ylabel("Score (0.0 – 1.0)", fontsize=11)
        ax2.set_ylim(0, 1.02)
        ax2.grid(True, linestyle="--", alpha=0.35)
        ax2.legend(loc="lower right", frameon=True)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        fig2.tight_layout()
        fig2.savefig(eval_dir / "metrics_curves.png", dpi=150)
    plt.close(fig2)

    # Return JSON-friendly epoch history for interactive charts if desired
    history_rows = []
    for _, row in df.iterrows():
        item = {"epoch": int(row["epoch"]) if "epoch" in df.columns else 0}
        for key in [
            "train/box_loss", "train/cls_loss", "train/dfl_loss",
            "val/box_loss", "val/cls_loss", "val/dfl_loss",
            "metrics/precision(B)", "metrics/recall(B)",
            "metrics/mAP50(B)", "metrics/mAP50-95(B)",
        ]:
            if key in df.columns:
                try:
                    item[key] = round(float(row[key]), 5)
                except (TypeError, ValueError):
                    pass
        history_rows.append(item)

    return history_rows, has_loss, has_metrics


def plot_per_class_map(per_class: list[dict], out_path: Path) -> bool:
    if not per_class:
        return False
    sorted_cls = sorted(per_class, key=lambda x: x["map50"])
    names = [x["name"] for x in sorted_cls]
    vals50 = [x["map50"] for x in sorted_cls]
    vals5095 = [x["map50_95"] for x in sorted_cls]

    fig, ax = plt.subplots(figsize=(10.5, 8.2))
    y = range(len(names))
    ax.barh(y, vals50, color="#2563EB", alpha=0.88, label="mAP@50")
    ax.barh(y, vals5095, color="#0D9488", alpha=0.92, label="mAP@50-95")
    ax.set_yticks(list(y))
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Average Precision Score", fontsize=11, fontweight="bold")
    ax.set_title("Per-Class Detection Performance (Real Evaluation)", fontsize=13, fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for idx, v in enumerate(vals50):
        ax.text(v + 0.012, idx, f"{v:.3f}", va="center", fontsize=8, color="#1E293B")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def copy_first_existing(src_dir: Path, candidates: list[str], dst: Path) -> bool:
    for filename in candidates:
        p = src_dir / filename
        if p.exists():
            shutil.copy2(p, dst)
            return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained YOLOv8/YOLO11 model.")
    parser.add_argument("--weights", type=Path, default=PROJECT_ROOT / "models" / "best.pt")
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "configs" / "data.yaml")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--run-dir", type=Path, default=None, help="Training run folder containing results.csv.")
    args = parser.parse_args()

    if not args.weights.exists():
        print(f"ERROR: Trained model weights not found at {args.weights}")
        print("Train the model first using:")
        print(r"  python ml\train.py --model yolo11n.pt --epochs 50")
        sys.exit(1)

    with args.data.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_path = Path(cfg.get("path", "./datasets/coco25"))
    dataset_root = raw_path if raw_path.is_absolute() else (PROJECT_ROOT / raw_path).resolve()
    split_dir = dataset_root / cfg[args.split]
    split_count = (
        sum(1 for p in split_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if split_dir.exists()
        else 0
    )
    if split_count == 0:
        print(f"ERROR: No real images found in {split_dir}")
        sys.exit(1)

    eval_dir = PROJECT_ROOT / "runs" / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    resolved_yaml = eval_dir / "resolved_eval_data.yaml"
    resolved_cfg = dict(cfg)
    resolved_cfg["path"] = str(dataset_root)
    with resolved_yaml.open("w", encoding="utf-8") as f:
        yaml.safe_dump(resolved_cfg, f, sort_keys=False)

    device = ("0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

    print(f"Evaluating {args.weights} on '{args.split}' split ({split_count:,} real images) using {device}...")
    model = YOLO(str(args.weights))
    val_results = model.val(
        data=str(resolved_yaml),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=str(eval_dir),
        name="ultralytics_val",
        exist_ok=True,
        plots=True,
        verbose=True,
    )

    val_save_dir = Path(val_results.save_dir)
    box = val_results.box

    precision = round(float(box.mp), 5)
    recall = round(float(box.mr), 5)
    map50 = round(float(box.map50), 5)
    map50_95 = round(float(box.map), 5)

    per_class = []
    if hasattr(box, "ap_class_index") and box.ap_class_index is not None:
        for i, cls_idx in enumerate(box.ap_class_index):
            cid = int(cls_idx)
            cname = CLASS_NAMES[cid] if 0 <= cid < len(CLASS_NAMES) else f"class_{cid}"
            p_c = float(box.p[i]) if i < len(box.p) else 0.0
            r_c = float(box.r[i]) if i < len(box.r) else 0.0
            ap50_c = float(box.ap50[i]) if i < len(box.ap50) else 0.0
            ap_c = float(box.ap[i]) if i < len(box.ap) else 0.0
            per_class.append({
                "class_id": cid,
                "name": cname,
                "precision": round(p_c, 4),
                "recall": round(r_c, 4),
                "map50": round(ap50_c, 4),
                "map50_95": round(ap_c, 4),
            })

    # Copy real Ultralytics plots (supports both YOLOv8 and YOLO11 naming)
    has_cm = copy_first_existing(
        val_save_dir,
        ["confusion_matrix_normalized.png", "confusion_matrix.png"],
        eval_dir / "confusion_matrix.png",
    )
    copy_first_existing(
        val_save_dir,
        ["confusion_matrix.png"],
        eval_dir / "confusion_matrix_raw.png",
    )
    has_pr = copy_first_existing(
        val_save_dir,
        ["BoxPR_curve.png", "PR_curve.png"],
        eval_dir / "pr_curve.png",
    )
    copy_first_existing(
        val_save_dir,
        ["BoxF1_curve.png", "F1_curve.png"],
        eval_dir / "f1_curve.png",
    )

    has_per_class = plot_per_class_map(per_class, eval_dir / "per_class_map.png")

    results_csv = find_latest_results_csv(args.run_dir)
    history_rows, has_loss, has_metrics_curve = [], False, False
    if results_csv:
        print(f"Generating loss and metric curves from: {results_csv}")
        history_rows, has_loss, has_metrics_curve = plot_training_history(results_csv, eval_dir)

    metrics_payload = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "weights_path": str(args.weights),
        "split": args.split,
        "images_evaluated": split_count,
        "device_used": device,
        "overall": {
            "precision": precision,
            "recall": recall,
            "map50": map50,
            "map50_95": map50_95,
        },
        "per_class": per_class,
        "history": history_rows,
        "artifacts": {
            "loss_curves": "/api/eval/artifact/loss_curves.png" if has_loss else None,
            "metrics_curves": "/api/eval/artifact/metrics_curves.png" if has_metrics_curve else None,
            "per_class_map": "/api/eval/artifact/per_class_map.png" if has_per_class else None,
            "confusion_matrix": "/api/eval/artifact/confusion_matrix.png" if has_cm else None,
            "pr_curve": "/api/eval/artifact/pr_curve.png" if has_pr else None,
        },
    }

    metrics_path = eval_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print("\n" + "=" * 60)
    print("REAL EVALUATION RESULTS")
    print("=" * 60)
    print(f"Precision  : {precision:.4f} ({precision * 100:.2f}%)")
    print(f"Recall     : {recall:.4f} ({recall * 100:.2f}%)")
    print(f"mAP@50     : {map50:.4f} ({map50 * 100:.2f}%)")
    print(f"mAP@50-95  : {map50_95:.4f} ({map50_95 * 100:.2f}%)")
    print(f"Saved JSON : {metrics_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
