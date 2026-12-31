r"""
Validate a real YOLO-format 25-class dataset before training.

Checks:
- train / val / test image and label directories
- Matching image <-> label filenames
- Valid YOLO label syntax: <class_id> <xc> <yc> <w> <h>
- class_id in [0, 24]
- Normalized coordinates in [0.0, 1.0] with w > 0 and h > 0
- Real per-class instance counts and Matplotlib distribution chart

Usage (Windows PowerShell):
  python ml\validate_dataset.py --data configs\data.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.classes import CLASS_NAMES, IMAGE_EXTENSIONS


def resolve_dataset_root(data_cfg: dict, data_yaml: Path) -> Path:
    raw_path = Path(data_cfg.get("path", "."))
    if raw_path.is_absolute():
        return raw_path
    # Prefer resolving relative to project root first, then yaml directory
    candidate_root = (PROJECT_ROOT / raw_path).resolve()
    if candidate_root.exists():
        return candidate_root
    return (data_yaml.parent / raw_path).resolve()


def infer_labels_dir(images_dir: Path) -> Path:
    """Follow Ultralytics convention: replace last 'images' path segment with 'labels'."""
    parts = list(images_dir.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() == "images":
            parts[i] = "labels"
            return Path(*parts)
    return images_dir.parent / "labels"


def validate_split(split_name: str, images_dir: Path, num_classes: int) -> dict:
    labels_dir = infer_labels_dir(images_dir)
    result = {
        "split": split_name,
        "images_dir": str(images_dir),
        "labels_dir": str(labels_dir),
        "images_count": 0,
        "labels_count": 0,
        "missing_labels": 0,
        "empty_labels": 0,
        "orphan_labels": 0,
        "invalid_lines": 0,
        "instances_count": 0,
        "class_counts": {name: 0 for name in CLASS_NAMES},
        "sample_errors": [],
    }

    if not images_dir.exists():
        result["sample_errors"].append(f"Directory does not exist: {images_dir}")
        return result

    image_files = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    image_stems = {p.stem for p in image_files}
    result["images_count"] = len(image_files)

    label_files = sorted(p for p in labels_dir.glob("*.txt")) if labels_dir.exists() else []
    label_stems = {p.stem for p in label_files}
    result["labels_count"] = len(label_files)
    result["orphan_labels"] = len(label_stems - image_stems)

    cls_counter: Counter = Counter()

    for img_path in image_files:
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            result["missing_labels"] += 1
            if len(result["sample_errors"]) < 10:
                result["sample_errors"].append(f"Missing label for image: {img_path.name}")
            continue

        content = lbl_path.read_text(encoding="utf-8", errors="ignore").strip()
        if not content:
            result["empty_labels"] += 1
            continue

        for line_no, line in enumerate(content.splitlines(), start=1):
            parts = line.strip().split()
            if len(parts) != 5:
                result["invalid_lines"] += 1
                if len(result["sample_errors"]) < 10:
                    result["sample_errors"].append(
                        f"{lbl_path.name}:{line_no} expected 5 values, got {len(parts)}"
                    )
                continue
            try:
                cls_id = int(float(parts[0]))
                if float(parts[0]) != cls_id:
                    raise ValueError("Non-integer class ID")
                xc, yc, bw, bh = map(float, parts[1:])
            except ValueError:
                result["invalid_lines"] += 1
                if len(result["sample_errors"]) < 10:
                    result["sample_errors"].append(f"{lbl_path.name}:{line_no} non-numeric value")
                continue

            if not (0 <= cls_id < num_classes):
                result["invalid_lines"] += 1
                if len(result["sample_errors"]) < 10:
                    result["sample_errors"].append(
                        f"{lbl_path.name}:{line_no} class_id {cls_id} out of range [0, {num_classes - 1}]"
                    )
                continue

            if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                result["invalid_lines"] += 1
                if len(result["sample_errors"]) < 10:
                    result["sample_errors"].append(
                        f"{lbl_path.name}:{line_no} box coordinates out of [0, 1] bounds"
                    )
                continue

            result["instances_count"] += 1
            cls_counter[CLASS_NAMES[cls_id]] += 1

    for name in CLASS_NAMES:
        result["class_counts"][name] = cls_counter.get(name, 0)

    return result


def plot_class_distribution(splits: List[dict], out_path: Path) -> None:
    """Create a real Matplotlib stacked horizontal bar chart of class instances."""
    totals = [
        sum(s["class_counts"].get(name, 0) for s in splits) for name in CLASS_NAMES
    ]
    if sum(totals) == 0:
        return

    order = sorted(range(len(CLASS_NAMES)), key=lambda i: totals[i])
    ordered_names = [CLASS_NAMES[i] for i in order]

    fig, ax = plt.subplots(figsize=(11, 8.5))
    colors = {"train": "#2563EB", "val": "#0D9488", "test": "#F59E0B"}
    left = [0] * len(ordered_names)

    for split in splits:
        vals = [split["class_counts"].get(name, 0) for name in ordered_names]
        ax.barh(
            ordered_names,
            vals,
            left=left,
            label=f"{split['split'].upper()} ({split['instances_count']:,} boxes)",
            color=colors.get(split["split"], "#64748B"),
            edgecolor="white",
            linewidth=0.4,
        )
        left = [l + v for l, v in zip(left, vals)]

    for i, total in enumerate(left):
        ax.text(total + max(left) * 0.01, i, f"{total:,}", va="center", fontsize=8, color="#334155")

    ax.set_xlabel("Number of Ground-Truth Bounding Boxes", fontsize=11, fontweight="bold")
    ax.set_title("25-Class Dataset Distribution (Real Annotations)", fontsize=13, fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the real 25-class YOLO dataset.")
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "configs" / "data.yaml",
        help="Path to data.yaml",
    )
    args = parser.parse_args()

    if not args.data.exists():
        print(f"ERROR: data.yaml not found at {args.data}")
        sys.exit(1)

    with args.data.open("r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    num_classes = int(data_cfg.get("nc", 25))
    if num_classes != 25:
        print(f"ERROR: Expected nc=25 in data.yaml, found nc={num_classes}")
        sys.exit(1)

    dataset_root = resolve_dataset_root(data_cfg, args.data)
    print(f"Validating dataset root: {dataset_root}\n")

    splits_out: List[dict] = []
    total_images = 0
    total_invalid = 0

    for split_key in ["train", "val", "test"]:
        rel = data_cfg.get(split_key)
        if not rel:
            continue
        img_dir = (dataset_root / rel).resolve()
        info = validate_split(split_key, img_dir, num_classes)
        splits_out.append(info)
        total_images += info["images_count"]
        total_invalid += info["invalid_lines"]

        print(f"[{split_key.upper()}]")
        print(f"  Images dir     : {info['images_dir']}")
        print(f"  Images found   : {info['images_count']:,}")
        print(f"  Label files    : {info['labels_count']:,}")
        print(f"  Bounding boxes : {info['instances_count']:,}")
        print(f"  Missing labels : {info['missing_labels']}")
        print(f"  Empty labels   : {info['empty_labels']}")
        print(f"  Orphan labels  : {info['orphan_labels']}")
        print(f"  Invalid lines  : {info['invalid_lines']}")
        if info["sample_errors"]:
            print("  Sample issues:")
            for err in info["sample_errors"][:5]:
                print(f"    - {err}")
        print()

    eval_dir = PROJECT_ROOT / "runs" / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "validated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_root": str(dataset_root),
        "num_classes": num_classes,
        "total_images": total_images,
        "total_invalid_lines": total_invalid,
        "is_ready_for_training": bool(
            splits_out
            and splits_out[0]["images_count"] > 0
            and splits_out[1]["images_count"] > 0
            and total_invalid == 0
        ),
        "splits": splits_out,
    }
    report_path = eval_dir / "dataset_validation.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    chart_path = eval_dir / "class_distribution.png"
    if total_images > 0:
        plot_class_distribution(splits_out, chart_path)
        print(f"Saved class distribution chart: {chart_path}")

    print(f"Saved validation report: {report_path}")

    if total_images == 0:
        print("\nSTATUS: NO REAL IMAGES FOUND YET.")
        print("Place your real 25-class YOLO dataset inside datasets/coco25/ and re-run this script.")
        print("See datasets/README.md for exact instructions.")
        sys.exit(1)

    if total_invalid > 0:
        print("\nSTATUS: VALIDATION FOUND LABEL ERRORS. Fix them before training.")
        sys.exit(1)

    print("\nSTATUS: Dataset is VALID and ready for training!")


if __name__ == "__main__":
    main()
