r"""
Convert the REAL Microsoft COCO 2017 dataset into a 25-class YOLO-format dataset.

Expected raw COCO 2017 layout (under --coco-dir):
  datasets/raw_coco/
    annotations/
      instances_train2017.json
      instances_val2017.json
    train2017/
      *.jpg
    val2017/
      *.jpg

Usage (Windows PowerShell):
  python ml\prepare_coco_subset.py --coco-dir datasets\raw_coco --output-dir datasets\coco25

Optional smaller real subset for faster CPU experiments:
  python ml\prepare_coco_subset.py --coco-dir datasets\raw_coco --output-dir datasets\coco25 --max-train 4000 --max-val 600 --max-test 600

This script NEVER generates fake images or fake labels.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.classes import CLASS_NAMES, COCO_NAME_TO_CLASS_ID


def build_category_map(categories: List[dict]) -> Dict[int, int]:
    """Dynamically map raw COCO category_id -> project class_id (0..24) using exact names."""
    mapping: Dict[int, int] = {}
    found_names = set()
    for cat in categories:
        raw_name = str(cat.get("name", "")).strip().lower()
        if raw_name in COCO_NAME_TO_CLASS_ID:
            mapping[int(cat["id"])] = COCO_NAME_TO_CLASS_ID[raw_name]
            found_names.add(raw_name)

    missing = [name for name in CLASS_NAMES if name.lower() not in found_names]
    if missing:
        raise ValueError(f"Missing expected COCO categories in JSON: {missing}")
    return mapping


def coco_bbox_to_yolo(
    bbox: List[float], img_w: int, img_h: int
) -> Optional[Tuple[float, float, float, float]]:
    """Convert [x_min, y_min, width, height] in pixels to normalized YOLO format."""
    if img_w <= 0 or img_h <= 0:
        return None
    x, y, w, h = bbox
    x1 = max(0.0, min(float(x), float(img_w)))
    y1 = max(0.0, min(float(y), float(img_h)))
    x2 = max(0.0, min(float(x + w), float(img_w)))
    y2 = max(0.0, min(float(y + h), float(img_h)))
    bw = x2 - x1
    bh = y2 - y1
    if bw <= 1.0 or bh <= 1.0:
        return None
    xc = (x1 + x2) / 2.0 / img_w
    yc = (y1 + y2) / 2.0 / img_h
    nw = bw / img_w
    nh = bh / img_h
    return (
        max(0.0, min(1.0, xc)),
        max(0.0, min(1.0, yc)),
        max(0.0, min(1.0, nw)),
        max(0.0, min(1.0, nh)),
    )


def parse_coco_annotations(ann_file: Path, images_dir: Path) -> Tuple[List[dict], Dict[int, List[str]], Dict[int, int]]:
    """Parse a COCO instances JSON file and return image records containing >=1 target class."""
    print(f"Loading annotations: {ann_file}")
    with ann_file.open("r", encoding="utf-8") as f:
        data = json.load(f)

    cat_map = build_category_map(data["categories"])
    img_by_id = {int(img["id"]): img for img in data["images"]}

    labels_by_img: Dict[int, List[str]] = defaultdict(list)
    class_counts: Dict[int, int] = Counter()

    skipped_crowd = 0
    skipped_tiny = 0
    for ann in data["annotations"]:
        if ann.get("iscrowd", 0) == 1:
            skipped_crowd += 1
            continue
        coco_cat_id = int(ann["category_id"])
        if coco_cat_id not in cat_map:
            continue
        img_id = int(ann["image_id"])
        img_info = img_by_id.get(img_id)
        if not img_info:
            continue
        yolo_box = coco_bbox_to_yolo(ann["bbox"], int(img_info["width"]), int(img_info["height"]))
        if yolo_box is None:
            skipped_tiny += 1
            continue
        cls_id = cat_map[coco_cat_id]
        xc, yc, nw, nh = yolo_box
        labels_by_img[img_id].append(f"{cls_id} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
        class_counts[cls_id] += 1

    valid_images = []
    missing_files = 0
    for img_id, lines in labels_by_img.items():
        info = img_by_id[img_id]
        src_path = images_dir / info["file_name"]
        if src_path.exists():
            valid_images.append({"id": img_id, "file_name": info["file_name"], "src_path": src_path})
        else:
            missing_files += 1

    print(
        f"  Matched {len(valid_images)} real images with target objects "
        f"(skipped crowd={skipped_crowd}, tiny={skipped_tiny}, missing_files={missing_files})"
    )
    return valid_images, labels_by_img, dict(class_counts)


def transfer_file(src: Path, dst: Path, mode: str) -> None:
    """Copy or hardlink an image file to the output dataset folder."""
    if dst.exists():
        return
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def write_split(
    split_name: str,
    records: List[dict],
    labels_by_img: Dict[int, List[str]],
    output_dir: Path,
    copy_mode: str,
) -> Tuple[int, int, Dict[str, int]]:
    img_out = output_dir / split_name / "images"
    lbl_out = output_dir / split_name / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    total_boxes = 0
    per_class = Counter()

    for idx, rec in enumerate(records, start=1):
        src_path: Path = rec["src_path"]
        dst_img = img_out / src_path.name
        dst_lbl = lbl_out / f"{src_path.stem}.txt"
        transfer_file(src_path, dst_img, copy_mode)

        lines = labels_by_img[rec["id"]]
        dst_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")
        total_boxes += len(lines)
        for line in lines:
            cls_id = int(line.split()[0])
            per_class[CLASS_NAMES[cls_id]] += 1

        if idx % 1000 == 0 or idx == len(records):
            print(f"  [{split_name}] Written {idx}/{len(records)} images...")

    return len(records), total_boxes, dict(per_class)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert real Microsoft COCO 2017 dataset into 25-class YOLO format."
    )
    parser.add_argument(
        "--coco-dir",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "raw_coco",
        help="Path containing annotations/, train2017/, and val2017/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "coco25",
        help="Output directory for YOLO-format train/val/test splits.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.5,
        help="Fraction of COCO val2017 assigned to 'val' (remainder goes to 'test'). Default: 0.5.",
    )
    parser.add_argument("--max-train", type=int, default=0, help="Limit train images (0 = use all).")
    parser.add_argument("--max-val", type=int, default=0, help="Limit val images (0 = use all).")
    parser.add_argument("--max-test", type=int, default=0, help="Limit test images (0 = use all).")
    parser.add_argument(
        "--copy-mode",
        choices=["copy", "hardlink"],
        default="copy",
        help="Use 'hardlink' to save disk space when on the same drive.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible splits.")
    args = parser.parse_args()

    train_json = args.coco_dir / "annotations" / "instances_train2017.json"
    val_json = args.coco_dir / "annotations" / "instances_val2017.json"
    train_imgs_dir = args.coco_dir / "train2017"
    val_imgs_dir = args.coco_dir / "val2017"

    required = [train_json, val_json, train_imgs_dir, val_imgs_dir]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        print("\nERROR: Required Microsoft COCO 2017 files/folders were not found:")
        for item in missing:
            print(f"  - {item}")
        print("\nPlease download the official COCO 2017 dataset from https://cocodataset.org/#download")
        print("and extract it into:", args.coco_dir)
        print("Required files:")
        print("  1. train2017.zip -> datasets/raw_coco/train2017/")
        print("  2. val2017.zip   -> datasets/raw_coco/val2017/")
        print("  3. annotations_trainval2017.zip -> datasets/raw_coco/annotations/")
        print("\nOr, if you already have a YOLO-format 25-class dataset, copy it directly into:")
        print(f"  {args.output_dir}/train/(images|labels), val/(images|labels), test/(images|labels)")
        sys.exit(1)

    rng = random.Random(args.seed)

    train_records, train_labels, _ = parse_coco_annotations(train_json, train_imgs_dir)
    val_pool_records, val_pool_labels, _ = parse_coco_annotations(val_json, val_imgs_dir)

    if not train_records or not val_pool_records:
        print("ERROR: No matching images found. Check that images are extracted inside train2017/ and val2017/.")
        sys.exit(1)

    rng.shuffle(train_records)
    rng.shuffle(val_pool_records)

    split_idx = int(len(val_pool_records) * max(0.1, min(0.9, args.val_ratio)))
    val_records = val_pool_records[:split_idx]
    test_records = val_pool_records[split_idx:]

    if args.max_train > 0:
        train_records = train_records[: args.max_train]
    if args.max_val > 0:
        val_records = val_records[: args.max_val]
    if args.max_test > 0:
        test_records = test_records[: args.max_test]

    print(f"\nWriting YOLO 25-class dataset to: {args.output_dir}")
    summary = {
        "source": "Microsoft COCO 2017 (filtered to 25 classes)",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "num_classes": len(CLASS_NAMES),
        "splits": {},
    }

    for name, recs, lbls in [
        ("train", train_records, train_labels),
        ("val", val_records, val_pool_labels),
        ("test", test_records, val_pool_labels),
    ]:
        n_imgs, n_boxes, cls_counts = write_split(name, recs, lbls, args.output_dir, args.copy_mode)
        summary["splits"][name] = {
            "images": n_imgs,
            "instances": n_boxes,
            "class_counts": cls_counts,
        }

    summary_path = args.output_dir / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nDataset conversion complete!")
    for name, info in summary["splits"].items():
        print(f"  {name:>5}: {info['images']:>6} images | {info['instances']:>7} bounding boxes")
    print(f"Summary saved to: {summary_path}")
    print("\nNext step: validate the dataset:")
    print(r"  python ml\validate_dataset.py --data configs\data.yaml")


if __name__ == "__main__":
    main()
