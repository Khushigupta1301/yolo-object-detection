r"""
Download a real, stratified 25-class subset of Microsoft COCO 2017 (val2017)
directly from the official COCO S3 bucket into YOLO format (datasets/coco25/).

Why this exists:
- Official full COCO 2017 train2017.zip is ~18 GB, which is too large for laptops
  with limited disk space or RAM.
- Official COCO 2017 val2017 contains 5,000 real human-annotated images covering
  all 25 project classes.
- This script reads the real `instances_val2017.json`, performs stratified
  selection so every one of the 25 classes is well-represented, downloads ONLY
  those selected official images from http://images.cocodataset.org/val2017/,
  verifies each JPEG, and writes clean non-overlapping train/val/test splits.

Academic Integrity:
- 100% real photographs and real human ground-truth bounding boxes from
  Microsoft COCO 2017. Zero synthetic images or fabricated labels.

Usage (Windows PowerShell):
  python ml\download_coco25_subset.py --annotations datasets\raw_coco\annotations\instances_val2017.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import sys
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.classes import CLASS_NAMES, COCO_NAME_TO_CLASS_ID

COCO_VAL_BASE_URL = "http://images.cocodataset.org/val2017"


def build_category_map(categories: List[dict]) -> Dict[int, int]:
    """Map raw COCO category_id -> project class_id (0..24) dynamically by name."""
    mapping: Dict[int, int] = {}
    found_names: Set[str] = set()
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
    """Convert [x_min, y_min, width, height] pixels to normalized YOLO format."""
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
    xc = max(0.0, min(1.0, (x1 + x2) / 2.0 / img_w))
    yc = max(0.0, min(1.0, (y1 + y2) / 2.0 / img_h))
    nw = max(0.0, min(1.0, bw / img_w))
    nh = max(0.0, min(1.0, bh / img_h))
    if nw <= 0.0 or nh <= 0.0:
        return None
    return (xc, yc, nw, nh)


def parse_annotations(ann_path: Path):
    """Parse COCO instances JSON and group valid YOLO lines by image ID."""
    print(f"Loading official COCO annotations: {ann_path}")
    with ann_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    cat_map = build_category_map(data["categories"])
    img_by_id = {int(img["id"]): img for img in data["images"]}

    labels_by_img: Dict[int, List[str]] = defaultdict(list)
    classes_by_img: Dict[int, Set[int]] = defaultdict(set)
    imgs_by_class: Dict[int, List[int]] = defaultdict(list)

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
        classes_by_img[img_id].add(cls_id)

    for img_id, cls_set in classes_by_img.items():
        for cls_id in cls_set:
            imgs_by_class[cls_id].append(img_id)

    print(
        f"  Found {len(labels_by_img):,} real images containing >=1 of the 25 classes "
        f"(skipped crowd={skipped_crowd:,}, tiny={skipped_tiny:,})"
    )
    return img_by_id, labels_by_img, classes_by_img, imgs_by_class


def select_balanced_images(
    imgs_by_class: Dict[int, List[int]],
    classes_by_img: Dict[int, Set[int]],
    per_class_min: int,
    total_target: int,
    seed: int,
) -> List[int]:
    """Iteratively select images starting from the rarest classes to ensure all 25 classes are covered."""
    rng = random.Random(seed)
    selected: Set[int] = set()
    img_count_per_class: Counter = Counter()

    # Order classes from rarest to most common in the pool
    class_order = sorted(range(len(CLASS_NAMES)), key=lambda c: len(imgs_by_class.get(c, [])))

    for cls_id in class_order:
        candidates = list(imgs_by_class.get(cls_id, []))
        rng.shuffle(candidates)
        # Prefer images that help cover multiple under-represented classes
        candidates.sort(key=lambda iid: len(classes_by_img[iid]), reverse=True)
        for iid in candidates:
            if img_count_per_class[cls_id] >= per_class_min:
                break
            if iid in selected:
                continue
            selected.add(iid)
            for c in classes_by_img[iid]:
                img_count_per_class[c] += 1

    # If we still have budget below total_target, fill randomly from remaining images
    all_candidates = list(classes_by_img.keys())
    rng.shuffle(all_candidates)
    for iid in all_candidates:
        if len(selected) >= total_target:
            break
        if iid not in selected:
            selected.add(iid)
            for c in classes_by_img[iid]:
                img_count_per_class[c] += 1

    result = list(selected)
    rng.shuffle(result)

    print(f"\nSelected {len(result):,} balanced real images:")
    for cid in range(len(CLASS_NAMES)):
        print(f"  [{cid:2d}] {CLASS_NAMES[cid]:<14}: {img_count_per_class[cid]:>4} images (pool={len(imgs_by_class.get(cid, []))})")
    return result


def stratified_split(
    image_ids: List[int],
    classes_by_img: Dict[int, Set[int]],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> Dict[str, List[int]]:
    """Assign images to non-overlapping train/val/test splits while preserving all 25 classes."""
    rng = random.Random(seed)
    n_total = len(image_ids)
    targets = {
        "train": int(round(n_total * train_ratio)),
        "val": int(round(n_total * val_ratio)),
    }
    targets["test"] = max(1, n_total - targets["train"] - targets["val"])

    splits: Dict[str, List[int]] = {"train": [], "val": [], "test": []}
    split_class_counts: Dict[str, Counter] = {s: Counter() for s in splits}

    # Assign images with rarer classes first so val/test also see every class
    global_freq = Counter()
    for iid in image_ids:
        for c in classes_by_img[iid]:
            global_freq[c] += 1

    ordered = list(image_ids)
    rng.shuffle(ordered)
    ordered.sort(key=lambda iid: min(global_freq[c] for c in classes_by_img[iid]))

    ratios = {
        "train": train_ratio,
        "val": val_ratio,
        "test": max(0.01, 1.0 - train_ratio - val_ratio),
    }

    for iid in ordered:
        available = [s for s in ("train", "val", "test") if len(splits[s]) < targets[s]]
        if not available:
            available = ["train"]

        # Choose the split that has the lowest normalized representation of this image's rarest class
        rarest_cls = min(classes_by_img[iid], key=lambda c: global_freq[c])
        best_split = min(
            available,
            key=lambda s: (
                split_class_counts[s][rarest_cls] / ratios[s],
                len(splits[s]) / max(1, targets[s]),
            ),
        )
        splits[best_split].append(iid)
        for c in classes_by_img[iid]:
            split_class_counts[best_split][c] += 1

    return splits


def download_one(
    file_name: str,
    dst_path: Path,
    local_images_dir: Optional[Path] = None,
    retries: int = 3,
) -> Tuple[str, bool, str]:
    """Download and verify a single real COCO image."""
    if dst_path.exists() and dst_path.stat().st_size > 1000:
        return (file_name, True, "cached")

    # Use local copy if user already extracted val2017/
    if local_images_dir:
        local_src = local_images_dir / file_name
        if local_src.exists():
            dst_path.write_bytes(local_src.read_bytes())
            return (file_name, True, "local")

    url = f"{COCO_VAL_BASE_URL}/{file_name}"
    last_err = ""
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = resp.read()
            if len(data) < 500:
                raise ValueError(f"Response too small ({len(data)} bytes)")
            tmp_path = dst_path.with_suffix(".tmp")
            tmp_path.write_bytes(data)
            # Verify valid image
            with Image.open(tmp_path) as im:
                im.verify()
            tmp_path.replace(dst_path)
            return (file_name, True, "downloaded")
        except Exception as exc:
            last_err = str(exc)
    return (file_name, False, last_err)


def clear_split_dirs(output_dir: Path) -> None:
    """Clear previous files inside output_dir/{train,val,test}/{images,labels}."""
    for split in ("train", "val", "test"):
        for sub in ("images", "labels"):
            d = output_dir / split / sub
            d.mkdir(parents=True, exist_ok=True)
            for p in d.iterdir():
                if p.is_file() and p.name != ".gitkeep":
                    p.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download a balanced real 25-class subset from official COCO 2017 val2017."
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "raw_coco" / "annotations" / "instances_val2017.json",
        help="Path to official instances_val2017.json.",
    )
    parser.add_argument(
        "--local-images-dir",
        type=Path,
        default=None,
        help="Optional local val2017/ directory if already extracted.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "coco25",
    )
    parser.add_argument(
        "--per-class-min",
        type=int,
        default=18,
        help="Target minimum images per class (capped by pool availability).",
    )
    parser.add_argument(
        "--total-images",
        type=int,
        default=500,
        help="Target total real images across train + val + test.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.65)
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.annotations.exists():
        print(f"ERROR: Annotations file not found at {args.annotations}")
        sys.exit(1)

    img_by_id, labels_by_img, classes_by_img, imgs_by_class = parse_annotations(args.annotations)

    selected_ids = select_balanced_images(
        imgs_by_class=imgs_by_class,
        classes_by_img=classes_by_img,
        per_class_min=args.per_class_min,
        total_target=args.total_images,
        seed=args.seed,
    )

    # Download to staging cache so retries/resumes are instant
    cache_dir = PROJECT_ROOT / "datasets" / "raw_coco" / "val2017_subset_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nDownloading {len(selected_ids):,} official COCO 2017 val2017 images (workers={args.workers})...")
    ok_ids: List[int] = []
    failed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        future_map = {}
        for iid in selected_ids:
            fname = img_by_id[iid]["file_name"]
            fut = pool.submit(download_one, fname, cache_dir / fname, args.local_images_dir)
            future_map[fut] = iid

        done = 0
        for fut in concurrent.futures.as_completed(future_map):
            iid = future_map[fut]
            fname, ok, info = fut.result()
            done += 1
            if ok:
                ok_ids.append(iid)
            else:
                failed += 1
                print(f"  WARN: Failed {fname}: {info}")
            if done % 50 == 0 or done == len(selected_ids):
                print(f"  Progress: {done}/{len(selected_ids)} (ok={len(ok_ids)}, failed={failed})")

    if len(ok_ids) < 50:
        print("ERROR: Too few images downloaded successfully.")
        sys.exit(1)

    splits = stratified_split(
        image_ids=ok_ids,
        classes_by_img=classes_by_img,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    print(f"\nWriting YOLO 25-class dataset to: {args.output_dir}")
    clear_split_dirs(args.output_dir)

    summary = {
        "source": "Microsoft COCO 2017 val2017 (official human-annotated subset, 25 classes)",
        "source_url": COCO_VAL_BASE_URL,
        "annotations_file": args.annotations.name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "num_classes": len(CLASS_NAMES),
        "splits": {},
    }

    for split_name, ids in splits.items():
        img_out = args.output_dir / split_name / "images"
        lbl_out = args.output_dir / split_name / "labels"
        total_boxes = 0
        per_class = Counter()

        for iid in ids:
            fname = img_by_id[iid]["file_name"]
            src = cache_dir / fname
            dst_img = img_out / fname
            dst_img.write_bytes(src.read_bytes())

            lines = labels_by_img[iid]
            dst_lbl = lbl_out / f"{Path(fname).stem}.txt"
            dst_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")

            total_boxes += len(lines)
            for line in lines:
                cls_id = int(line.split()[0])
                per_class[CLASS_NAMES[cls_id]] += 1

        summary["splits"][split_name] = {
            "images": len(ids),
            "instances": total_boxes,
            "classes_present": len(per_class),
            "class_counts": dict(per_class),
        }
        print(
            f"  {split_name:>5}: {len(ids):>4} images | {total_boxes:>5} bounding boxes | "
            f"{len(per_class)}/25 classes present"
        )

    summary_path = args.output_dir / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved summary: {summary_path}")
    print("Next step: python ml\\validate_dataset.py --data configs\\data.yaml")


if __name__ == "__main__":
    main()
