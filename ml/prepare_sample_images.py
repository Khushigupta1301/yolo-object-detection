r"""
Select up to 24 diverse real held-out test images from datasets/coco25/test/
and copy them into backend/sample_images/ with a manifest.json so users can
test object detection directly inside the web UI without uploading files.

Academic Integrity:
- Exclusively copies real photographs from the held-out `test` split (never
  from `train` or `val`). Zero synthetic images.
"""

from __future__ import annotations

import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.classes import CLASS_NAMES, IMAGE_EXTENSIONS


def main(max_images: int = 24) -> None:
    test_img_dir = PROJECT_ROOT / "datasets" / "coco25" / "test" / "images"
    test_lbl_dir = PROJECT_ROOT / "datasets" / "coco25" / "test" / "labels"
    out_dir = PROJECT_ROOT / "backend" / "sample_images"

    if out_dir.exists():
        for p in out_dir.iterdir():
            if p.is_file() and p.name != ".gitkeep":
                p.unlink(missing_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates = []
    for img_path in sorted(test_img_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        lbl_path = test_lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        counts = Counter()
        for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            if len(parts) == 5:
                cid = int(float(parts[0]))
                if 0 <= cid < len(CLASS_NAMES):
                    counts[CLASS_NAMES[cid]] += 1
        if counts:
            candidates.append((img_path, counts))

    # Greedy coverage: pick images that cover new classes first, capped at max_images
    selected: List[tuple[Path, Counter]] = []
    covered: Set[str] = set()
    used_paths: Set[Path] = set()

    # Prefer clear scenes (1 to 10 objects) covering unseen classes
    while len(selected) < max_images and len(covered) < len(CLASS_NAMES):
        best = None
        best_score = (-1, -1)
        for img_path, counts in candidates:
            if img_path in used_paths:
                continue
            new_cls = len(set(counts.keys()) - covered)
            if new_cls == 0:
                continue
            total = sum(counts.values())
            clarity_bonus = 1 if 1 <= total <= 10 else 0
            score = (new_cls, clarity_bonus, len(counts))
            if score > best_score:
                best_score = score
                best = (img_path, counts)
        if best is None:
            break
        selected.append(best)
        used_paths.add(best[0])
        covered.update(best[1].keys())

    # Fill remainder with diverse clear test images
    for img_path, counts in candidates:
        if len(selected) >= max_images:
            break
        if img_path in used_paths:
            continue
        total = sum(counts.values())
        if 1 <= total <= 8 and len(counts) >= 2:
            selected.append((img_path, counts))
            used_paths.add(img_path)

    manifest: List[Dict] = []
    for idx, (img_path, counts) in enumerate(selected, start=1):
        top_labels = [name for name, _ in counts.most_common(3)]
        slug = "_".join(lbl.lower().replace(" ", "_") for lbl in top_labels)
        dst_name = f"{idx:02d}_{slug}.jpg"
        dst_path = out_dir / dst_name
        shutil.copy2(img_path, dst_path)
        manifest.append({
            "filename": dst_name,
            "source_image": img_path.name,
            "title": " · ".join(top_labels),
            "ground_truth_counts": dict(counts.most_common()),
            "total_objects": sum(counts.values()),
            "url": f"/api/files/samples/{dst_name}",
        })

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps({"count": len(manifest), "images": manifest}, indent=2), encoding="utf-8")
    print(f"Selected {len(manifest)} held-out test sample images covering {len(covered)}/25 classes.")
    print(f"Manifest saved to: {manifest_path}")


if __name__ == "__main__":
    main()
