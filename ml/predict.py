r"""
Standalone CLI inference script for testing YOLOv8/YOLO11 on images, videos, or webcam.

Usage (Windows PowerShell):
  # Single image
  python ml\predict.py --source path\to\image.jpg --weights models\best.pt

  # Video file
  python ml\predict.py --source path\to\video.mp4 --weights models\best.pt

  # Webcam (press 'q' to quit)
  python ml\predict.py --source 0 --weights models\best.pt
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import cv2
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.classes import CLASS_COLORS_BGR, CLASS_NAMES


def draw_detections(frame, boxes, names_map):
    counts = Counter()
    for box in boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        label_name = names_map.get(cls_id, CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else str(cls_id))
        color = CLASS_COLORS_BGR[cls_id % len(CLASS_COLORS_BGR)]
        counts[label_name] += 1

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = f"{label_name} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        ty = max(th + 8, y1)
        cv2.rectangle(frame, (x1, ty - th - 8), (x1 + tw + 8, ty), color, -1)
        cv2.putText(frame, text, (x1 + 4, ty - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return frame, counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Run standalone YOLOv8/YOLO11 object detection.")
    parser.add_argument("--source", required=True, help="Image path, video path, or '0' for webcam.")
    parser.add_argument("--weights", type=Path, default=PROJECT_ROOT / "models" / "best.pt")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold.")
    parser.add_argument("--save", action="store_true", help="Save annotated output image/video.")
    args = parser.parse_args()

    if not args.weights.exists():
        print(f"ERROR: Weights not found at {args.weights}")
        print("Train your model first with: python ml\\train.py")
        sys.exit(1)

    model = YOLO(str(args.weights))
    source = 0 if args.source == "0" else args.source

    if isinstance(source, int):
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print("ERROR: Could not open webcam 0.")
            sys.exit(1)
        print("Press 'q' to quit webcam window.")
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            res = model.predict(frame, conf=args.conf, verbose=False)[0]
            annotated, counts = draw_detections(frame, res.boxes, model.names)
            total = sum(counts.values())
            cv2.putText(
                annotated, f"Detected: {total}", (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (16, 185, 129), 2, cv2.LINE_AA,
            )
            cv2.imshow("YOLO 25-Class Live Detection", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cap.release()
        cv2.destroyAllWindows()
        return

    src_path = Path(source)
    if not src_path.exists():
        print(f"ERROR: Source file not found: {src_path}")
        sys.exit(1)

    results = model.predict(source=str(src_path), conf=args.conf, save=args.save, verbose=True)
    for r in results[:1]:
        counts = Counter(model.names[int(b.cls[0])] for b in r.boxes)
        print(f"\nTotal detected objects: {sum(counts.values())}")
        for cls_name, cnt in counts.most_common():
            print(f"  - {cls_name}: {cnt}")


if __name__ == "__main__":
    main()
