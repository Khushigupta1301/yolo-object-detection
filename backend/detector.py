"""
YOLO object detector service for FastAPI.

Academic Honesty Rule:
- Custom trained model (`models/best.pt`) is reported as `custom_trained`.
- If `models/best.pt` does NOT exist yet, the service reports `not_trained` by default.
- Users may explicitly load an official pretrained COCO base checkpoint (`yolo11n.pt`
  or `yolov8n.pt`) filtered down to the 25 project classes strictly for interactive
  UI preview. Every prediction clearly tags `model_mode="pretrained_preview"`.
"""

from __future__ import annotations

import os
import json
import shutil
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from backend.config import BEST_ONNX, BEST_WEIGHTS, MODEL_METADATA_PATH, OUTPUTS_DIR, PRETRAINED_ONNX
from ml.classes import CLASS_COLORS_BGR, CLASS_COLORS_HEX, CLASS_NAMES, COCO_NAME_TO_CLASS_ID

# Exact verified mapping: Ultralytics COCO 80-class index -> project class ID (0..24)
# Derived directly from official yolo11n.pt model.names (no PyTorch import needed at runtime).
COCO80_TO_PROJECT_ID: Dict[int, int] = {
    0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9,
    11: 10, 14: 11, 15: 12, 16: 13, 17: 14, 18: 15, 19: 16,
    24: 24, 25: 23, 39: 17, 56: 18, 57: 19, 63: 20, 67: 21, 73: 22,
}


def _find_ffmpeg() -> Optional[str]:
    """Return system ffmpeg binary or bundled imageio-ffmpeg binary if available."""
    sys_ffmpeg = shutil.which("ffmpeg")
    if sys_ffmpeg:
        return sys_ffmpeg
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


ALLOWED_WORLD_CHECKPOINTS = {
    "yolov8s-worldv2.pt",
    "yolov8m-worldv2.pt",
    "yolov8l-worldv2.pt",
    "yolov8s-world.pt",
}

DEFAULT_WORLD_CLASSES = list(CLASS_NAMES) + [
    "Helicopter",
    "Aircraft",
    "Drone",
    "Pen",
    "Pencil",
]


def _normalize_world_classes(classes: Optional[List[str]]) -> List[str]:
    source = classes if classes else DEFAULT_WORLD_CLASSES
    cleaned: List[str] = []
    seen = set()
    for raw in source:
        label = str(raw).strip()
        if not label:
            continue
        key = label.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(label)
        if len(cleaned) >= 100:
            break
    if not cleaned:
        raise ValueError("Provide at least one non-empty class label for YOLO-World.")
    return cleaned


class YOLODetectorService:
    def __init__(self) -> None:
        self.model = None
        self.model_mode: str = "not_trained"  # "custom_trained" | "pretrained_preview" | "yolo_world" | "not_trained"
        self.model_framework: str = "ultralytics"  # "ultralytics" | "torchvision_ssd" | "onnx_yolo" | "onnx_ssd"
        self.model_name: str = "None (model not trained yet)"
        self.active_weights: Optional[str] = None
        self.class_id_remap: Optional[Dict[int, int]] = None  # Used only when filtering 80-class COCO preview
        self.custom_vocab: List[str] = list(DEFAULT_WORLD_CLASSES)  # Used only in yolo_world mode
        self.custom_metadata: Optional[dict] = None
        self.device_label: str = "unknown"
        self._onnx_input_name: Optional[str] = None
        self._onnx_imgsz: int = 320
        self._load_error: Optional[str] = None
        self.try_load_custom()

    @staticmethod
    def _is_onnx_env() -> bool:
        return os.getenv("USE_ONNX", "0").strip().lower() in {"1", "true", "yes"}

    @staticmethod
    def _letterbox(frame: np.ndarray, size: int = 320) -> Tuple[np.ndarray, float, float, float]:
        """Resize keeping aspect ratio and pad to square `size x size` for YOLO ONNX."""
        h, w = frame.shape[:2]
        scale = min(size / float(w), size / float(h))
        nw, nh = int(round(w * scale)), int(round(h * scale))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(frame, (nw, nh), interpolation=interp)
        pad_w = (size - nw) / 2.0
        pad_h = (size - nh) / 2.0
        top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
        left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
        padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        return padded, scale, pad_w, pad_h

    @staticmethod
    def _nms_numpy(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.45) -> List[int]:
        """Pure-NumPy Non-Maximum Suppression."""
        if len(boxes) == 0:
            return []
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
        order = scores.argsort()[::-1]
        keep: List[int] = []
        while order.size > 0:
            i = int(order[0])
            keep.append(i)
            if order.size == 1:
                break
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            union = areas[i] + areas[order[1:]] - inter
            iou = np.where(union > 0, inter / union, 0.0)
            inds = np.where(iou <= iou_thr)[0]
            order = order[inds + 1]
        return keep

    def _try_load_onnx(self) -> bool:
        """Load models/best.onnx with ONNX Runtime (zero PyTorch required)."""
        if not BEST_ONNX.exists():
            return False
        import onnxruntime as ort

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        session = ort.InferenceSession(str(BEST_ONNX), sess_options=sess_opts, providers=["CPUExecutionProvider"])
        inp = session.get_inputs()[0]
        self._onnx_input_name = inp.name
        shape = inp.shape
        if len(shape) == 4 and isinstance(shape[2], int) and shape[2] > 0:
            self._onnx_imgsz = int(shape[2])
        else:
            self._onnx_imgsz = int((self.custom_metadata or {}).get("imgsz", 320))

        framework = (self.custom_metadata or {}).get("framework", "ultralytics")
        is_ssd = framework == "torchvision" or "ssd" in str((self.custom_metadata or {}).get("registry_id", "")).lower()
        self.model = session
        self.model_framework = "onnx_ssd" if is_ssd else "onnx_yolo"
        self.model_mode = "custom_trained"
        self.device_label = "CPU (ONNX Runtime)"
        label = (self.custom_metadata or {}).get("model_label")
        arch = (self.custom_metadata or {}).get("architecture", "YOLO")
        self.model_name = (
            f"{label} (ONNX Runtime)" if label else f"{arch} Custom 25-Class (models/best.onnx)"
        )
        self.active_weights = str(BEST_ONNX)
        self.class_id_remap = None
        self._load_error = None
        return True

    def _detect_device(self) -> str:
        try:
            import torch
            if torch.cuda.is_available():
                return f"CUDA ({torch.cuda.get_device_name(0)})"
            return "CPU"
        except Exception:
            return "CPU"

    def try_load_custom(self) -> bool:
        """Load models/best.pt if custom training has completed."""
        self.device_label = self._detect_device()
        self.custom_metadata = None
        if MODEL_METADATA_PATH.exists():
            try:
                self.custom_metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
            except Exception:
                self.custom_metadata = None

        if not BEST_WEIGHTS.exists() and not BEST_ONNX.exists():
            self.model = None
            self.model_mode = "not_trained"
            self.model_name = "Custom model not trained yet"
            self.active_weights = None
            self.class_id_remap = None
            self._load_error = None
            return False

        # Prefer lightweight ONNX Runtime when USE_ONNX=1 or when PyTorch isn't installed
        prefer_onnx = os.getenv("USE_ONNX", "0").strip().lower() in {"1", "true", "yes"}
        if prefer_onnx and BEST_ONNX.exists():
            try:
                return self._try_load_onnx()
            except Exception as exc:
                self._load_error = str(exc)

        if not BEST_WEIGHTS.exists() and BEST_ONNX.exists():
            try:
                return self._try_load_onnx()
            except Exception as exc:
                self.model = None
                self.model_mode = "not_trained"
                self._load_error = str(exc)
                return False

        try:
            framework = (self.custom_metadata or {}).get("framework", "ultralytics")
            base_model = (self.custom_metadata or {}).get("base_model", "")
            if framework == "torchvision" or "ssdlite" in base_model.lower() or "ssd" in str((self.custom_metadata or {}).get("registry_id", "")).lower():
                import torch
                import torch.nn as nn
                from torchvision.models.detection import ssdlite320_mobilenet_v3_large

                ckpt = torch.load(str(BEST_WEIGHTS), map_location="cpu", weights_only=False)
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
                self.model = ssd
                self.model_framework = "torchvision_ssd"
                self.model_mode = "custom_trained"
                self.model_name = (self.custom_metadata or {}).get(
                    "model_label", "SSD MobileNetV3 Custom 25-Class (models/best.pt)"
                )
                self.active_weights = str(BEST_WEIGHTS)
                self.class_id_remap = None
                self._load_error = None
                return True

            from ultralytics import YOLO
            self.model = YOLO(str(BEST_WEIGHTS))
            self.model_framework = "ultralytics"
            self.model_mode = "custom_trained"
            label = (self.custom_metadata or {}).get("model_label")
            arch = (self.custom_metadata or {}).get("architecture", "YOLO")
            self.model_name = f"{label} (models/best.pt)" if label else f"{arch} Custom 25-Class (models/best.pt)"
            self.active_weights = str(BEST_WEIGHTS)
            self.class_id_remap = None
            self._load_error = None
            return True
        except Exception as exc:
            # Fallback to ONNX Runtime when PyTorch/Ultralytics are absent in slim deployments
            if BEST_ONNX.exists():
                try:
                    return self._try_load_onnx()
                except Exception as onnx_exc:
                    self._load_error = f"{exc} | ONNX fallback failed: {onnx_exc}"
            else:
                self._load_error = str(exc)
            self.model = None
            self.model_mode = "not_trained"
            return False

    def _try_load_pretrained_onnx(self) -> bool:
        """Load 640px official pretrained yolo11n_coco_640.onnx filtered strictly to the 25 project classes."""
        if not PRETRAINED_ONNX.exists():
            return False
        import onnxruntime as ort

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        session = ort.InferenceSession(str(PRETRAINED_ONNX), sess_options=sess_opts, providers=["CPUExecutionProvider"])
        inp = session.get_inputs()[0]
        self._onnx_input_name = inp.name
        shape = inp.shape
        self._onnx_imgsz = int(shape[2]) if len(shape) == 4 and isinstance(shape[2], int) and shape[2] > 0 else 640

        self.model = session
        self.model_framework = "onnx_yolo"
        self.model_mode = "pretrained_preview"
        self.device_label = "CPU (ONNX Runtime)"
        self.model_name = "yolo11n_coco_640.onnx (High-Accuracy 640px — 25-class filter)"
        self.active_weights = "yolo11n_coco_640.onnx"
        self.class_id_remap = dict(COCO80_TO_PROJECT_ID)
        self._load_error = None
        return True

    def load_pretrained_preview(self, checkpoint: str = "yolo11n.pt") -> dict:
        """Explicitly load official pretrained COCO weights filtered to the 25 project classes."""
        allowed = {"yolo11n.pt", "yolo11s.pt", "yolov8n.pt", "yolov8s.pt"}
        if checkpoint not in allowed:
            raise ValueError(f"Unsupported preview checkpoint. Choose from: {sorted(allowed)}")

        # In ONNX-only deployments (Render Free 512 MB), or when fast 640px ONNX is preferred
        if self._is_onnx_env() and PRETRAINED_ONNX.exists():
            self._try_load_pretrained_onnx()
            return self.get_status()

        try:
            from ultralytics import YOLO
            self.device_label = self._detect_device()
            model = YOLO(checkpoint)

            # Dynamically map Ultralytics COCO 80-class indices -> project 0..24 class IDs
            remap: Dict[int, int] = {}
            for raw_idx, raw_name in model.names.items():
                lower_name = str(raw_name).strip().lower()
                if lower_name in COCO_NAME_TO_CLASS_ID:
                    remap[int(raw_idx)] = COCO_NAME_TO_CLASS_ID[lower_name]

            self.model = model
            self.model_framework = "ultralytics"
            self.model_mode = "pretrained_preview"
            self.model_name = f"{checkpoint} (High-Accuracy 640px — 25-class filter)"
            self.active_weights = checkpoint
            self.class_id_remap = remap
            self._load_error = None
            return self.get_status()
        except Exception:
            if PRETRAINED_ONNX.exists():
                self._try_load_pretrained_onnx()
                return self.get_status()
            raise

    def load_yolo_world(
        self, checkpoint: str = "yolov8s-worldv2.pt", classes: Optional[List[str]] = None
    ) -> dict:
        """Load an open-vocabulary YOLO-World model for custom classes (e.g. Helicopter, Aircraft, Pen)."""
        if checkpoint not in ALLOWED_WORLD_CHECKPOINTS:
            raise ValueError(
                f"Unsupported YOLO-World checkpoint. Choose from: {sorted(ALLOWED_WORLD_CHECKPOINTS)}"
            )

        vocab = _normalize_world_classes(classes)
        from ultralytics import YOLOWorld

        self.device_label = self._detect_device()
        model = YOLOWorld(checkpoint)
        model.set_classes([label.lower() for label in vocab])

        self.model = model
        self.model_framework = "ultralytics"
        self.model_mode = "yolo_world"
        self.custom_vocab = vocab
        self.model_name = f"{checkpoint} (YOLO-World Open-Vocab — {len(vocab)} classes)"
        self.active_weights = checkpoint
        self.class_id_remap = None
        self._load_error = None
        return self.get_status()

    def update_world_classes(self, classes: List[str]) -> dict:
        """Update the active YOLO-World vocabulary without reloading model weights."""
        if self.model is None or self.model_mode != "yolo_world":
            raise RuntimeError("YOLO-World is not currently active. Load YOLO-World first.")

        vocab = _normalize_world_classes(classes)
        self.model.set_classes([label.lower() for label in vocab])
        self.custom_vocab = vocab
        self.model_name = f"{self.active_weights} (YOLO-World Open-Vocab — {len(vocab)} classes)"
        return self.get_status()

    def ensure_ready(self, allow_preview: bool = False) -> None:
        if self.model is not None:
            return
        if BEST_WEIGHTS.exists():
            self.try_load_custom()
            if self.model is not None:
                return
        if allow_preview:
            self.load_pretrained_preview("yolo11n.pt")
            return
        raise RuntimeError(
            "Custom model has not been trained yet (models/best.pt not found). "
            "Train your model first with `python ml\\train.py`, or explicitly enable "
            "Pretrained COCO Preview Mode in the interface to test the web app."
        )

    def get_status(self) -> dict:
        active_count = len(self.custom_vocab) if self.model_mode == "yolo_world" else len(CLASS_NAMES)
        return {
            "model_mode": self.model_mode,
            "is_custom_trained": self.model_mode == "custom_trained",
            "is_ready": self.model is not None,
            "model_name": self.model_name,
            "active_weights": self.active_weights,
            "custom_weights_exist": BEST_WEIGHTS.exists(),
            "device": self.device_label,
            "num_classes": active_count,
            "custom_classes": self.custom_vocab,
            "onnx_only": self._is_onnx_env(),
            "preview_onnx_available": PRETRAINED_ONNX.exists(),
            "load_error": self._load_error,
            "metadata": self.custom_metadata,
        }

    def _extract_detections(self, result) -> Tuple[List[dict], Dict[str, int]]:
        detections: List[dict] = []
        counts: Counter = Counter()

        if result.boxes is None:
            return detections, {}

        is_world = self.model_mode == "yolo_world"
        active_names = self.custom_vocab if is_world else CLASS_NAMES

        for box in result.boxes:
            raw_cls = int(box.cls[0])
            if self.class_id_remap is not None:
                if raw_cls not in self.class_id_remap:
                    continue
                cls_id = self.class_id_remap[raw_cls]
            else:
                cls_id = raw_cls

            if not (0 <= cls_id < len(active_names)):
                continue

            conf = float(box.conf[0])
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            cls_name = active_names[cls_id]
            color_hex = CLASS_COLORS_HEX[cls_id % len(CLASS_COLORS_HEX)]

            counts[cls_name] += 1
            detections.append({
                "class_id": cls_id,
                "class_name": cls_name,
                "confidence": round(conf, 4),
                "bbox": {
                    "x1": round(x1, 1),
                    "y1": round(y1, 1),
                    "x2": round(x2, 1),
                    "y2": round(y2, 1),
                },
                "color": color_hex,
            })

        return detections, dict(counts.most_common())

    @staticmethod
    def draw_boxes(frame: np.ndarray, detections: List[dict]) -> np.ndarray:
        canvas = frame.copy()
        h, w = canvas.shape[:2]
        thickness = max(2, int(round(min(h, w) / 360)))
        font_scale = max(0.48, min(0.85, min(h, w) / 900))

        for det in detections:
            cls_id = det["class_id"]
            color = CLASS_COLORS_BGR[cls_id % len(CLASS_COLORS_BGR)]
            b = det["bbox"]
            x1, y1, x2, y2 = int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"])

            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

            label = f"{det['class_name']} {det['confidence'] * 100:.0f}%"
            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1)
            )
            top = max(th + baseline + 8, y1)
            cv2.rectangle(canvas, (x1, top - th - baseline - 8), (x1 + tw + 10, top), color, -1)
            cv2.putText(
                canvas,
                label,
                (x1 + 5, top - baseline - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                max(1, thickness - 1),
                cv2.LINE_AA,
            )

        return canvas

    def _predict_kwargs(self, conf: float) -> dict:
        kwargs = {"conf": conf, "verbose": False}
        if self.class_id_remap is not None:
            kwargs["classes"] = sorted(self.class_id_remap.keys())
        return kwargs

    def _predict_frame(self, frame: np.ndarray, conf: float) -> Tuple[List[dict], Dict[str, int]]:
        """Unified inference entry point for YOLO (PyTorch/ONNX) and SSD MobileNetV3 (PyTorch/ONNX)."""
        if self.model_framework == "onnx_yolo":
            h, w = frame.shape[:2]
            padded, scale, pad_w, pad_h = self._letterbox(frame, self._onnx_imgsz)
            rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            blob = np.transpose(rgb, (2, 0, 1))[None, ...]
            raw = self.model.run(None, {self._onnx_input_name: blob})[0]
            # Ultralytics YOLO ONNX output: (1, 4 + nc, num_preds)
            preds = raw[0]
            if preds.shape[0] < preds.shape[1]:
                preds = preds.T  # -> (num_preds, 4 + nc)
            boxes_xywh = preds[:, :4]
            class_scores = preds[:, 4:]
            if self.class_id_remap is not None:
                # Filter to the exact 25 project classes inside the 80-class COCO output BEFORE NMS
                valid_raw_ids = np.array(sorted(self.class_id_remap.keys()), dtype=np.int32)
                sub_scores = class_scores[:, valid_raw_ids]
                sub_best = np.argmax(sub_scores, axis=1)
                scores = sub_scores[np.arange(len(preds)), sub_best]
                raw_ids = valid_raw_ids[sub_best]
                cls_ids = np.array([self.class_id_remap[int(r)] for r in raw_ids], dtype=np.int32)
            else:
                cls_ids = np.argmax(class_scores, axis=1)
                scores = class_scores[np.arange(len(preds)), cls_ids]
            mask = scores >= conf
            if not np.any(mask):
                return [], {}
            boxes_xywh = boxes_xywh[mask]
            cls_ids = cls_ids[mask]
            scores = scores[mask]

            # Convert cx,cy,w,h (padded coords) -> x1,y1,x2,y2 (original image coords)
            x1 = (boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2.0 - pad_w) / scale
            y1 = (boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2.0 - pad_h) / scale
            x2 = (boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2.0 - pad_w) / scale
            y2 = (boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2.0 - pad_h) / scale
            boxes_xyxy = np.stack([
                np.clip(x1, 0, w),
                np.clip(y1, 0, h),
                np.clip(x2, 0, w),
                np.clip(y2, 0, h),
            ], axis=1)

            # Class-aware NMS
            kept_indices: List[int] = []
            for cid in np.unique(cls_ids):
                c_mask = np.where(cls_ids == cid)[0]
                local_keep = self._nms_numpy(boxes_xyxy[c_mask], scores[c_mask], iou_thr=0.45)
                kept_indices.extend(c_mask[k] for k in local_keep)
            kept_indices.sort(key=lambda idx: float(scores[idx]), reverse=True)

            detections: List[dict] = []
            counts: Counter = Counter()
            for idx in kept_indices:
                cls_id = int(cls_ids[idx])
                if not (0 <= cls_id < len(CLASS_NAMES)):
                    continue
                bx1, by1, bx2, by2 = [float(v) for v in boxes_xyxy[idx].tolist()]
                cls_name = CLASS_NAMES[cls_id]
                counts[cls_name] += 1
                detections.append({
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "confidence": round(float(scores[idx]), 4),
                    "bbox": {
                        "x1": round(bx1, 1),
                        "y1": round(by1, 1),
                        "x2": round(bx2, 1),
                        "y2": round(by2, 1),
                    },
                    "color": CLASS_COLORS_HEX[cls_id % len(CLASS_COLORS_HEX)],
                })
            return detections, dict(counts.most_common())

        if self.model_framework == "onnx_ssd":
            h, w = frame.shape[:2]
            resized = cv2.resize(frame, (self._onnx_imgsz, self._onnx_imgsz), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            blob = np.transpose(rgb, (2, 0, 1))[None, ...]
            boxes, scores, labels = self.model.run(None, {self._onnx_input_name: blob})
            sx = w / float(self._onnx_imgsz)
            sy = h / float(self._onnx_imgsz)
            detections = []
            counts = Counter()
            for box, sc, cid in zip(boxes, scores, labels - 1):
                if float(sc) < conf:
                    continue
                cls_id = int(cid)
                if not (0 <= cls_id < len(CLASS_NAMES)):
                    continue
                x1, y1, x2, y2 = float(box[0]) * sx, float(box[1]) * sy, float(box[2]) * sx, float(box[3]) * sy
                cls_name = CLASS_NAMES[cls_id]
                counts[cls_name] += 1
                detections.append({
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "confidence": round(float(sc), 4),
                    "bbox": {
                        "x1": round(max(0.0, min(w, x1)), 1),
                        "y1": round(max(0.0, min(h, y1)), 1),
                        "x2": round(max(0.0, min(w, x2)), 1),
                        "y2": round(max(0.0, min(h, y2)), 1),
                    },
                    "color": CLASS_COLORS_HEX[cls_id % len(CLASS_COLORS_HEX)],
                })
            return detections, dict(counts.most_common())

        if self.model_framework == "torchvision_ssd":
            import torch
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0)
            with torch.no_grad():
                out = self.model([tensor])[0]
            boxes = out["boxes"].cpu().numpy()
            scores = out["scores"].cpu().numpy()
            labels = out["labels"].cpu().numpy() - 1  # 0..24
            detections: List[dict] = []
            counts: Counter = Counter()
            for box, sc, cid in zip(boxes, scores, labels):
                if float(sc) < conf:
                    continue
                cls_id = int(cid)
                if not (0 <= cls_id < len(CLASS_NAMES)):
                    continue
                x1, y1, x2, y2 = [float(v) for v in box.tolist()]
                cls_name = CLASS_NAMES[cls_id]
                counts[cls_name] += 1
                detections.append({
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "confidence": round(float(sc), 4),
                    "bbox": {
                        "x1": round(x1, 1),
                        "y1": round(y1, 1),
                        "x2": round(x2, 1),
                        "y2": round(y2, 1),
                    },
                    "color": CLASS_COLORS_HEX[cls_id % len(CLASS_COLORS_HEX)],
                })
            return detections, dict(counts.most_common())

        result = self.model.predict(frame, **self._predict_kwargs(conf))[0]
        return self._extract_detections(result)

    def detect_image(self, image_path: Path, output_name: str, conf: float, allow_preview: bool = False) -> dict:
        self.ensure_ready(allow_preview=allow_preview)
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise ValueError("Could not read the uploaded image file. Ensure it is a valid JPG, PNG, or WebP.")

        h, w = frame.shape[:2]
        t0 = time.perf_counter()
        detections, class_counts = self._predict_frame(frame, conf)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        annotated = self.draw_boxes(frame, detections)

        out_path = OUTPUTS_DIR / output_name
        cv2.imwrite(str(out_path), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

        return {
            "model_mode": self.model_mode,
            "model_name": self.model_name,
            "image_width": w,
            "image_height": h,
            "confidence_threshold": conf,
            "total_objects": len(detections),
            "class_counts": class_counts,
            "detections": detections,
            "inference_time_ms": round(elapsed_ms, 2),
            "output_url": f"/api/files/outputs/{output_name}",
        }

    def detect_frame_bytes(self, raw_bytes: bytes, conf: float, allow_preview: bool = False) -> dict:
        self.ensure_ready(allow_preview=allow_preview)
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Invalid webcam frame data.")

        h, w = frame.shape[:2]
        t0 = time.perf_counter()
        detections, class_counts = self._predict_frame(frame, conf)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "model_mode": self.model_mode,
            "model_name": self.model_name,
            "frame_width": w,
            "frame_height": h,
            "total_objects": len(detections),
            "class_counts": class_counts,
            "detections": detections,
            "inference_time_ms": round(elapsed_ms, 2),
        }

    def detect_video(
        self, video_path: Path, stem_id: str, conf: float, allow_preview: bool = False, max_frames: int = 1800
    ) -> dict:
        self.ensure_ready(allow_preview=allow_preview)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError("Could not open the uploaded video file.")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        if fps <= 0 or fps > 120:
            fps = 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        raw_out_name = f"{stem_id}_raw.mp4"
        final_out_name = f"{stem_id}.mp4"
        thumb_name = f"{stem_id}_thumb.jpg"
        raw_out_path = OUTPUTS_DIR / raw_out_name
        final_out_path = OUTPUTS_DIR / final_out_name
        thumb_path = OUTPUTS_DIR / thumb_name

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(raw_out_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError("Failed to initialize OpenCV video writer.")

        cumulative_counts: Counter = Counter()
        total_det_sum = 0
        peak_in_frame = 0
        frames_processed = 0
        thumb_saved = False
        best_thumb_score = -1

        t0 = time.perf_counter()
        try:
            while frames_processed < max_frames:
                ret, frame = cap.read()
                if not ret:
                    break
                detections, frame_counts = self._predict_frame(frame, conf)
                annotated = self.draw_boxes(frame, detections)

                frame_total = len(detections)
                cv2.rectangle(annotated, (10, 10), (245, 48), (15, 23, 42), -1)
                cv2.putText(
                    annotated,
                    f"Objects: {frame_total} | Frame: {frames_processed + 1}",
                    (20, 36),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                writer.write(annotated)

                total_det_sum += frame_total
                peak_in_frame = max(peak_in_frame, frame_total)
                cumulative_counts.update(frame_counts)

                if not thumb_saved or frame_total > best_thumb_score:
                    best_thumb_score = frame_total
                    cv2.imwrite(str(thumb_path), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                    thumb_saved = True

                frames_processed += 1
        finally:
            cap.release()
            writer.release()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if frames_processed == 0:
            raw_out_path.unlink(missing_ok=True)
            raise ValueError("Video contained zero readable frames.")

        # Transcode OpenCV mp4v -> browser-compatible H.264 (libx264 + yuv420p) when ffmpeg is available
        transcoded_h264 = False
        ffmpeg_bin = _find_ffmpeg()
        if ffmpeg_bin:
            cmd = [
                ffmpeg_bin,
                "-y",
                "-i", str(raw_out_path),
                "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v", "libx264",
                "-preset", "fast",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                str(final_out_path),
            ]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if proc.returncode == 0 and final_out_path.exists() and final_out_path.stat().st_size > 0:
                transcoded_h264 = True
                raw_out_path.unlink(missing_ok=True)

        if not transcoded_h264:
            shutil.move(str(raw_out_path), str(final_out_path))

        return {
            "model_mode": self.model_mode,
            "model_name": self.model_name,
            "confidence_threshold": conf,
            "frames_processed": frames_processed,
            "fps": round(fps, 2),
            "duration_seconds": round(frames_processed / fps, 2),
            "width": width,
            "height": height,
            "total_detections_sum": total_det_sum,
            "peak_objects_in_frame": peak_in_frame,
            "unique_classes_detected": len(cumulative_counts),
            "class_counts": dict(cumulative_counts.most_common()),
            "inference_time_ms": round(elapsed_ms, 2),
            "output_url": f"/api/files/outputs/{final_out_name}",
            "thumbnail_url": f"/api/files/outputs/{thumb_name}" if thumb_saved else None,
            "transcoded_h264": transcoded_h264,
        }
