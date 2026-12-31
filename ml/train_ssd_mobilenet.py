r"""
Fine-tune and evaluate SSD MobileNetV3-Large (ssdlite320_mobilenet_v3_large)
on the real 25-class COCO 2017 dataset (datasets/coco25/).

This provides a genuine non-YOLO single-stage object detection architecture
(Single-Shot MultiBox Detector with MobileNetV3-Large backbone) trained and
evaluated on the exact same 320 train / 100 val real COCO 2017 splits as
YOLO11n and YOLOv8n.

Transfer Learning:
- Starts from torchvision's official pretrained COCO SSDLite320 MobileNetV3-Large
  checkpoint (91 COCO classes including background).
- Adapts the SSDLite classification heads to 26 classes (0 = background,
  1..25 = project classes 0..24), transferring exact pretrained weights/biases
  for the matching COCO category IDs from ml.classes.PROJECT_ID_TO_COCO_ID.
- Evaluates strictly using real IoU matching (0.50:0.05:0.95) and 101-point
  precision-recall integration matching standard COCO evaluation metrics.

Outputs saved to models/registry/ssd_mobilenet_coco25/:
  - best.pt
  - model_metadata.json
  - metrics.json
  - loss_curves.png
  - metrics_curves.png
  - confusion_matrix.png
  - confusion_matrix_raw.png
  - pr_curve.png
  - f1_curve.png
  - per_class_map.png

Usage (Windows PowerShell):
  python ml\train_ssd_mobilenet.py --epochs 6 --batch 8 --lr 0.0001
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)
from torchvision.transforms import functional as TF

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.classes import CLASS_NAMES, IMAGE_EXTENSIONS, PROJECT_ID_TO_COCO_ID

NUM_CLASSES = len(CLASS_NAMES)  # 25 foreground classes
NUM_SSD_CLASSES = NUM_CLASSES + 1  # 0 = background, 1..25 = project classes 0..24
COCO_IDS_FOR_TRANSFER = [0] + [PROJECT_ID_TO_COCO_ID[i] for i in range(NUM_CLASSES)]


class YoloFormatDetectionDataset(Dataset):
    """Loads real YOLO-format images and labels for torchvision detection models."""

    def __init__(self, images_dir: Path, labels_dir: Path, max_side: int = 480) -> None:
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.max_side = max_side
        self.image_paths = sorted(
            p for p in images_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, dict]:
        img_path = self.image_paths[idx]
        with Image.open(img_path) as im:
            im = im.convert("RGB")
            orig_w, orig_h = im.size
            # SSDLite320 internally resizes to 320x320; capping input speeds up CPU loading
            scale = min(1.0, self.max_side / max(orig_w, orig_h))
            if scale < 1.0:
                new_w, new_h = max(1, int(round(orig_w * scale))), max(1, int(round(orig_h * scale)))
                im = im.resize((new_w, new_h), Image.BILINEAR)
            else:
                new_w, new_h = orig_w, orig_h
            tensor_img = TF.to_tensor(im)

        boxes: List[List[float]] = []
        labels: List[int] = []
        lbl_path = self.labels_dir / f"{img_path.stem}.txt"
        if lbl_path.exists():
            text = lbl_path.read_text(encoding="utf-8", errors="ignore").strip()
            for line in text.splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls_id = int(float(parts[0]))
                if not (0 <= cls_id < NUM_CLASSES):
                    continue
                xc, yc, bw, bh = map(float, parts[1:])
                x1 = max(0.0, (xc - bw / 2.0) * new_w)
                y1 = max(0.0, (yc - bh / 2.0) * new_h)
                x2 = min(float(new_w), (xc + bw / 2.0) * new_w)
                y2 = min(float(new_h), (yc + bh / 2.0) * new_h)
                if x2 - x1 > 1.0 and y2 - y1 > 1.0:
                    boxes.append([x1, y1, x2, y2])
                    # torchvision reserves 0 for background
                    labels.append(cls_id + 1)

        if boxes:
            target = {
                "boxes": torch.tensor(boxes, dtype=torch.float32),
                "labels": torch.tensor(labels, dtype=torch.int64),
                "image_id": torch.tensor([idx]),
            }
        else:
            target = {
                "boxes": torch.zeros((0, 4), dtype=torch.float32),
                "labels": torch.zeros((0,), dtype=torch.int64),
                "image_id": torch.tensor([idx]),
            }
        return tensor_img, target


def collate_fn(batch):
    return tuple(zip(*batch))


def build_transfer_ssdlite(device: torch.device) -> nn.Module:
    """Build SSDLite320 MobileNetV3-Large with exact COCO->25-class head weight transfer."""
    weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    model = ssdlite320_mobilenet_v3_large(weights=weights)

    # Adapt each SSDLite classification head block from 91 COCO classes -> 26 classes
    old_module_list = model.head.classification_head.module_list
    new_module_list = nn.ModuleList()

    for block in old_module_list:
        # Each block is Sequential(depthwise+bn+relu, pointwise_conv2d)
        old_conv: nn.Conv2d = block[1]
        in_ch = old_conv.in_channels
        total_out = old_conv.out_channels
        num_anchors = total_out // 91

        new_conv = nn.Conv2d(
            in_ch,
            num_anchors * NUM_SSD_CLASSES,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=(old_conv.bias is not None),
        )
        # Copy exact pretrained weights for [bg] + 25 project COCO IDs per anchor
        with torch.no_grad():
            old_w = old_conv.weight.view(num_anchors, 91, in_ch, *old_conv.kernel_size)
            new_w = old_w[:, COCO_IDS_FOR_TRANSFER, :, :, :].contiguous()
            new_conv.weight.copy_(new_w.view(num_anchors * NUM_SSD_CLASSES, in_ch, *old_conv.kernel_size))
            if old_conv.bias is not None and new_conv.bias is not None:
                old_b = old_conv.bias.view(num_anchors, 91)
                new_b = old_b[:, COCO_IDS_FOR_TRANSFER].contiguous()
                new_conv.bias.copy_(new_b.view(num_anchors * NUM_SSD_CLASSES))

        new_module_list.append(nn.Sequential(block[0], new_conv))

    model.head.classification_head.module_list = new_module_list
    model.head.classification_head.num_classes = NUM_SSD_CLASSES
    model.head.classification_head.num_columns = NUM_SSD_CLASSES
    return model.to(device)


def compute_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)
    x1 = np.maximum(boxes1[:, None, 0], boxes2[None, :, 0])
    y1 = np.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
    x2 = np.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
    y2 = np.minimum(boxes1[:, None, 3], boxes2[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area1 = np.maximum(0.0, boxes1[:, 2] - boxes1[:, 0]) * np.maximum(0.0, boxes1[:, 3] - boxes1[:, 1])
    area2 = np.maximum(0.0, boxes2[:, 2] - boxes2[:, 0]) * np.maximum(0.0, boxes2[:, 3] - boxes2[:, 1])
    union = area1[:, None] + area2[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def compute_ap_101(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute standard COCO 101-point interpolated AP."""
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    trap_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(trap_fn(np.interp(x, mrec, mpre), x))


@torch.no_grad()
def evaluate_detector(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    score_floor: float = 0.05,
    cm_conf: float = 0.25,
    cm_iou: float = 0.45,
) -> dict:
    """Run real COCO-style evaluation (P, R, mAP@50, mAP@50-95, PR, F1, Confusion Matrix)."""
    # Compute val losses in train mode without grads
    model.train()
    val_cls_losses, val_reg_losses = [], []
    for imgs, targets in val_loader:
        imgs = [im.to(device) for im in imgs]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        loss_dict = model(imgs, targets)
        val_cls_losses.append(float(loss_dict["classification"].item()))
        val_reg_losses.append(float(loss_dict["bbox_regression"].item()))

    # Compute predictions in eval mode
    model.eval()
    t_inf0 = time.perf_counter()
    preds_all = []
    gts_all = []
    n_imgs = 0
    for imgs, targets in val_loader:
        imgs = [im.to(device) for im in imgs]
        outputs = model(imgs)
        for out, tgt in zip(outputs, targets):
            n_imgs += 1
            scores = out["scores"].cpu().numpy()
            keep = scores >= score_floor
            preds_all.append({
                "boxes": out["boxes"].cpu().numpy()[keep],
                "scores": scores[keep],
                "labels": out["labels"].cpu().numpy()[keep] - 1,  # 0..24
            })
            gts_all.append({
                "boxes": tgt["boxes"].numpy(),
                "labels": tgt["labels"].numpy() - 1,  # 0..24
            })
    inf_ms_per_img = (time.perf_counter() - t_inf0) * 1000.0 / max(1, n_imgs)

    iou_thresholds = np.linspace(0.50, 0.95, 10)
    per_class = []
    pr_curves_x = np.linspace(0, 1, 100)
    pr_matrix = []
    f1_matrix = []
    conf_grid = np.linspace(0.0, 1.0, 100)
    best_p_list, best_r_list = [], []

    for cid in range(NUM_CLASSES):
        # Gather all GT boxes for class cid
        gt_by_img = {}
        n_gt = 0
        for img_idx, gt in enumerate(gts_all):
            mask = gt["labels"] == cid
            boxes = gt["boxes"][mask]
            gt_by_img[img_idx] = boxes
            n_gt += len(boxes)

        # Gather all detections for class cid
        dets = []
        for img_idx, pr in enumerate(preds_all):
            mask = pr["labels"] == cid
            for box, sc in zip(pr["boxes"][mask], pr["scores"][mask]):
                dets.append((float(sc), img_idx, box))
        dets.sort(key=lambda x: x[0], reverse=True)

        if n_gt == 0:
            continue

        if len(dets) == 0:
            per_class.append({
                "class_id": cid,
                "name": CLASS_NAMES[cid],
                "precision": 0.0,
                "recall": 0.0,
                "map50": 0.0,
                "map50_95": 0.0,
            })
            pr_matrix.append(np.zeros_like(pr_curves_x))
            f1_matrix.append(np.zeros_like(conf_grid))
            best_p_list.append(0.0)
            best_r_list.append(0.0)
            continue

        det_scores = np.array([d[0] for d in dets], dtype=np.float32)
        ap_per_iou = []
        rec50 = np.zeros(len(dets), dtype=np.float32)
        pre50 = np.zeros(len(dets), dtype=np.float32)

        for t_idx, thr in enumerate(iou_thresholds):
            matched = {img_idx: np.zeros(len(boxes), dtype=bool) for img_idx, boxes in gt_by_img.items()}
            tp = np.zeros(len(dets), dtype=np.float32)
            fp = np.zeros(len(dets), dtype=np.float32)

            for d_idx, (_, img_idx, box) in enumerate(dets):
                gt_boxes = gt_by_img[img_idx]
                if len(gt_boxes) == 0:
                    fp[d_idx] = 1.0
                    continue
                ious = compute_iou_matrix(box[None, :], gt_boxes)[0]
                best_gt = int(np.argmax(ious))
                if ious[best_gt] >= thr and not matched[img_idx][best_gt]:
                    tp[d_idx] = 1.0
                    matched[img_idx][best_gt] = True
                else:
                    fp[d_idx] = 1.0

            cum_tp = np.cumsum(tp)
            cum_fp = np.cumsum(fp)
            recalls = cum_tp / float(n_gt)
            precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)
            ap_per_iou.append(compute_ap_101(recalls, precisions))

            if t_idx == 0:
                rec50 = recalls
                pre50 = precisions

        # Smooth monotone PR curve for plotting
        mrec = np.concatenate(([0.0], rec50, [1.0]))
        mpre = np.concatenate(([1.0], pre50, [0.0]))
        mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
        pr_matrix.append(np.interp(pr_curves_x, mrec, mpre))

        # F1 curve over confidence thresholds at IoU=0.50
        f1_vals = 2.0 * (pre50 * rec50) / np.maximum(pre50 + rec50, 1e-9)
        best_idx = int(np.argmax(f1_vals))
        cls_p = float(pre50[best_idx])
        cls_r = float(rec50[best_idx])
        best_p_list.append(cls_p)
        best_r_list.append(cls_r)

        # Interpolate F1 onto conf_grid (det_scores is descending)
        f1_on_grid = np.interp(conf_grid, det_scores[::-1], f1_vals[::-1], left=f1_vals[-1], right=0.0)
        f1_matrix.append(f1_on_grid)

        per_class.append({
            "class_id": cid,
            "name": CLASS_NAMES[cid],
            "precision": round(cls_p, 4),
            "recall": round(cls_r, 4),
            "map50": round(float(ap_per_iou[0]), 4),
            "map50_95": round(float(np.mean(ap_per_iou)), 4),
        })

    # Overall mean F1 peak for P/R reporting
    f1_mean_curve = np.mean(np.stack(f1_matrix, axis=0), axis=0)
    pr_mean_curve = np.mean(np.stack(pr_matrix, axis=0), axis=0)

    overall_p = float(np.mean([c["precision"] for c in per_class])) if per_class else 0.0
    overall_r = float(np.mean([c["recall"] for c in per_class])) if per_class else 0.0
    overall_map50 = float(np.mean([c["map50"] for c in per_class])) if per_class else 0.0
    overall_map50_95 = float(np.mean([c["map50_95"] for c in per_class])) if per_class else 0.0

    # Confusion matrix (rows = Predicted, cols = True, last index = background)
    cm = np.zeros((NUM_CLASSES + 1, NUM_CLASSES + 1), dtype=np.int32)
    for pr, gt in zip(preds_all, gts_all):
        keep = pr["scores"] >= cm_conf
        p_boxes = pr["boxes"][keep]
        p_labels = pr["labels"][keep]
        g_boxes = gt["boxes"]
        g_labels = gt["labels"]

        matched_gt = set()
        if len(p_boxes) > 0 and len(g_boxes) > 0:
            iou_mat = compute_iou_matrix(p_boxes, g_boxes)
            pairs = []
            for pi in range(len(p_boxes)):
                for gi in range(len(g_boxes)):
                    if iou_mat[pi, gi] >= cm_iou:
                        pairs.append((float(iou_mat[pi, gi]), pi, gi))
            pairs.sort(reverse=True)
            matched_pred = set()
            for _, pi, gi in pairs:
                if pi in matched_pred or gi in matched_gt:
                    continue
                matched_pred.add(pi)
                matched_gt.add(gi)
                cm[int(p_labels[pi]), int(g_labels[gi])] += 1
            for pi in range(len(p_boxes)):
                if pi not in matched_pred:
                    cm[int(p_labels[pi]), NUM_CLASSES] += 1
        else:
            for pl in p_labels:
                cm[int(pl), NUM_CLASSES] += 1

        for gi in range(len(g_boxes)):
            if gi not in matched_gt:
                cm[NUM_CLASSES, int(g_labels[gi])] += 1

    return {
        "val_cls_loss": float(np.mean(val_cls_losses)) if val_cls_losses else 0.0,
        "val_reg_loss": float(np.mean(val_reg_losses)) if val_reg_losses else 0.0,
        "inf_ms_per_img": round(inf_ms_per_img, 2),
        "images_evaluated": n_imgs,
        "overall": {
            "precision": round(overall_p, 5),
            "recall": round(overall_r, 5),
            "map50": round(overall_map50, 5),
            "map50_95": round(overall_map50_95, 5),
        },
        "per_class": per_class,
        "pr_x": pr_curves_x,
        "pr_matrix": pr_matrix,
        "pr_mean": pr_mean_curve,
        "conf_grid": conf_grid,
        "f1_matrix": f1_matrix,
        "f1_mean": f1_mean_curve,
        "confusion_matrix": cm,
    }


def save_plots(history: List[dict], best_eval: dict, out_dir: Path) -> None:
    epochs = [h["epoch"] for h in history]

    # 1. Loss curves
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    axes[0].plot(epochs, [h["train/cls_loss"] for h in history], label="Train", color="#2563EB", linewidth=2)
    axes[0].plot(epochs, [h["val/cls_loss"] for h in history], label="Validation", color="#EA580C", linewidth=2, linestyle="--")
    axes[0].set_title("Classification Loss (Focal / CE)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend()
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    axes[1].plot(epochs, [h["train/box_loss"] for h in history], label="Train", color="#2563EB", linewidth=2)
    axes[1].plot(epochs, [h["val/box_loss"] for h in history], label="Validation", color="#EA580C", linewidth=2, linestyle="--")
    axes[1].set_title("Box Regression Loss (Smooth L1)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend()
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    fig.suptitle("SSD MobileNetV3 — Training vs Validation Loss Curves", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "loss_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Metrics curves
    fig2, ax2 = plt.subplots(figsize=(10, 5))
    for key, lbl, color in [
        ("metrics/precision(B)", "Precision", "#2563EB"),
        ("metrics/recall(B)", "Recall", "#0D9488"),
        ("metrics/mAP50(B)", "mAP@50", "#7C3AED"),
        ("metrics/mAP50-95(B)", "mAP@50-95", "#DC2626"),
    ]:
        ax2.plot(epochs, [h[key] for h in history], label=lbl, color=color, linewidth=2.2, marker="o", markersize=4)
    ax2.set_title("SSD MobileNetV3 — Validation Metrics Across Epochs", fontsize=13, fontweight="bold", pad=12)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score (0.0 – 1.0)")
    ax2.set_ylim(0, 1.02)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", frameon=True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    fig2.tight_layout()
    fig2.savefig(out_dir / "metrics_curves.png", dpi=150)
    plt.close(fig2)

    # 3. PR curve
    fig3, ax3 = plt.subplots(figsize=(8.5, 6))
    for row in best_eval["pr_matrix"]:
        ax3.plot(best_eval["pr_x"], row, color="#94A3B8", linewidth=0.8, alpha=0.55)
    ax3.plot(
        best_eval["pr_x"],
        best_eval["pr_mean"],
        color="#2563EB",
        linewidth=2.8,
        label=f"all classes {best_eval['overall']['map50']:.3f} mAP@0.5",
    )
    ax3.set_title("Precision-Recall Curve (SSD MobileNetV3)", fontsize=13, fontweight="bold")
    ax3.set_xlabel("Recall")
    ax3.set_ylabel("Precision")
    ax3.set_xlim(0, 1)
    ax3.set_ylim(0, 1.02)
    ax3.legend(loc="upper right", frameon=True)
    ax3.grid(True, linestyle="--", alpha=0.35)
    fig3.tight_layout()
    fig3.savefig(out_dir / "pr_curve.png", dpi=150)
    plt.close(fig3)

    # 4. F1 curve
    fig4, ax4 = plt.subplots(figsize=(8.5, 6))
    for row in best_eval["f1_matrix"]:
        ax4.plot(best_eval["conf_grid"], row, color="#94A3B8", linewidth=0.8, alpha=0.55)
    f1_mean = best_eval["f1_mean"]
    peak_i = int(np.argmax(f1_mean))
    ax4.plot(
        best_eval["conf_grid"],
        f1_mean,
        color="#0D9488",
        linewidth=2.8,
        label=f"all classes {f1_mean[peak_i]:.2f} at {best_eval['conf_grid'][peak_i]:.3f}",
    )
    ax4.set_title("F1-Confidence Curve (SSD MobileNetV3)", fontsize=13, fontweight="bold")
    ax4.set_xlabel("Confidence")
    ax4.set_ylabel("F1")
    ax4.set_xlim(0, 1)
    ax4.set_ylim(0, 1.02)
    ax4.legend(loc="upper right", frameon=True)
    ax4.grid(True, linestyle="--", alpha=0.35)
    fig4.tight_layout()
    fig4.savefig(out_dir / "f1_curve.png", dpi=150)
    plt.close(fig4)

    # 5. Confusion matrices (normalized + raw)
    cm = best_eval["confusion_matrix"].astype(np.float32)
    col_sums = cm.sum(axis=0, keepdims=True)
    cm_norm = np.divide(cm, np.maximum(col_sums, 1e-9))
    tick_labels = CLASS_NAMES + ["background"]

    for mat, title, fname, fmt in [
        (cm_norm, "Confusion Matrix Normalized (SSD MobileNetV3)", "confusion_matrix.png", ".2f"),
        (best_eval["confusion_matrix"], "Confusion Matrix (Raw Counts — SSD MobileNetV3)", "confusion_matrix_raw.png", "d"),
    ]:
        fig5, ax5 = plt.subplots(figsize=(12, 10))
        im = ax5.imshow(mat, interpolation="nearest", cmap="Blues")
        fig5.colorbar(im, ax=ax5, fraction=0.04, pad=0.03)
        ax5.set_xticks(range(len(tick_labels)))
        ax5.set_yticks(range(len(tick_labels)))
        ax5.set_xticklabels(tick_labels, rotation=90, fontsize=8)
        ax5.set_yticklabels(tick_labels, fontsize=8)
        ax5.set_xlabel("True", fontsize=11, fontweight="bold")
        ax5.set_ylabel("Predicted", fontsize=11, fontweight="bold")
        ax5.set_title(title, fontsize=13, fontweight="bold", pad=12)
        thresh = mat.max() * 0.55 if mat.max() > 0 else 0.5
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                if val > 0:
                    ax5.text(
                        j, i, format(val, fmt),
                        ha="center", va="center",
                        fontsize=6,
                        color="white" if val > thresh else "#0F172A",
                    )
        fig5.tight_layout()
        fig5.savefig(out_dir / fname, dpi=140)
        plt.close(fig5)

    # 6. Per-class mAP bar chart
    sorted_cls = sorted(best_eval["per_class"], key=lambda x: x["map50"])
    names = [x["name"] for x in sorted_cls]
    vals50 = [x["map50"] for x in sorted_cls]
    vals5095 = [x["map50_95"] for x in sorted_cls]
    fig6, ax6 = plt.subplots(figsize=(10.5, 8.2))
    y = range(len(names))
    ax6.barh(y, vals50, color="#2563EB", alpha=0.88, label="mAP@50")
    ax6.barh(y, vals5095, color="#0D9488", alpha=0.92, label="mAP@50-95")
    ax6.set_yticks(list(y))
    ax6.set_yticklabels(names, fontsize=9)
    ax6.set_xlim(0, 1.08)
    ax6.set_xlabel("Average Precision Score", fontsize=11, fontweight="bold")
    ax6.set_title("Per-Class Detection Performance (SSD MobileNetV3)", fontsize=13, fontweight="bold", pad=12)
    ax6.legend(loc="lower right", frameon=True)
    ax6.grid(axis="x", linestyle="--", alpha=0.35)
    ax6.spines["top"].set_visible(False)
    ax6.spines["right"].set_visible(False)
    for idx, v in enumerate(vals50):
        ax6.text(v + 0.012, idx, f"{v:.3f}", va="center", fontsize=8, color="#1E293B")
    fig6.tight_layout()
    fig6.savefig(out_dir / "per_class_map.png", dpi=150)
    plt.close(fig6)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune SSD MobileNetV3-Large on COCO25.")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "datasets" / "coco25")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "models" / "registry" / "ssd_mobilenet_coco25")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )

    train_ds = YoloFormatDetectionDataset(
        args.data_dir / "train" / "images", args.data_dir / "train" / "labels"
    )
    val_ds = YoloFormatDetectionDataset(
        args.data_dir / "val" / "images", args.data_dir / "val" / "labels"
    )
    test_count = sum(
        1 for p in (args.data_dir / "test" / "images").iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    if len(train_ds) == 0 or len(val_ds) == 0:
        print("ERROR: Missing real dataset images in datasets/coco25/.")
        sys.exit(1)

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=0, collate_fn=collate_fn)

    print("=" * 70)
    print("SSD MobileNetV3-Large Training (SSDLite320)")
    print("=" * 70)
    print(f"Device       : {device}")
    print(f"Train images : {len(train_ds)} | Val images: {len(val_ds)} | Test images: {test_count}")
    print(f"Epochs       : {args.epochs} | Batch: {args.batch} | LR: {args.lr}")
    print(f"Classes      : {NUM_CLASSES} (+ background = {NUM_SSD_CLASSES})")
    print("=" * 70)

    started_at = datetime.now(timezone.utc).isoformat()
    model = build_transfer_ssdlite(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded SSDLite320 MobileNetV3-Large ({total_params:,} parameters, COCO->25 head transferred)")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_pt = args.out_dir / "best.pt"

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    history: List[dict] = []
    best_score = (-1.0, -1.0)
    best_eval: dict | None = None

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        cls_losses, reg_losses = [], []
        for imgs, targets in train_loader:
            imgs = [im.to(device) for im in imgs]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss_dict = model(imgs, targets)
            loss = loss_dict["classification"] + loss_dict["bbox_regression"]
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            cls_losses.append(float(loss_dict["classification"].item()))
            reg_losses.append(float(loss_dict["bbox_regression"].item()))

        scheduler.step()
        ev = evaluate_detector(model, val_loader, device)
        elapsed = time.perf_counter() - t0

        tr_cls = float(np.mean(cls_losses))
        tr_reg = float(np.mean(reg_losses))
        ov = ev["overall"]
        row = {
            "epoch": epoch,
            "train/cls_loss": round(tr_cls, 5),
            "train/box_loss": round(tr_reg, 5),
            "val/cls_loss": round(ev["val_cls_loss"], 5),
            "val/box_loss": round(ev["val_reg_loss"], 5),
            "metrics/precision(B)": ov["precision"],
            "metrics/recall(B)": ov["recall"],
            "metrics/mAP50(B)": ov["map50"],
            "metrics/mAP50-95(B)": ov["map50_95"],
        }
        history.append(row)

        print(
            f"Epoch {epoch}/{args.epochs} ({elapsed:.1f}s) | "
            f"loss(cls/box)={tr_cls:.3f}/{tr_reg:.3f} | "
            f"val_loss={ev['val_cls_loss']:.3f}/{ev['val_reg_loss']:.3f} | "
            f"P={ov['precision']*100:.2f}% R={ov['recall']*100:.2f}% "
            f"mAP50={ov['map50']*100:.2f}% mAP50-95={ov['map50_95']*100:.2f}%"
        )

        score = (ov["map50"], ov["map50_95"])
        if score >= best_score:
            best_score = score
            best_eval = ev
            torch.save(
                {
                    "arch": "ssdlite320_mobilenet_v3_large",
                    "num_classes": NUM_CLASSES,
                    "class_names": CLASS_NAMES,
                    "state_dict": model.state_dict(),
                },
                best_pt,
            )

    finished_at = datetime.now(timezone.utc).isoformat()
    assert best_eval is not None

    save_plots(history, best_eval, args.out_dir)

    metadata = {
        "is_custom_trained": True,
        "base_model": "ssdlite320_mobilenet_v3_large",
        "architecture": "SSD MobileNetV3",
        "framework": "torchvision",
        "weights_path": str(best_pt),
        "run_dir": str(args.out_dir),
        "num_classes": NUM_CLASSES,
        "class_names": CLASS_NAMES,
        "epochs_requested": args.epochs,
        "imgsz": 320,
        "batch_size": args.batch,
        "learning_rate": args.lr,
        "device_used": str(device),
        "parameters": total_params,
        "inference_ms_per_img": best_eval["inf_ms_per_img"],
        "dataset_counts": {
            "train": len(train_ds),
            "val": len(val_ds),
            "test": test_count,
        },
        "started_at": started_at,
        "finished_at": finished_at,
        "final_val_metrics": {
            "metrics/precision(B)": best_eval["overall"]["precision"],
            "metrics/recall(B)": best_eval["overall"]["recall"],
            "metrics/mAP50(B)": best_eval["overall"]["map50"],
            "metrics/mAP50-95(B)": best_eval["overall"]["map50_95"],
        },
    }
    (args.out_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    metrics_payload = {
        "evaluated_at": finished_at,
        "weights_path": str(best_pt),
        "split": "val",
        "images_evaluated": best_eval["images_evaluated"],
        "device_used": str(device),
        "overall": best_eval["overall"],
        "per_class": best_eval["per_class"],
        "history": history,
        "artifacts": {
            "loss_curves": "/api/models/artifact/ssd_mobilenet_coco25/loss_curves.png",
            "metrics_curves": "/api/models/artifact/ssd_mobilenet_coco25/metrics_curves.png",
            "per_class_map": "/api/models/artifact/ssd_mobilenet_coco25/per_class_map.png",
            "confusion_matrix": "/api/models/artifact/ssd_mobilenet_coco25/confusion_matrix.png",
            "pr_curve": "/api/models/artifact/ssd_mobilenet_coco25/pr_curve.png",
        },
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print("\n" + "=" * 60)
    print("SSD MobileNetV3-Large BEST EVALUATION RESULTS")
    print("=" * 60)
    ov = best_eval["overall"]
    print(f"Precision  : {ov['precision']:.4f} ({ov['precision']*100:.2f}%)")
    print(f"Recall     : {ov['recall']:.4f} ({ov['recall']*100:.2f}%)")
    print(f"mAP@50     : {ov['map50']:.4f} ({ov['map50']*100:.2f}%)")
    print(f"mAP@50-95  : {ov['map50_95']:.4f} ({ov['map50_95']*100:.2f}%)")
    print(f"Speed      : {best_eval['inf_ms_per_img']:.1f} ms/image on {device}")
    print(f"Saved to   : {args.out_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
