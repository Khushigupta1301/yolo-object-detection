"""
FastAPI backend for Multi-Class Object Detection Using YOLOv8/YOLO11.

Run from the project root in Windows PowerShell:
  uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000

Interactive API docs:
  http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import json
import re
import shutil
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend import database
from backend.config import (
    ALLOWED_EVAL_ARTIFACTS,
    BEST_ONNX,
    BEST_WEIGHTS,
    COCO25_DIR,
    CONDITIONS_DIR,
    CORS_ORIGINS,
    DATA_YAML,
    DIFFICULT_DIR,
    EVAL_DIR,
    FRONTEND_DIST_DIR,
    MAX_IMAGE_MB,
    MAX_VIDEO_MB,
    MODEL_METADATA_PATH,
    MODELS_REGISTRY_DIR,
    OUTPUTS_DIR,
    SAMPLE_IMAGES_DIR,
    UPLOADS_DIR,
)
from backend.detector import YOLODetectorService
from ml.classes import (
    CLASS_CATEGORIES,
    CLASS_COLORS_HEX,
    CLASS_NAMES,
    DIFFICULT_CONDITIONS,
    IMAGE_EXTENSIONS,
    PROJECT_ID_TO_COCO_ID,
    VIDEO_EXTENSIONS,
)

database.init_db()
detector = YOLODetectorService()

app = FastAPI(
    title="Multi-Class Object Detection API (YOLOv8/YOLO11)",
    description="Academic 25-class COCO 2017 object detection API with training metrics & history.",
    version="1.0.0",
)

allow_wildcard = "*" in CORS_ORIGINS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if allow_wildcard else CORS_ORIGINS,
    allow_credentials=not allow_wildcard,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/api/files/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")
SAMPLE_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/api/files/samples", StaticFiles(directory=str(SAMPLE_IMAGES_DIR)), name="samples")


class LoadPreviewRequest(BaseModel):
    checkpoint: str = "yolo11n.pt"


class LoadWorldRequest(BaseModel):
    checkpoint: str = "yolov8s-worldv2.pt"
    classes: Optional[list[str]] = None


class UpdateWorldClassesRequest(BaseModel):
    classes: list[str]


class DetectSampleRequest(BaseModel):
    filename: str
    conf: float = 0.35
    allow_preview: bool = False


def _count_files(directory: Path, extensions: set) -> int:
    if not directory.exists():
        return 0
    return sum(1 for p in directory.iterdir() if p.is_file() and p.suffix.lower() in extensions)


def _count_txt_labels(directory: Path) -> int:
    if not directory.exists():
        return 0
    return sum(1 for p in directory.iterdir() if p.is_file() and p.suffix.lower() == ".txt")


def _safe_remove_output_url(url: Optional[str]) -> None:
    if not url:
        return
    prefix = "/api/files/outputs/"
    if url.startswith(prefix):
        filename = Path(url[len(prefix):]).name
        target = (OUTPUTS_DIR / filename).resolve()
        if target.parent == OUTPUTS_DIR.resolve() and target.exists():
            target.unlink(missing_ok=True)


def _collect_dataset_stats() -> dict:
    splits = {}
    total_images = 0
    total_labels = 0
    counts_from_summary = False
    for split in ["train", "val", "test"]:
        img_dir = COCO25_DIR / split / "images"
        lbl_dir = COCO25_DIR / split / "labels"
        n_img = _count_files(img_dir, IMAGE_EXTENSIONS)
        n_lbl = _count_txt_labels(lbl_dir)
        splits[split] = {
            "images": n_img,
            "labels": n_lbl,
            "images_dir": str(img_dir),
            "labels_dir": str(lbl_dir),
        }
        total_images += n_img
        total_labels += n_lbl

    # In slim Docker deployments raw dataset images are excluded; fall back to dataset_summary.json
    summary_path = COCO25_DIR / "dataset_summary.json"
    if total_images == 0 and summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            for split in ["train", "val", "test"]:
                n_img = int(((summary.get("splits") or {}).get(split) or {}).get("images", 0))
                splits[split]["images"] = n_img
                splits[split]["labels"] = n_img
                total_images += n_img
                total_labels += n_img
            if total_images > 0:
                counts_from_summary = True
        except Exception:
            pass

    validation_report = None
    val_path = EVAL_DIR / "dataset_validation.json"
    if val_path.exists():
        try:
            validation_report = json.loads(val_path.read_text(encoding="utf-8"))
        except Exception:
            validation_report = None

    difficult_status = []
    for cond in DIFFICULT_CONDITIONS:
        key = cond["key"]
        img_dir = DIFFICULT_DIR / key / "images"
        lbl_dir = DIFFICULT_DIR / key / "labels"
        difficult_status.append({
            **cond,
            "images": _count_files(img_dir, IMAGE_EXTENSIONS),
            "labels": _count_txt_labels(lbl_dir),
        })

    dist_chart = (EVAL_DIR / "class_distribution.png").exists()
    return {
        "source": "Microsoft COCO 2017 (Custom 25-Class YOLO Subset)",
        "data_yaml": str(DATA_YAML),
        "dataset_dir": str(COCO25_DIR),
        "num_classes": len(CLASS_NAMES),
        "total_images": total_images,
        "total_labels": total_labels,
        "dataset_present": total_images > 0,
        "counts_from_summary": counts_from_summary,
        "splits": splits,
        "validation_report": validation_report,
        "class_distribution_chart": "/api/eval/artifact/class_distribution.png" if dist_chart else None,
        "difficult_conditions_folders": difficult_status,
    }


@app.get("/api/health")
def health():
    return {"status": "ok", "model_mode": detector.model_mode}


@app.get("/api/classes")
def get_classes():
    classes = [
        {
            "id": i,
            "name": name,
            "coco_id": PROJECT_ID_TO_COCO_ID[i],
            "color": CLASS_COLORS_HEX[i],
        }
        for i, name in enumerate(CLASS_NAMES)
    ]
    return {"count": len(classes), "classes": classes, "categories": CLASS_CATEGORIES}


@app.get("/api/overview")
def get_overview():
    ds = _collect_dataset_stats()
    eval_ready = (EVAL_DIR / "metrics.json").exists()
    metrics_summary = None
    if eval_ready:
        try:
            metrics_summary = json.loads((EVAL_DIR / "metrics.json").read_text(encoding="utf-8")).get("overall")
        except Exception:
            metrics_summary = None

    return {
        "project_title": "Multi-Class Object Detection Using YOLOv8/YOLO11",
        "model": detector.get_status(),
        "dataset_summary": {
            "num_classes": len(CLASS_NAMES),
            "total_images": ds["total_images"],
            "dataset_present": ds["dataset_present"],
            "splits": {k: v["images"] for k, v in ds["splits"].items()},
        },
        "evaluation_ready": eval_ready,
        "overall_metrics": metrics_summary,
        "history_counts": database.count_records(),
    }


@app.get("/api/dataset-info")
def get_dataset_info():
    return _collect_dataset_stats()


@app.get("/api/model-info")
def get_model_info():
    return {
        **detector.get_status(),
        "supported_architectures": [
            {"id": "yolo11n.pt", "name": "YOLO11 Nano", "note": "Best-performing model (44.04% mAP@50) — fast & accurate."},
            {"id": "yolov8n.pt", "name": "YOLOv8 Nano", "note": "Lightweight classic YOLO baseline (40.38% mAP@50)."},
            {"id": "yolo11s.pt", "name": "YOLO11 Small", "note": "Higher accuracy, moderate compute."},
            {"id": "yolov8s.pt", "name": "YOLOv8 Small", "note": "Strong baseline accuracy."},
        ],
        "classes": CLASS_NAMES,
    }


@app.post("/api/model/load-preview")
def load_preview_model(req: LoadPreviewRequest):
    try:
        status = detector.load_pretrained_preview(req.checkpoint)
        return {
            "message": (
                f"Loaded official pretrained {req.checkpoint} filtered to the 25 project classes. "
                "NOTE: This is PREVIEW mode, not your custom-trained dataset model."
            ),
            "model": status,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/model/load-world")
def load_world_model(req: LoadWorldRequest):
    if detector._is_onnx_env():
        raise HTTPException(
            status_code=409,
            detail=(
                "YOLO-World requires PyTorch/CLIP and is disabled on the free 512 MB ONNX deployment. "
                "Use 'High-Accuracy 640px' or any of the 5 custom ONNX models instead."
            ),
        )
    try:
        status = detector.load_yolo_world(req.checkpoint, req.classes)
        return {
            "message": (
                f"Loaded open-vocabulary {req.checkpoint} with {status['num_classes']} custom classes "
                "(including Helicopter, Aircraft, Drone, Pen, Pencil, and your 25 project classes)."
            ),
            "model": status,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/model/world-classes")
def update_world_classes(req: UpdateWorldClassesRequest):
    try:
        status = detector.update_world_classes(req.classes)
        return {
            "message": f"Updated YOLO-World vocabulary to {status['num_classes']} classes.",
            "model": status,
        }
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/model/reload")
def reload_custom_model():
    loaded = detector.try_load_custom()
    return {
        "loaded_custom": loaded,
        "message": (
            "Loaded custom-trained model from models/best.pt."
            if loaded
            else "models/best.pt not found yet. Run `python ml\\train.py` first."
        ),
        "model": detector.get_status(),
    }


@app.post("/api/detect/image")
async def detect_image_endpoint(
    file: UploadFile = File(...),
    conf: float = Form(0.35),
    allow_preview: bool = Form(False),
):
    ext = Path(file.filename or "upload.jpg").suffix.lower()
    if ext not in IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported image format '{ext}'. Allowed: {sorted(IMAGE_EXTENSIONS)}",
        )

    raw = await file.read()
    if len(raw) > MAX_IMAGE_MB * 1024 * 1024:
        raise HTTPException(status_code=400, detail=f"Image exceeds {MAX_IMAGE_MB} MB limit.")

    uid = uuid.uuid4().hex[:12]
    upload_path = UPLOADS_DIR / f"{uid}{ext}"
    upload_path.write_bytes(raw)

    conf_clamped = max(0.05, min(0.95, float(conf)))
    try:
        res = detector.detect_image(
            upload_path,
            output_name=f"img_{uid}.jpg",
            conf=conf_clamped,
            allow_preview=allow_preview,
        )
    except RuntimeError as exc:
        upload_path.unlink(missing_ok=True)
        raise HTTPException(status_code=409, detail=str(exc))
    except Exception as exc:
        upload_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        upload_path.unlink(missing_ok=True)

    rec = database.add_record(
        detection_type="image",
        filename=file.filename or f"image{ext}",
        model_mode=res["model_mode"],
        model_name=res["model_name"],
        confidence_threshold=conf_clamped,
        total_objects=res["total_objects"],
        class_counts=res["class_counts"],
        inference_time_ms=res["inference_time_ms"],
        output_url=res["output_url"],
        thumbnail_url=res["output_url"],
        extra={"width": res["image_width"], "height": res["image_height"]},
    )

    return {"history_id": rec["id"], "filename": file.filename, **res}


@app.get("/api/sample-images")
def list_sample_images():
    manifest_path = SAMPLE_IMAGES_DIR / "manifest.json"
    if not manifest_path.exists():
        return {"count": 0, "images": []}
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return {"count": 0, "images": []}


@app.post("/api/detect/sample")
def detect_sample_endpoint(req: DetectSampleRequest):
    safe_name = Path(req.filename).name
    sample_path = (SAMPLE_IMAGES_DIR / safe_name).resolve()
    if sample_path.parent != SAMPLE_IMAGES_DIR.resolve() or not sample_path.is_file():
        raise HTTPException(status_code=404, detail=f"Sample image '{safe_name}' not found.")

    uid = uuid.uuid4().hex[:12]
    conf_clamped = max(0.05, min(0.95, float(req.conf)))
    try:
        res = detector.detect_image(
            sample_path,
            output_name=f"sample_{uid}.jpg",
            conf=conf_clamped,
            allow_preview=req.allow_preview,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    rec = database.add_record(
        detection_type="image",
        filename=f"sample:{safe_name}",
        model_mode=res["model_mode"],
        model_name=res["model_name"],
        confidence_threshold=conf_clamped,
        total_objects=res["total_objects"],
        class_counts=res["class_counts"],
        inference_time_ms=res["inference_time_ms"],
        output_url=res["output_url"],
        thumbnail_url=res["output_url"],
        extra={"width": res["image_width"], "height": res["image_height"], "sample": True},
    )
    return {"history_id": rec["id"], "filename": safe_name, **res}


@app.post("/api/detect/video")
async def detect_video_endpoint(
    file: UploadFile = File(...),
    conf: float = Form(0.35),
    allow_preview: bool = Form(False),
):
    ext = Path(file.filename or "upload.mp4").suffix.lower()
    if ext not in VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{ext}'. Allowed: {sorted(VIDEO_EXTENSIONS)}",
        )

    raw = await file.read()
    if len(raw) > MAX_VIDEO_MB * 1024 * 1024:
        raise HTTPException(status_code=400, detail=f"Video exceeds {MAX_VIDEO_MB} MB limit.")

    uid = uuid.uuid4().hex[:12]
    upload_path = UPLOADS_DIR / f"{uid}{ext}"
    upload_path.write_bytes(raw)

    conf_clamped = max(0.05, min(0.95, float(conf)))
    try:
        res = detector.detect_video(
            upload_path,
            stem_id=f"vid_{uid}",
            conf=conf_clamped,
            allow_preview=allow_preview,
        )
    except RuntimeError as exc:
        upload_path.unlink(missing_ok=True)
        raise HTTPException(status_code=409, detail=str(exc))
    except Exception as exc:
        upload_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        upload_path.unlink(missing_ok=True)

    rec = database.add_record(
        detection_type="video",
        filename=file.filename or f"video{ext}",
        model_mode=res["model_mode"],
        model_name=res["model_name"],
        confidence_threshold=conf_clamped,
        total_objects=res["peak_objects_in_frame"],
        class_counts=res["class_counts"],
        inference_time_ms=res["inference_time_ms"],
        output_url=res["output_url"],
        thumbnail_url=res["thumbnail_url"],
        extra={
            "frames_processed": res["frames_processed"],
            "fps": res["fps"],
            "duration_seconds": res["duration_seconds"],
            "total_detections_sum": res["total_detections_sum"],
            "peak_objects_in_frame": res["peak_objects_in_frame"],
        },
    )

    return {"history_id": rec["id"], "filename": file.filename, **res}


@app.post("/api/detect/frame")
async def detect_frame_endpoint(
    file: UploadFile = File(...),
    conf: float = Form(0.35),
    allow_preview: bool = Form(False),
):
    raw = await file.read()
    conf_clamped = max(0.05, min(0.95, float(conf)))
    try:
        return detector.detect_frame_bytes(raw, conf=conf_clamped, allow_preview=allow_preview)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/detect/webcam-snapshot")
async def detect_webcam_snapshot_endpoint(
    file: UploadFile = File(...),
    conf: float = Form(0.35),
    allow_preview: bool = Form(False),
):
    raw = await file.read()
    if len(raw) > MAX_IMAGE_MB * 1024 * 1024:
        raise HTTPException(status_code=400, detail=f"Snapshot exceeds {MAX_IMAGE_MB} MB limit.")

    uid = uuid.uuid4().hex[:12]
    upload_path = UPLOADS_DIR / f"cam_{uid}.jpg"
    upload_path.write_bytes(raw)

    conf_clamped = max(0.05, min(0.95, float(conf)))
    try:
        res = detector.detect_image(
            upload_path,
            output_name=f"cam_{uid}.jpg",
            conf=conf_clamped,
            allow_preview=allow_preview,
        )
    except RuntimeError as exc:
        upload_path.unlink(missing_ok=True)
        raise HTTPException(status_code=409, detail=str(exc))
    except Exception as exc:
        upload_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        upload_path.unlink(missing_ok=True)

    filename = f"webcam_snapshot_{uid}.jpg"
    rec = database.add_record(
        detection_type="webcam",
        filename=filename,
        model_mode=res["model_mode"],
        model_name=res["model_name"],
        confidence_threshold=conf_clamped,
        total_objects=res["total_objects"],
        class_counts=res["class_counts"],
        inference_time_ms=res["inference_time_ms"],
        output_url=res["output_url"],
        thumbnail_url=res["output_url"],
        extra={"width": res["image_width"], "height": res["image_height"]},
    )

    return {"history_id": rec["id"], "filename": filename, **res}


@app.get("/api/performance")
def get_performance():
    metrics_path = EVAL_DIR / "metrics.json"
    if not metrics_path.exists():
        return {
            "evaluated": False,
            "message": (
                "No real evaluation metrics exist yet. Train your model and run "
                "`python ml\\evaluate.py --weights models\\best.pt` to generate real "
                "Precision, Recall, mAP, loss curves, confusion matrix, and PR curve."
            ),
            "overall": None,
            "per_class": [],
            "history": [],
            "artifacts": {},
        }

    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    # Verify artifacts actually exist on disk
    artifacts = {}
    for key, fname in [
        ("loss_curves", "loss_curves.png"),
        ("metrics_curves", "metrics_curves.png"),
        ("per_class_map", "per_class_map.png"),
        ("confusion_matrix", "confusion_matrix.png"),
        ("confusion_matrix_raw", "confusion_matrix_raw.png"),
        ("pr_curve", "pr_curve.png"),
        ("f1_curve", "f1_curve.png"),
    ]:
        artifacts[key] = f"/api/eval/artifact/{fname}" if (EVAL_DIR / fname).exists() else None

    return {"evaluated": True, **data, "artifacts": artifacts}


_MODEL_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


def _safe_registry_dir(model_id: str) -> Path:
    if not _MODEL_ID_RE.match(model_id):
        raise HTTPException(status_code=400, detail="Invalid model ID.")
    target = (MODELS_REGISTRY_DIR / model_id).resolve()
    if target.parent != MODELS_REGISTRY_DIR.resolve() or not target.is_dir():
        raise HTTPException(status_code=404, detail=f"Registered model '{model_id}' not found.")
    return target


def _get_active_registry_id() -> Optional[str]:
    if MODEL_METADATA_PATH.exists():
        try:
            meta = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
            return meta.get("registry_id")
        except Exception:
            return None
    return None


@app.get("/api/models/comparison")
def get_model_comparison():
    comp_path = EVAL_DIR / "model_comparison.json"
    if not comp_path.exists():
        return {"available": False, "models": [], "comparison_chart": None}
    data = json.loads(comp_path.read_text(encoding="utf-8"))
    active_id = _get_active_registry_id() or data.get("active_model_id") or data.get("winner_id")
    chart_exists = (EVAL_DIR / "model_comparison.png").exists()
    data["active_model_id"] = active_id
    data["comparison_chart"] = "/api/eval/artifact/model_comparison.png" if chart_exists else None
    data["available"] = True
    return data


@app.get("/api/models/{model_id}/metrics")
def get_registered_model_metrics(model_id: str):
    mdir = _safe_registry_dir(model_id)
    metrics_path = mdir / "metrics.json"
    if not metrics_path.exists():
        raise HTTPException(status_code=404, detail=f"Metrics not found for '{model_id}'.")
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    artifacts = {}
    for key, fname in [
        ("loss_curves", "loss_curves.png"),
        ("metrics_curves", "metrics_curves.png"),
        ("per_class_map", "per_class_map.png"),
        ("confusion_matrix", "confusion_matrix.png"),
        ("confusion_matrix_raw", "confusion_matrix_raw.png"),
        ("pr_curve", "pr_curve.png"),
        ("f1_curve", "f1_curve.png"),
    ]:
        artifacts[key] = (
            f"/api/models/artifact/{model_id}/{fname}" if (mdir / fname).exists() else None
        )
    return {"evaluated": True, "model_id": model_id, **data, "artifacts": artifacts}


@app.get("/api/models/artifact/{model_id}/{filename}")
def get_registered_model_artifact(model_id: str, filename: str):
    if filename not in ALLOWED_EVAL_ARTIFACTS:
        raise HTTPException(status_code=404, detail="Artifact not found.")
    mdir = _safe_registry_dir(model_id)
    path = (mdir / filename).resolve()
    if path.parent != mdir or not path.exists():
        raise HTTPException(status_code=404, detail="Artifact has not been generated yet.")
    return FileResponse(str(path), media_type="image/png")


@app.post("/api/models/activate/{model_id}")
def activate_registered_model(model_id: str):
    mdir = _safe_registry_dir(model_id)
    src_weights = mdir / "best.pt"
    src_onnx = mdir / "best.onnx"
    if not src_weights.exists() and not src_onnx.exists():
        raise HTTPException(status_code=404, detail=f"Weights not found for '{model_id}'.")

    import os
    if os.getenv("USE_ONNX", "0").strip().lower() in {"1", "true", "yes"} and not src_onnx.exists():
        raise HTTPException(
            status_code=409,
            detail=(
                f"'{model_id}' does not have an ONNX export for the free 512 MB cloud tier. "
                "You can still inspect all of its charts/metrics here, or run it locally with PyTorch."
            ),
        )

    if src_weights.exists():
        shutil.copy2(src_weights, BEST_WEIGHTS)
    if src_onnx.exists():
        shutil.copy2(src_onnx, BEST_ONNX)

    comp_entry = None
    comp_path = EVAL_DIR / "model_comparison.json"
    if comp_path.exists():
        comp = json.loads(comp_path.read_text(encoding="utf-8"))
        for item in comp.get("models", []):
            if item.get("id") == model_id:
                comp_entry = item
                break
        comp["active_model_id"] = model_id
        comp_path.write_text(json.dumps(comp, indent=2), encoding="utf-8")

    meta = {}
    if (mdir / "model_metadata.json").exists():
        meta = json.loads((mdir / "model_metadata.json").read_text(encoding="utf-8"))
    meta.update({
        "weights_path": str(BEST_WEIGHTS),
        "registry_id": model_id,
        "model_label": comp_entry["label"] if comp_entry else model_id,
        "dataset_name": comp_entry["dataset_name"] if comp_entry else meta.get("dataset_name", ""),
        "selected_reason": (
            f"Activated from Model Comparison dashboard ({comp_entry['label']})"
            if comp_entry
            else f"Activated {model_id}"
        ),
    })
    MODEL_METADATA_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if (mdir / "metrics.json").exists():
        shutil.copy2(mdir / "metrics.json", EVAL_DIR / "metrics.json")
    for fname in (
        "loss_curves.png",
        "metrics_curves.png",
        "per_class_map.png",
        "confusion_matrix.png",
        "confusion_matrix_raw.png",
        "pr_curve.png",
        "f1_curve.png",
    ):
        src = mdir / fname
        if src.exists():
            shutil.copy2(src, EVAL_DIR / fname)

    detector.try_load_custom()
    return {
        "activated": True,
        "active_model_id": model_id,
        "message": f"Activated {meta.get('model_label', model_id)} as models/best.pt.",
        "model": detector.get_status(),
    }


@app.get("/api/difficult-conditions")
def get_difficult_conditions():
    report_path = CONDITIONS_DIR / "conditions_metrics.json"
    chart_exists = (CONDITIONS_DIR / "conditions_comparison.png").exists()

    if report_path.exists():
        data = json.loads(report_path.read_text(encoding="utf-8"))
        # Attach live image counts so UI stays accurate
        for item in data.get("conditions", []):
            key = item["key"]
            item["current_images"] = _count_files(DIFFICULT_DIR / key / "images", IMAGE_EXTENSIONS)
            item["current_labels"] = _count_txt_labels(DIFFICULT_DIR / key / "labels")
        data["comparison_chart"] = "/api/eval/conditions-chart" if chart_exists else None
        data["report_exists"] = True
        return data

    fallback_conditions = []
    for cond in DIFFICULT_CONDITIONS:
        key = cond["key"]
        imgs = _count_files(DIFFICULT_DIR / key / "images", IMAGE_EXTENSIONS)
        lbls = _count_txt_labels(DIFFICULT_DIR / key / "labels")
        fallback_conditions.append({
            **cond,
            "status": "not_evaluated",
            "reason": (
                "Add genuinely labelled test images & YOLO .txt labels, then run "
                "`python ml\\evaluate_conditions.py --weights models\\best.pt`."
            ),
            "images_count": imgs,
            "instances_count": 0,
            "current_images": imgs,
            "current_labels": lbls,
            "metrics": None,
        })

    return {
        "report_exists": False,
        "evaluated_at": None,
        "evaluated_count": 0,
        "total_conditions": len(fallback_conditions),
        "comparison_chart": None,
        "conditions": fallback_conditions,
    }


@app.get("/api/eval/artifact/{filename}")
def get_eval_artifact(filename: str):
    if filename not in ALLOWED_EVAL_ARTIFACTS:
        raise HTTPException(status_code=404, detail="Artifact not found.")
    path = EVAL_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Artifact has not been generated yet.")
    return FileResponse(str(path), media_type="image/png")


@app.get("/api/eval/conditions-chart")
def get_conditions_chart():
    path = CONDITIONS_DIR / "conditions_comparison.png"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Difficult conditions chart not generated yet.")
    return FileResponse(str(path), media_type="image/png")


@app.get("/api/history")
def get_history(type: Optional[str] = Query(default=None)):
    records = database.list_records(detection_type=type)
    return {"count": len(records), "records": records}


@app.delete("/api/history/{record_id}")
def delete_history_item(record_id: int):
    rec = database.delete_record(record_id)
    if not rec:
        raise HTTPException(status_code=404, detail="History record not found.")
    _safe_remove_output_url(rec.get("output_url"))
    _safe_remove_output_url(rec.get("thumbnail_url"))
    return {"deleted": True, "id": record_id}


@app.delete("/api/history")
def clear_history():
    records = database.clear_all_records()
    for rec in records:
        _safe_remove_output_url(rec.get("output_url"))
        _safe_remove_output_url(rec.get("thumbnail_url"))
    return {"cleared": len(records)}


# Serve the built React frontend when frontend/dist exists (single-container deployment)
if FRONTEND_DIST_DIR.exists():
    assets_dir = FRONTEND_DIST_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found.")
        candidate = (FRONTEND_DIST_DIR / full_path).resolve()
        if full_path and candidate.is_file() and FRONTEND_DIST_DIR.resolve() in candidate.parents:
            return FileResponse(str(candidate))
        return FileResponse(str(FRONTEND_DIST_DIR / "index.html"))
