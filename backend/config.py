"""Central configuration and filesystem paths for the FastAPI backend."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
CONFIGS_DIR = PROJECT_ROOT / "configs"
DATA_YAML = CONFIGS_DIR / "data.yaml"

DATASETS_DIR = PROJECT_ROOT / "datasets"
COCO25_DIR = DATASETS_DIR / "coco25"
DIFFICULT_DIR = DATASETS_DIR / "difficult_conditions"

MODELS_DIR = PROJECT_ROOT / "models"
MODELS_REGISTRY_DIR = MODELS_DIR / "registry"
BEST_WEIGHTS = MODELS_DIR / "best.pt"
BEST_ONNX = MODELS_DIR / "best.onnx"
PRETRAINED_ONNX = MODELS_DIR / "yolo11n_coco_640.onnx"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

RUNS_DIR = PROJECT_ROOT / "runs"
EVAL_DIR = RUNS_DIR / "evaluation"
CONDITIONS_DIR = RUNS_DIR / "conditions"

# Optional persistent DATA_DIR for cloud deployments (e.g., Render/Railway volume mount)
_data_dir_env = os.getenv("DATA_DIR")
DATA_DIR = Path(_data_dir_env).resolve() if _data_dir_env else BACKEND_DIR

UPLOADS_DIR = DATA_DIR / "uploads"
OUTPUTS_DIR = DATA_DIR / "outputs"
SAMPLE_IMAGES_DIR = BACKEND_DIR / "sample_images"
DB_PATH = Path(os.getenv("DB_PATH", str(DATA_DIR / "history.db"))).resolve()
FRONTEND_DIST_DIR = PROJECT_ROOT / "frontend" / "dist"

# Comma-separated allowed CORS origins (defaults to local Vite / React dev servers)
_cors_env = os.getenv("CORS_ORIGINS", "")
CORS_ORIGINS = [o.strip() for o in _cors_env.split(",") if o.strip()] or [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

# Ensure runtime directories exist
DB_PATH.parent.mkdir(parents=True, exist_ok=True)
for folder in (UPLOADS_DIR, OUTPUTS_DIR, MODELS_DIR, EVAL_DIR, CONDITIONS_DIR):
    folder.mkdir(parents=True, exist_ok=True)

ALLOWED_EVAL_ARTIFACTS = {
    "loss_curves.png",
    "metrics_curves.png",
    "per_class_map.png",
    "confusion_matrix.png",
    "confusion_matrix_raw.png",
    "pr_curve.png",
    "f1_curve.png",
    "class_distribution.png",
    "model_comparison.png",
}

DEFAULT_CONF_THRESHOLD = 0.35
MAX_IMAGE_MB = 20
MAX_VIDEO_MB = 150
