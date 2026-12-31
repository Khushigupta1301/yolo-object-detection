# Free Deployment Guide — Multi-Class Object Detection

This project is pre-configured for **100% FREE deployment** on **Render Free Tier** (`$0/month`, **512 MB RAM**, **no credit card required**).

## How It Fits Inside 512 MB RAM
All **5 trained models** (`YOLO11n`, `YOLOv8n`, `SSD MobileNetV3-Large`, `VOC 2007`, and `Combined`) are exported to compact **ONNX** files (~10 MB each):
- `models/best.onnx` (active winner: `YOLO11n — COCO 2017`)
- `models/registry/*/best.onnx`

In production (`USE_ONNX=1`), the Docker container installs only **`onnxruntime` + `opencv-python-headless` + `fastapi` + `uvicorn`** (zero PyTorch / Torchvision / Ultralytics overhead), keeping RAM usage comfortably inside **512 MB** while preserving:
- Image uploads & all **24 built-in held-out test photos**
- Video detection & webcam detection
- All **5 switchable models** & real evaluation charts (Loss, Metrics, Confusion Matrix, PR Curve, Per-Class mAP, 5-Model Comparison)
- Detection history (resets on container sleep/restart on the free tier)

---

## One-Click Deploy on Render (Free Tier)

1. Push this repository to GitHub (regular Git blobs — **no Git LFS required**, because every `.onnx`, `.pt`, and `.png` file is well under GitHub's 100 MB limit).
2. Open [https://dashboard.render.com](https://dashboard.render.com) and sign in with GitHub.
3. Click **New → Blueprint** (or **New → Web Service**).
4. Select your repository — Render automatically detects **`render.yaml`** (`runtime: docker`, `plan: free`, `healthCheckPath: /api/health`, `USE_ONNX=1`).
5. Click **Apply** and wait ~3–5 minutes for the Docker build to finish.
6. Your live public URL will be `https://<service-name>.onrender.com`.

> **Tip for Graders / Live Demos:** Render's free tier spins down after 15 minutes of inactivity. Open your live link ~1 minute before presenting so it wakes up cleanly.

---

## Local Testing in ONNX Mode

```powershell
$env:USE_ONNX = "1"
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Without `USE_ONNX=1`, local runs use PyTorch/Ultralytics/Torchvision directly (including optional YOLO-World open-vocabulary mode).
