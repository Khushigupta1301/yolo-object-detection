# Multi-Class Object Detection (YOLO11n / YOLOv8n / SSD MobileNetV3)

A complete, beginner-friendly academic AI/ML web application that detects, localizes, labels, and counts **25 object categories** derived from **Microsoft COCO 2017** across **images**, **uploaded videos**, and **live webcam streams**.

> **Academic Integrity Notice:** This project **never** uses fake images, synthetic labels, or fabricated performance metrics. The performance dashboard stays clearly marked as **"Not Evaluated Yet"** until real training (`ml\train.py`) and evaluation (`ml\evaluate.py`) complete.

---

## 1. Project Folder Structure

```text
yolo-object-detection/
├── configs/
│   └── data.yaml                     # 25-class YOLO dataset configuration
├── datasets/
│   ├── coco25/                       # Place your REAL YOLO-format dataset here
│   │   ├── train/ (images/ + labels/)
│   │   ├── val/   (images/ + labels/)
│   │   └── test/  (images/ + labels/)
│   └── difficult_conditions/         # Genuinely labelled challenging test images
│       ├── daytime/          (images/ + labels/)
│       ├── nighttime/        (images/ + labels/)
│       ├── blurry/           (images/ + labels/)
│       └── different_angles/ (images/ + labels/)
├── ml/
│   ├── classes.py                    # Single source of truth for the 25 classes
│   ├── prepare_coco_subset.py        # Converts raw COCO 2017 JSON -> YOLO 25-class
│   ├── validate_dataset.py           # Checks images, labels, class IDs & draws distribution chart
│   ├── train.py                      # Trains YOLOv8 or YOLO11 & saves models/best.pt
│   ├── evaluate.py                   # Real P/R/mAP50/mAP50-95, loss curves, confusion matrix & PR curve
│   ├── evaluate_conditions.py        # Evaluates genuinely labelled difficult conditions
│   └── predict.py                    # Standalone CLI inference (image / video / webcam)
├── models/                           # Trained weights (best.pt) saved here after training
├── runs/                             # Real training & evaluation outputs saved here
├── backend/
│   ├── config.py                     # Paths & settings
│   ├── database.py                   # SQLite detection history persistence
│   ├── detector.py                   # YOLO inference + H.264 video encoding
│   ├── schemas.py                    # Pydantic API schemas
│   └── main.py                       # FastAPI server & REST endpoints
├── frontend/
│   ├── package.json
│   ├── vite.config.js                # Proxies /api -> FastAPI (127.0.0.1:8000)
│   └── src/                          # React.js modern academic dashboard
├── requirements.txt
└── README.md
```

---

## 2. Supported 25 Classes (Exact Order in `configs/data.yaml`)

| ID | Class Name | COCO 2017 ID | ID | Class Name | COCO 2017 ID |
|---:|---|---:|---:|---|---:|
| 0 | Person | 1 | 13 | Dog | 18 |
| 1 | Bicycle | 2 | 14 | Horse | 19 |
| 2 | Car | 3 | 15 | Sheep | 20 |
| 3 | Motorcycle | 4 | 16 | Cow | 21 |
| 4 | Airplane | 5 | 17 | Bottle | 44 |
| 5 | Bus | 6 | 18 | Chair | 62 |
| 6 | Train | 7 | 19 | Couch | 63 |
| 7 | Truck | 8 | 20 | Laptop | 73 |
| 8 | Boat | 9 | 21 | Cell Phone | 77 |
| 9 | Traffic Light | 10 | 22 | Book | 84 |
| 10 | Stop Sign | 13 | 23 | Umbrella | 28 |
| 11 | Bird | 16 | 24 | Backpack | 27 |
| 12 | Cat | 17 | | | |

---

## 3. First-Time Installation (Windows PowerShell + VS Code)

Open this project folder in **VS Code**, then open a **PowerShell** terminal (`Terminal → New Terminal`).

### Step 3.1: Verify Python and Node.js

```powershell
python --version
node --version
npm --version
```

### Step 3.2: Create & Activate a Python Virtual Environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

> If PowerShell blocks script execution, run this once and retry activation:
> ```powershell
> Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
> ```

### Step 3.3: Install Python Packages

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

*(Optional — If you have an **NVIDIA GPU**, install the CUDA build of PyTorch first from [https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/), then run `pip install -r requirements.txt`.)*

### Step 3.4: Install Frontend (React.js) Packages

```powershell
cd frontend
npm install
cd ..
```

---

## 4. Setting Up Your Real 25-Class Dataset

### Option A: You already have a YOLO-format 25-class dataset
Copy your real folders into:
- `datasets/coco25/train/images/` and `datasets/coco25/train/labels/`
- `datasets/coco25/val/images/` and `datasets/coco25/val/labels/`
- `datasets/coco25/test/images/` and `datasets/coco25/test/labels/`

Make sure class IDs match `0`–`24` in `configs/data.yaml`.

### Option B: Convert Official Microsoft COCO 2017 JSON + Images
1. Download from [https://cocodataset.org/#download](https://cocodataset.org/#download):
   - `train2017.zip` → extract into `datasets/raw_coco/train2017/`
   - `val2017.zip` → extract into `datasets/raw_coco/val2017/`
   - `annotations_trainval2017.zip` → extract into `datasets/raw_coco/annotations/`
2. Run the converter:
```powershell
python ml\prepare_coco_subset.py --coco-dir datasets\raw_coco --output-dir datasets\coco25
```
*(Tip for CPU laptops: add `--max-train 3000 --max-val 500 --max-test 500` to create a smaller **real** subset for faster experiments, or `--copy-mode hardlink` to save disk space.)*

### Step 4.1: Validate Your Dataset (Always Do This!)

```powershell
python ml\validate_dataset.py --data configs\data.yaml
```

This checks every image/label pair, verifies bounding-box syntax & bounds, writes `runs/evaluation/dataset_validation.json`, and generates the real Matplotlib chart `runs/evaluation/class_distribution.png`.

---

## 5. Training YOLOv8 / YOLO11

### Option 1: Train Locally (Windows PowerShell)

```powershell
# Recommended default: YOLO11 Nano
python ml\train.py --model yolo11n.pt --epochs 50 --imgsz 640 --batch 16

# Or train YOLOv8 Nano
python ml\train.py --model yolov8n.pt --epochs 50 --imgsz 640 --batch 16

# Quick CPU smoke test (verifies pipeline works before full training)
python ml\train.py --model yolo11n.pt --epochs 3 --imgsz 416 --batch 4 --device cpu
```

When training finishes:
- Best weights are automatically saved to `models/best.pt`.
- Real training configuration & final metrics are saved to `models/model_metadata.json`.

### Option 2: Train Faster on Google Colab (Free T4 GPU)
If your laptop has no NVIDIA GPU:
1. Upload `datasets/coco25` (zipped) and `configs/data.yaml` to Google Drive.
2. In Colab, set **Runtime → Change runtime type → T4 GPU**.
3. Run:
   ```python
   !pip install ultralytics
   from ultralytics import YOLO
   model = YOLO("yolo11n.pt")
   model.train(data="data.yaml", epochs=50, imgsz=640, batch=16)
   ```
4. Download the trained `best.pt` into your local `models/best.pt` and download `results.csv` into `runs/detect/coco25_yolo/results.csv`.

---

## 6. Model Evaluation & Difficult Conditions Testing

### Step 6.1: Standard Evaluation (Precision, Recall, mAP, Loss, Confusion Matrix, PR Curve)

```powershell
python ml\evaluate.py --weights models\best.pt --split val
```

Use `--split test` to evaluate on your held-out test set:
```powershell
python ml\evaluate.py --weights models\best.pt --split test
```

All real outputs are saved inside `runs/evaluation/`:
- `metrics.json`
- `loss_curves.png`
- `metrics_curves.png`
- `per_class_map.png`
- `confusion_matrix.png`
- `pr_curve.png`

### Step 6.2: Difficult Conditions Evaluation

> Microsoft COCO 2017 does **not** come with verified daytime/nighttime/blurry labels.

Add genuinely labelled test images (matching `.txt` YOLO labels with class IDs `0`–`24`) into:
- `datasets/difficult_conditions/daytime/` (`images/` + `labels/`)
- `datasets/difficult_conditions/nighttime/` (`images/` + `labels/`)
- `datasets/difficult_conditions/blurry/` (`images/` + `labels/`)
- `datasets/difficult_conditions/different_angles/` (`images/` + `labels/`)

Then run:
```powershell
python ml\evaluate_conditions.py --weights models\best.pt
```

Empty folders are honestly skipped and marked **"Not Evaluated Yet"**.

---

## 7. Running the Full Web Application in VS Code

You need **two PowerShell terminals** open in VS Code.

### Terminal 1 — Start the FastAPI Backend

```powershell
.\venv\Scripts\Activate.ps1
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

- Backend API: `http://127.0.0.1:8000`
- Interactive Swagger Docs: `http://127.0.0.1:8000/docs`

### Terminal 2 — Start the React.js Frontend

```powershell
cd frontend
npm run dev
```

- Web App UI: `http://127.0.0.1:5173`

Open `http://127.0.0.1:5173` in Chrome or Edge.

> **Before Training Completes (UI Preview Mode):**
> When `models/best.pt` does not exist yet, the web app clearly displays **"Custom Model Not Trained Yet"**. If you want to test uploading images, videos, or your webcam immediately before your training finishes, click **"Load YOLO11n Preview"** in the top banner — this explicitly runs official pretrained COCO weights filtered to your 25 classes and visibly labels every result as **Preview Mode**. Once your custom `models/best.pt` exists, click **"Reload"** (or restart the backend) to switch to your real custom-trained model.

---

## 8. Standalone CLI Inference (Optional)

```powershell
# Detect objects in a single image
python ml\predict.py --source path\to\image.jpg --weights models\best.pt --save

# Detect objects in a video
python ml\predict.py --source path\to\video.mp4 --weights models\best.pt --save

# Live webcam via OpenCV (press 'q' to quit)
python ml\predict.py --source 0 --weights models\best.pt
```

---

## 9. Common Troubleshooting (Windows)

| Issue | Fix |
|---|---|
| `Activate.ps1 cannot be loaded` | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` in PowerShell. |
| `Cannot connect to FastAPI backend` | Ensure Terminal 1 (`uvicorn backend.main:app ...`) is running without errors on port `8000`. |
| `No real images found` | Check images are in `datasets/coco25/train/images/` (not nested one extra folder deep). |
| Video won't play in browser | Ensure `imageio-ffmpeg` is installed (`pip install imageio-ffmpeg`) so OpenCV `mp4v` is transcoded to H.264. |
| Webcam permission denied | Click the camera icon in Chrome/Edge address bar and allow camera access for `127.0.0.1:5173`. |
| Out of memory during training | Lower `--batch 4` or `--batch 8` and/or `--imgsz 416`. |
