# Trained Models Directory

After running actual training (`python ml\train.py`), the best checkpoint is automatically copied here as:

- `models/best.pt` — Your custom-trained 25-class YOLOv8/YOLO11 weights
- `models/model_metadata.json` — Real training configuration, timestamps, and final metrics summary

Until `models/best.pt` exists, the web application will clearly report **"Custom Model Not Trained Yet"** and will never claim to be trained.
