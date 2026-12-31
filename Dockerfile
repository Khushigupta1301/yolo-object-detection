# Stage 1: Build React frontend
FROM node:22-alpine AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci || npm install
COPY frontend/ ./
RUN npm run build

# Stage 2: Lightweight FastAPI + ONNX Runtime backend (fits Render Free 512 MB RAM)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000 \
    DATA_DIR=/tmp/data \
    USE_ONNX=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

# Minimal OS libraries required by OpenCV headless & video transcoding
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-deploy.txt ./
RUN pip install --upgrade pip && pip install -r requirements-deploy.txt

COPY backend ./backend
COPY ml ./ml
COPY configs ./configs
COPY datasets ./datasets
COPY models ./models
COPY runs/evaluation ./runs/evaluation
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

RUN mkdir -p /tmp/data/uploads /tmp/data/outputs && \
    chmod -R 777 /tmp/data /app/models /app/runs/evaluation

EXPOSE 8000

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
