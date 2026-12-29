# ============================================================
# REALVISION 2.0 — Unified Multi-Stage Production Dockerfile
# Builds React frontend + FastAPI multimodal backend into a
# single Linux container with FFmpeg/FFprobe & CPU PyTorch.
# ============================================================

# Stage 1: Build React + TypeScript + Vite frontend
FROM node:20-alpine AS frontend-builder
WORKDIR /web
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
# Empty base URL -> same-origin API requests in unified deployment
ENV VITE_API_BASE_URL=""
RUN npm run build

# Stage 2: Production Python backend with FFmpeg & compiled UI
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# System dependencies: FFmpeg/FFprobe, OpenCV runtime libs, libsndfile for soundfile
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libglib2.0-0 \
    libgomp1 \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY backend/requirements.txt ./requirements.txt
RUN pip install --upgrade pip && \
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install -r requirements.txt && \
    pip install "psycopg[binary]>=3.2.0,<4.0.0"

COPY backend/app ./app
COPY evaluation/metrics ./evaluation/metrics
COPY --from=frontend-builder /web/dist ./static

# Fetch official MIT-licensed YuNet 5-landmark face detector (232 KB) and verify SHA-256
RUN python -c "import hashlib, urllib.request; from pathlib import Path; p=Path('/app/app/ml/weights/face_detection_yunet_2023mar.onnx'); p.parent.mkdir(parents=True, exist_ok=True); urllib.request.urlretrieve('https://github.com/opencv/opencv_zoo/raw/refs/heads/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx', str(p)); h=hashlib.sha256(p.read_bytes()).hexdigest().upper(); assert h=='8F2383E4DD3CFBB4553EA8718107FC0423210DC964F9F4280604804ED2552FA4', f'YuNet SHA-256 mismatch: {h}'; print('YuNet verified:', h)"

RUN mkdir -p /app/data/storage /app/data/tmp /app/data/models_cache

ENV PORT=8000 \
    ENVIRONMENT=production \
    MODEL_DEVICE=cpu \
    STORAGE_LOCAL_DIR=/app/data/storage \
    TMP_DIR=/app/data/tmp \
    MODEL_WEIGHTS_PATH=/app/data/models_cache \
    EVAL_METRICS_DIR=/app/evaluation/metrics \
    STATIC_DIR=/app/static

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
