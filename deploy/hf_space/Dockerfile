# ============================================================
# REALVISION 2.0 — Hugging Face Spaces Docker Backend
# Target: CPU Basic (2 vCPU, 16 GB RAM, 50 GB ephemeral disk)
# Port: 7860 (mandatory HF Spaces default)
# ============================================================
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/data/models_cache \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1

# System dependencies: FFmpeg/FFprobe, OpenCV headless libs, libsndfile for audio
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libglib2.0-0 \
    libgomp1 \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Non-root user required by Hugging Face Spaces security policy
RUN useradd -m -u 1000 user
WORKDIR /app

COPY --chown=user:user requirements.txt ./requirements.txt
RUN pip install --upgrade pip && \
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install -r requirements.txt && \
    pip install "psycopg[binary]>=3.2.0,<4.0.0"

COPY --chown=user:user app ./app
COPY --chown=user:user evaluation/metrics ./evaluation/metrics

RUN mkdir -p /app/data/storage /app/data/tmp /app/data/models_cache && \
    chown -R user:user /app/data

USER user

ENV PORT=7860 \
    ENVIRONMENT=production \
    MODEL_DEVICE=cpu \
    INFERENCE_PRELOAD_ON_STARTUP=false \
    WORKSPACE_COOKIE_SAMESITE=none \
    WORKSPACE_COOKIE_SECURE=true \
    STORAGE_LOCAL_DIR=/app/data/storage \
    TMP_DIR=/app/data/tmp \
    MODEL_WEIGHTS_PATH=/app/data/models_cache \
    EVAL_METRICS_DIR=/app/evaluation/metrics

EXPOSE 7860

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
