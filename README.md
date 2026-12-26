# TRUEPIXEL

**Explainable AI for Image & Video Authenticity Analysis**  
*Detect. Localize. Explain. Verify.*

**Team:** Null Pointer

---

## Overview

TRUEPIXEL combines specialized neural detectors, gradient-based explainability, classical digital image forensics, and sampled video timeline analysis inside a minimal, production-oriented workspace.

It addresses four questions:
1. **WHAT** is suspicious? — Specialized AI-generated & facial deepfake detection.
2. **WHERE** is it suspicious? — ViT gradient-weighted patch attribution, CNN Grad-CAM (`conv_head`), ELA, and noise-residual maps.
3. **WHEN** is it suspicious? — Sampled frame analysis aggregated into clickable timeline intervals.
4. **WHY** is it suspicious? — Evidence-grounded, deterministic explanations with explicit uncertainty and limitations.

> **Important:** TRUEPIXEL reports probabilistic indicators, never conclusive proof of authenticity or forgery.

---

## Implemented Architecture

- **Frontend:** React 18, TypeScript, Vite, Tailwind CSS, React Router, Lucide React (`frontend/`)
- **Backend:** FastAPI, Uvicorn, Pydantic v2, SQLAlchemy 2, ReportLab (`backend/`)
- **AI/ML Models (MIT License):**
  - `buildborderless/CommunityForensics-DeepfakeDet-ViT` — ViT-Small (`21.8M` params, `384×384`, 2.7M samples across 4,803 generators)
  - `Fealtyy/deepfake-detector-efficientnet-b4` — EfficientNet-B4 (`17.7M` params, `224×224` face crop, gated by face detection)
- **Digital Forensics:** Error Level Analysis (JPEG Q=90), 2D FFT Spectrum (Hann-windowed), privacy-safe EXIF parser (GPS redacted), Laplacian Noise Residual Consistency
- **Video Processing:** OpenCV frame sampling (`1 fps` default, max `25 MB` / `60 s`)
- **Database:** SQLite (local dev) / PostgreSQL (production on Render)
- **Deployment:** Render Blueprint (`render.yaml`) + Backend Docker image (`backend/Dockerfile`)

---

## Local Setup & Execution

### Prerequisites
- Python 3.11 – 3.13
- Node.js 18+ and npm

### 1. Backend
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
API docs: http://127.0.0.1:8000/docs

### 2. Frontend
```powershell
cd frontend
npm install
npm run dev
```
App URL: http://localhost:5173

### 3. Run Model Evaluation (Optional)
Generates genuine held-out metrics, confusion matrices, and latency measurements into `evaluation/metrics/latest_evaluation.json`:
```powershell
backend\.venv\Scripts\python.exe evaluation\scripts\evaluate_models.py
```

### 4. Run Automated Tests
```powershell
backend\.venv\Scripts\pytest.exe backend\tests -v
```

---

## Deployment on Render

See [render.yaml](./render.yaml).
1. Push repository to GitHub (model weights and `.env` are gitignored).
2. In Render, click **New → Blueprint** and select this repository.
3. Set `FRONTEND_ORIGIN` on `truepixel-api` to the deployed `truepixel-web` URL.
4. Set `VITE_API_BASE_URL` on `truepixel-web` to the deployed `truepixel-api` URL.
5. Note: PyTorch CPU hosting for both neural models requires at least a `standard` (2 GB RAM) Render instance — the free 512 MB tier is insufficient for concurrent ViT + EfficientNet inference.

---

## Explicitly Excluded Features

- External media / YouTube / Instagram URL downloading
- Live webcam or real-time streaming detection
- Audio deepfake detection
- Unverified AI generator identification
- Trained neural splicing-mask detector (general splicing cues rely on traditional ELA, FFT, and noise statistics)
- Frontend model training

---

## Documentation Index

- [ARCHITECTURE.md](./ARCHITECTURE.md)
- [MODEL_DOCUMENTATION.md](./MODEL_DOCUMENTATION.md)
- [DATASET_DOCUMENTATION.md](./DATASET_DOCUMENTATION.md)
- [TECHNICAL_KNOWLEDGE.md](./TECHNICAL_KNOWLEDGE.md)
- [DEVELOPMENT_PROGRESS.md](./DEVELOPMENT_PROGRESS.md)
- [TEST_REPORT.md](./TEST_REPORT.md)
