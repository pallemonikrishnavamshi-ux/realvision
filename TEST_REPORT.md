# TRUEPIXEL — Test & Verification Report

**Date:** 2026-12-26  
**Environment:** Windows 11, 12-core Intel CPU, 15.69 GB RAM, CPU PyTorch `2.16.0+cpu`, Node `v24.21.0`

Status legend: **PASS** (executed & succeeded), **FAIL** (executed & failed), **BLOCKED** (external dependency/credential), **NOT RUN** (not executed).

---

## 1. Automated Backend Unit & Security Tests (`pytest backend/tests -v`)

| Test | Status | Notes |
|---|---|---|
| `test_health_endpoints` | **PASS** | `/health` and `/health/models` return HTTP 200 and expected schema |
| `test_models_and_performance_endpoints` | **PASS** | `/api/models` lists 2 models; `/api/models/performance` returns artifact metadata |
| `test_forensic_algorithms_unit` | **PASS** | ELA, 2D FFT (energy sum ≈ 1.0), noise residual, and neutral missing-EXIF verified |
| `test_video_segment_aggregation_unit` | **PASS** | Consecutive sampled frame intervals merge cleanly with peak representative selection |
| `test_upload_validation_rejections` | **PASS** | Rejects `.exe`, fake `.jpg` magic bytes, empty `.png`, fake `.mp4` magic bytes (`400`) |
| `test_workspace_isolation_empty_and_404` | **PASS** | HMAC workspace header isolates sessions; missing ID returns `404` |

Result: **6 passed in 12.30s**.

---

## 2. Live End-to-End API Verification (`scripts/e2e_verify.py`)

| Check | Status | Measured Result |
|---|---|---|
| `GET /health` | **PASS** | `status: ok` |
| `GET /api/models/performance` | **PASS** | `evaluated: true` (loads real JSON artifacts) |
| Workspace cookie isolation (`POST /api/workspace/init`) | **PASS** | Separate HMAC cookies minted |
| Real image analysis (`POST /api/analysis/image`) | **PASS** | `11.60s` total (incl. cold load), `360.76 ms` ViT inference, `6` evidence items |
| Face-gated deepfake skipping (no face in test image) | **PASS** | Marked `not_applicable` (`0.0 ms`) |
| Forensic visualization serving (`/media?asset=...`) | **PASS** | All generated PNG heatmaps/ELA/FFT/noise served HTTP 200 |
| Search & rename (`GET /api/analyses?q=...`, `PATCH`) | **PASS** | Updated session title persisted |
| Image PDF report (`GET /api/analyses/{id}/report`) | **PASS** | Valid `%PDF` (`170,740 bytes`) |
| Cross-workspace read/delete block | **PASS** | Returned HTTP `404` on separate workspace cookie |
| Async video pipeline (`POST /api/analysis/video` + polling) | **PASS** | HTTP `202` → `5% → 29% → 43% → 57% → 71% → 85% → 100%` (5 frames, 1 segment) |
| Video PDF report (`GET /api/analyses/{id}/report`) | **PASS** | Valid `%PDF` (`4,417 bytes`) |
| Delete session (`DELETE`) | **PASS** | HTTP `204` for both image & video sessions |

---

## 3. Genuine Model Evaluation Runs (CPU, Unseen Balanced Samples)

| Task | Model | Params | Dataset (n) | Accuracy | F1 | ROC-AUC | CM `[[TN,FP],[FN,TP]]` | Status |
|---|---|---:|---|---:|---:|---:|---|---|
| AI-Generated | `CommunityForensics ViT-Small` (selected) | 21.81M | `Hemg/AI-Generated-vs-Real` (n=60 @ 0.50) | 68.33% | 0.5366 | **0.9822** | `[[30,0],[19,11]]` | **PASS** |
| AI-Generated | `CommunityForensics ViT-Small` (cal. check) | 21.81M | `Hemg/AI-Generated-vs-Real` held-out (n=80 @ val-cal 0.01) | **82.50%** | **0.8158** | **0.9325** | `[[35,5],[9,31]]` | **PASS** |
| AI-Generated | `CommunityForensics ViT-Small` (cross-ds) | 21.81M | `CIFAKE` test (n=60, 32×32 upscaled) | 53.33% | 0.3000 | 0.6656 | `[[26,4],[24,6]]` | **PASS** |
| AI-Generated | `dima806 ViT-Base` (benchmark) | 85.80M | `Hemg/AI-Generated-vs-Real` (n=60 @ 0.50) | 68.33% | 0.7595 | 0.9611 | `[[11,19],[0,30]]` | **PASS** |
| Facial Deepfake | `EfficientNet-B4 (Fealtyy)` (selected) | 17.55M | `ts0pwo/20K_real_and_deepfake_images` (n=80 @ 0.50) | **92.50%** | **0.9211** | **0.9613** | **`[[39,1],[5,35]]`** | **PASS** |
| Facial Deepfake | `Deep-Fake-Detector-v2 (ViT-Base)` (benchmark) | 85.80M | `ts0pwo/20K_real_and_deepfake_images` (n=80 @ 0.50) | 35.00% | 0.5000 | 0.4569 | `[[2,38],[14,26]]` | **PASS** |

- Data quality finding: `Hemg/deepfake-and-real-images` had inverted HF label metadata relative to independent models (`CommunityForensics` AUC=0.10, `Deep-Fake-Detector-v2` AUC=0.0289), so it was excluded from final reported metrics in favor of verified `ts0pwo/20K_real_and_deepfake_images`.

---

## 4. Frontend Build & Visual Checks

| Check | Status | Notes |
|---|---|---|
| TypeScript & Vite production build (`npm run build`) | **PASS** | `dist/assets/index-fUF7IHUq.js` (`253.05 kB`, `72.42 kB` gzip) |
| Live Browser QA (Desktop `1280×800`, Dark/Light Mode, Mobile `390×844`) | **PASS** | 0 console/network errors; sidebar toggle, Image/Video switch, drawer, Saved Reports, Model Performance (4 confusion matrices + specs), and About verified. Fixed right-edge clipping on mobile `/performance` spec cards and rebuilt bundle. |

---

## 5. Tests Not Run / Blocked

| Test | Status | Reason |
|---|---|---|
| Public Render deployment verification | **BLOCKED** | Requires user GitHub repository push & Render account credentials |
| Full-scale Kaggle dataset evaluations (CIFAKE 120k, CASIA v2, DFDC) | **NOT RUN** | No `~/.kaggle/kaggle.json`; large downloads avoided for CPU hackathon scope |
| Real annotated video deepfake temporal IoU | **NOT RUN** | Requires FaceForensics++ / Celeb-DF v2 approval |
| PostgreSQL live migration test | **NOT RUN** | Local verification used SQLite; Render blueprint targets PostgreSQL |
