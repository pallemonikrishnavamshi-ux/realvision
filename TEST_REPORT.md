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

## 6. v2 Master Upgrade — Before vs. After Results

### A. Held-Out & Cross-Dataset Model Performance
| Task | Model / Config | Dataset (n) | Accuracy | F1 | ROC-AUC | FPR | CM `[[TN,FP],[FN,TP]]` |
|---|---|---|---:|---:|---:|---:|---|
| AI-Gen (Before) | `CF ViT-Small` alone (`0.50`) | `Hemg/AI-vs-Real` held-out (`n=100`) | 67.0% | 0.5075 | 0.9852 | 0.0% | `[[50,0],[33,17]]` |
| AI-Gen (Alt.) | `dima806 ViT-Base` alone (`0.50`) | `Hemg/AI-vs-Real` held-out (`n=100`) | 67.0% | 0.7519 | 0.9800 | 66.0% | `[[17,33],[0,50]]` |
| **AI-Gen (After)** | **50/50 Ensemble (`0.40`)** | **`Hemg/AI-vs-Real` held-out (`n=100`)** | **94.0%** | **0.9400** | **0.9860** | **6.0%** | **`[[47,3],[3,47]]`** |
| **AI-Gen Cross-DS** | **50/50 Ensemble (`0.50`)** | **`CIFAKE` test (`n=60`)** | **96.7%** | **0.9660** | **0.9989** | **0.0%** | **`[[30,0],[2,28]]`** |
| **AI-Gen Cross-DS** | **50/50 Ensemble (`0.50`)** | **`20K Faces` (`n=40`)** | **87.5%** | **0.8570** | **0.9650** | **0.0%** | **`[[20,0],[5,15]]`** |
| Facial Deepfake | `EfficientNet-B4` (`0.50`) | `ts0pwo/20K_faces` (`n=80`) | **92.5%** | **0.9211** | **0.9613** | **2.5%** | **`[[39,1],[5,35]]`** |

### B. Diagnostic Regression Cases (Zero Hardcoding)
| Case | Metric | Before (v1) | After (v2) |
|---|---|---|---|
| **`test_2.jpeg`** (`900×1600`, AI-inserted person) | Global AI Score | `1.2%` | `47.5%` (CF `1.2%` / dima806 `93.7%`) |
| | Person / Regional Peak | None | `person1_upper`: **`47.9%`** (CF **`12.5%`**, 10× global!) |
| | Face Detection | `0` faces (`N/A`) | **`1` profile face** (`haar_frontal_and_profile`) |
| | Verdict | `No Strong Anomaly Detected` | **`Potential Localized Manipulation / Regional Anomaly`** |
| **`OpenART_Shortfilm_1.mov`** (`50.5s`, 16:9) | Flagged Frames | `13/51` (`25.5%`) | **`26/51` (`51.0%`)** + `22` inconclusive |
| | Flagged Duration | `12.0s` (`23.8%`) | **`26.0s` (`51.5%`)** |
| | Inconclusive Duration | `2.0s` | **`21.5s`** |
| | "No Anomaly" Duration | `36.5s` (`72.3%`) | **`3.0s` (`5.9%`)** |
| | Faces Detected | `29/51` | **`39/51`** |
| | Scenes Detected | Not measured | **`30` scenes** |
| | Avg AI Score | `26.1%` | **`58.7%`** |
| | CPU Elapsed / Peak Python Alloc | ~60s | `179.2s` / **`572.7 MB`** |

### C. v2 Regression Checks
- `pytest backend/tests -v`: **7 passed in 17.00s** (incl. multi-scale crops, tiles & scene boundary tests).
- Frontend production build (`tsc -b && vite build`): **PASS** (`dist/assets/index-Do3Kl40R.js`, `73.33 kB` gzip).

---

## 7. v3 Model Selection (`SMOGY` Comparison), Platt Calibration & Disagreement Audit

Artifacts: [smogy_3model_benchmark.json](evaluation/metrics/smogy_3model_benchmark.json) (`n=340` SHA-256-deduplicated images) and [regression_v3_cases.json](evaluation/metrics/regression_v3_cases.json).

| Model / Ensemble | Split (`n`) | Acc. | F1 | ROC-AUC | Brier | FPR | CM `[[TN,FP],[FN,TP]]` |
|---|---|---:|---:|---:|---:|---:|---|
| `CF ViT-Small` (RAW @ `0.50`) | `Hemg` held-out (`120`) | 60.8% | 0.434 | 0.7050 | 0.3163 | 8.3% | `[[55,5],[42,18]]` |
| `dima806 ViT-Base` (RAW @ `0.50`)* | `Hemg` held-out (`120`) | 100.0% | 1.000 | 1.0000 | 0.0011 | 0.0% | `[[60,0],[0,60]]` |
| `SMOGY Swin-Base` (RAW @ `0.50`) | `Hemg` held-out (`120`) | 50.0% | 0.663 | 0.7299 | 0.4909 | 98.3% | `[[1,59],[1,59]]` |
| `SMOGY Swin-Base` (CAL @ `0.50`) | `Hemg` held-out (`120`) | 65.8% | 0.656 | 0.7347 | 0.2103 | 33.3% | `[[40,20],[21,39]]` |
| **Platt `CF+dima806` (CAL @ `0.50`)** | **`Hemg` held-out (`120`)*** | **98.3%** | **0.983** | **0.9972** | **0.0609** | **0.0%** | **`[[60,0],[2,58]]`** |
| **Platt `CF+dima806` (CAL @ `0.50`)** | **`CIFAKE` test (`60`)*** | **98.3%** | **0.983** | **1.0000** | **0.0648** | **0.0%** | **`[[30,0],[1,29]]`** |
| `CF ViT-Small` (RAW @ `0.50`) | `20K Faces` (`60`) | 88.3% | 0.868 | 0.8889 | 0.1167 | 0.0% | `[[30,0],[7,23]]` |
| `dima806 ViT-Base` (RAW @ `0.50`) | `20K Faces` (`60`) | 55.0% | 0.682 | 0.6578 | 0.2970 | 86.7% | `[[4,26],[1,29]]` |
| `SMOGY Swin-Base` (RAW @ `0.50`) | `20K Faces` (`60`) | 66.7% | 0.630 | 0.7533 | 0.3085 | 23.3% | `[[23,7],[13,17]]` |
| **Platt `CF+dima806` (CAL @ `0.50`)** | **`20K Faces` (`60`)** | **90.0%** | **0.897** | **0.9533** | **0.1237** | **6.7%** | **`[[28,2],[4,26]]`** |

\* *Disclosure: `dima806/ai_vs_real_image_detection` likely overlaps with CIFAKE/Hemg training data; `20K Faces` (`n=60`) is the cleaner OOD check.*

### Diagnostic Original File Re-Test (v3 Platt-Calibrated, Exact SHA-256)
- **`krishnabrid.jpeg`** (`4246a6fdceae…`, authentic motorcycle selfie): `44.71% Inconclusive` → **`30.36%` `No Strong Anomaly Detected Within Analyzed Scope`** (regional peak `33.31%`, `0` flagged, high disagreement caution `89.4 pp`).
- **`checking.png`** (`46e67a70e6a6…`, AI X/Twitter screenshot): global `42.18%` (`inconclusive`, high disagreement caution `93.9 pp`, `SMOGY` missed it at `1.36%` raw), regional **`6/6` flagged (peak `r1c2` `68.47%`)** → **`Potential Localized Manipulation / Regional Anomaly`**.
- **`test_2.jpeg`**: previously verified in v2 (`Potential Localized Manipulation / Regional Anomaly`); file no longer present in local storage during v3 run.

---

## 8. v4.0 Production Upgrade — `SMOGY Swin-Base` Full-Frame & Video Localization

Artifacts: [video_ar_full_comparison.json](evaluation/metrics/video_ar_full_comparison.json) and [v4_smogy_regression.json](evaluation/metrics/v4_smogy_regression.json).

| Case | `dima806` (RAW) | `V3 Cal. Ensemble` | **`v4.0 SMOGY Swin-Base` (Full-Frame)** |
|---|---|---|---|
| **`video_tst_on_AR.mp4`** (`t=0–5s`, Gemini AI portal) | `79.4–98.5%` | `42.6–82.2%` | **`100.0%` × 6 (`0.00s–6.00s`)** |
| **`video_tst_on_AR.mp4`** (`t=6–12s`, real theater phone cam) | `94.9–99.6%` (FP!) | `50.1–65.0%` (FP!) | **`0.0%` × 6 (`avg 5.6%`, `6.00s–12.53s`)** |
| **`video_tst_on_AR.mp4`** Scenes (`HSV` threshold) | `9` (`@28`) | `9` (`@28`) | **`3` exact cuts (`[0.0, 3.0, 6.0]` @ `50.0`)** |
| **`OpenART_Shortfilm_1.mov`** (`51` frames) | — | `26/51` flagged, `179.2s` CPU | **`38/51` (`74.5%`), avg `75.1%`, `13.6s` CPU** |
| **`gemini_generated_video_82d3ff7e.mp4`** (`10` frames) | `49.8–95.7%` | `3/10` flagged | **`5/10` flagged (peak `100.0%`)** |
| **`krishnabrid.jpeg`** (real selfie) | `89.4%` (FP!) | `30.4%` (disagree!) | **`0.00%`** (`298 ms`) |
| **`traffic_image_1.jpg`** (real traffic) | `68.3%` (FP!) | `10.4%` (disagree!) | **`0.03%`** (`348 ms`) |
| **`test-city.png`** (hand-coded flat SVG/PNG) | `98.0%` (FP!) | `53.4%` (`Inconclusive`) | **`0.00%`** |
| **`checking.png`** (AI X/Twitter UI screenshot) | `94.0%` | `42.2%` (`6/6` regional) | `1.36%` *(known UI-screenshot limitation)* |

- `video_tst_on_AR.mp4` live runtime: **`4.81s` total CPU** (`13` frames), **`484.7 MB`** peak Python heap.
- `pytest backend/tests -v`: **7 passed in 5.77s**.
- Frontend build (`npm run build`): **PASS** (`3.31s`, `73.34 kB` gzip JS).
- Instant rollback preserved via `AI_GEN_BACKEND=vit_ensemble`.


---

## v4.1 Verification Summary (2026-12-27)

- **Backend tests (`pytest backend\tests -v`):** **10 passed** (includes duplicate title check, dynamic suggestions, 409 case-insensitive rename conflict, revision history diff, missing-media re-analyze 404, non-overlapping video duration breakdown, upload validation, workspace isolation).
- **Frontend type-check & build (`tsc -b && vite build`):** **PASS**.
- **Static React Hooks check (`scripts/check_react_hooks.py`):** **PASS** (zero hooks after conditional returns).
- **Database backups preserved:**
  - `backend/data/backup_before_history_fix_20261227_011038/truepixel.db`
  - `backend/data/backup_before_master_v5_20261227_035608/truepixel.db`
- **Live migration & API verification:** Verified via server restart & live check (non-destructive migration adds `normalized_title`, `parent_analysis_id`, `root_analysis_id`, `revision_number`, and deduplicates historical collisions without data loss).
- **Audio feasibility blocker verified:** 3 lightweight HF models scored `46.7%–53.3%` on 60 independent modern clips (`garystafford/deepfake-audio-detection`); Audio Analysis remains disabled (`audio_enabled=False`).


---

## v5.0 Audio Deepfake Detection & Full Verification (2026-12-27)

- **Backend pytest (`pytest backend\tests -v`):** **11 passed in 5.31s** (includes audio signature validation, Hann-windowed VAD silence & 440 Hz tone rejection, waveform & spectrogram PNG generation).
- **Frontend build (`tsc -b && vite build`):** **PASS** (`3.70s`, JS `305.24 kB` / `82.56 kB` gzip, CSS `34.06 kB` / `6.51 kB` gzip).
- **Static React Hooks check:** **PASS** (zero hooks after conditional returns).
- **Live End-to-End Audio Verification (`scripts/verify_audio_live.py`, disposable workspace):**
  - `/health` → `audio_enabled: true`
  - Real speech FLAC (`yt_0000_p2_part_167.flac`) → `no_detected_anomaly` (`score=0.1124`, `segs=2`, PDF `151,852 B`)
  - Synthetic speech FLAC (`el_0001_c_part_002.flac`) → `potential_ai_generated` (`score=0.8853`, `segs=1`, PDF `131,267 B`)
  - Silent WAV → `insufficient_speech` (`score=None`)
  - Audio Re-analyze → `Rev 2` (`Live Real Audio (Rev 2)`, `total_revs=2`)
  - `/api/models` → `3` active models (`ai_generated`, `facial_deepfake`, `audio_deepfake`)
  - Cleanup → exact **8** original DB rows preserved.
