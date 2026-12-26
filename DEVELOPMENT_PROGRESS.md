# TRUEPIXEL — Development Progress Log

## Phase 1 — Environment Inspection, Architecture & Model Feasibility (DONE)
- Inspected host environment: Windows 11, 12 logical Intel CPU cores, 15.69 GB RAM, 269.6 GB free disk, Intel Iris Xe (CPU inference), Anaconda Python 3.13.9, Node v24.21.0, npm 11.19.0, Git 2.55.0.
- Probed 14 candidate Hugging Face model repos directly via API & read raw configs/READMEs:
  - Ruled out `Dafilab/ai-image-detector` (gated=auto).
  - Selected **`buildborderless/CommunityForensics-DeepfakeDet-ViT`** (MIT, 21.8M params, ViT-Small, July 2026 fixed weights, 2.7M samples across 4,803 generators).
  - Selected **`Fealtyy/deepfake-detector-efficientnet-b4`** (MIT, ~17.7M params, EfficientNet-B4, classic CNN Grad-CAM compatible).
  - Retained `dima806/ai_vs_real_image_detection` (Apache-2.0, ViT-Base, 85.8M params) as optional evaluation benchmark candidate.
- Verified exact `preprocessor_config.json` (`shortest_edge=440`, `center_crop=384`, CLIP mean/std) to prevent silent image squashing.

## Phase 2 — Backend Architecture, ML Registry & Forensics (DONE)
- Created isolated venv `backend/.venv`, installed CPU PyTorch `2.16.0+cpu`, torchvision `0.29.2+cpu`, FastAPI, SQLAlchemy, OpenCV, ReportLab, Transformers, timm, safetensors.
- Implemented config, HMAC workspace isolation, file magic-byte validation, SQLAlchemy models, local private storage abstraction.
- Implemented genuine forensic modules: ELA (`ela.py`), 2D FFT (`fft.py`), privacy-safe EXIF (`exif.py`), Laplacian noise residual (`noise.py`), grounded deterministic explainer (`explain.py`).
- Implemented ML registry (`registry.py`), face detector (`face_detector.py`), classic EfficientNet Grad-CAM & ViT gradient-weighted patch attribution (`gradcam.py`).
- Implemented FastAPI routes (`routes.py`), entrypoint (`main.py`), `Dockerfile`, and `render.yaml`.

## Phase 3 — Professional Frontend Workspace (DONE)
- Built React 18 + Vite + TypeScript + Tailwind CSS frontend with Inter typography, `#4F46E5` primary accent, clean light/dark themes.
- Implemented collapsible ChatGPT-inspired sidebar, history search, date grouping, inline rename, delete confirmation, Home upload workspace, Image & Video Forensics pages, Saved Reports, Model Performance, and About System.

## Phase 4–6 — Verification, Evaluation & Live E2E Testing (COMPLETED)
- Verified frontend build (`tsc -b && vite build`, `72.4 kB` gzip JS bundle).
- Backend pytest suite: **6 passed in 12.30s**.
- Genuine model evaluation completed (zero fabricated metrics):
  - `CommunityForensics ViT-Small`: `ROC-AUC = 0.9822` (n=60) and held-out `82.5%` acc / `0.9325` AUC (n=80 @ val-calibrated `0.01`).
  - `EfficientNet-B4 (Fealtyy)`: **`92.5%` acc, `0.9211` F1, `0.9613` AUC**, CM `[[39,1],[5,35]]` on verified `ts0pwo/20K_real_and_deepfake_images` (n=80).
  - Rejected `dima806 ViT-Base` (4× larger, 63.3% FPR) and `Deep-Fake-Detector-v2` (5× larger, 35.0% acc, 0.4569 AUC).
  - Excluded `Hemg/deepfake-and-real-images` after empirically catching inverted HF label metadata.
- Live E2E verification (`scripts/e2e_verify.py`) **100% PASS**: real image inference (`360.8 ms`), 6 forensic PNG assets, face-gate skip, search/rename/delete, cross-workspace `404` isolation, 5-frame async video job polling (`5% → 100%`), image PDF (`170.7 KB`), and video PDF (`4.4 KB`).
- Browser Visual QA passed across desktop (`1280×800`), light/dark modes, and mobile (`390×844`) with zero console/network errors; fixed mobile clipping on `/performance` technical spec cards and rebuilt.
- Live servers running locally: frontend `http://127.0.0.1:5173`, backend `http://127.0.0.1:8000`.

## Phase 7 — v2 Accuracy, Regional Localization & Video Pipeline Upgrade (COMPLETED)
- Created Git checkpoint + DB backup (`backend/data/truepixel_backup_baseline/`).
- Root-caused both diagnostic failures:
  - `test_2.jpeg`: strict 90° side profile missed by frontal-only Haar cascade + global real background diluted `CF` score (`1.2%` global vs `11.1–12.5%` person/seam tiles).
  - `OpenART_Shortfilm_1.mov`: `CenterCrop(384)` chopped off 51% of widescreen frames (`t=3.0s`: `1.4%` center vs `79.9%` left!) + conservative `CF` threshold (`0.50`).
- Validated complementary **50/50 ViT ensemble (`CF + dima806`)** across 3 independent benchmarks (`94.0%` acc / `0.9860` AUC held-out `n=100`; `0.9989` AUC `CIFAKE`; `0.9650` AUC `20K Faces`).
- Implemented `backend/app/ml/regional.py` (overlapping tiles + `SSDLite MobileNetV3` person/upper-body locator + regional score map PNG), upgraded `face_detector.py` (frontal + profile cascades + NMS), added aspect-preserving 3-crop video scoring + HSV scene-change detection (`detect_scene_boundaries`), upgraded `explain.py` & `pdf_generator.py` (`repeatRows=1`, wrapped cells, regional table, coverage stats), and added minimal UI tabs (`Regional Map`, ensemble breakdown, video coverage stats).
- Re-tested both real cases with zero hardcoding: `test_2.jpeg` → `Potential Localized Manipulation / Regional Anomaly`; `OpenART_Shortfilm_1.mov` → `26.0s` flagged + `21.5s` inconclusive (`3.0s` no-anomaly, down from `36.5s`).
- `pytest` **7/7 PASS**, frontend build **PASS** (`73.15 kB` gzip JS).

## Phase 8 — v3 SMOGY Benchmark, Platt Calibration & Disagreement Handling (COMPLETED)
- Benchmarked `CF ViT-Small`, `dima806 ViT-Base`, and `Smogy/SMOGY-Ai-images-detector` (`CC-BY-NC-4.0`, `86.80M` params) on `n=340` SHA-256-deduplicated images + exact original files (`krishnabrid.jpeg`, `checking.png`).
- Rejected `SMOGY` as replacement (`100%` FPR raw on `CIFAKE`, `66.7%` acc on `20K Faces`, missed `checking.png` at `1.36%`).
- Added validation-fit **Platt logistic calibration** (`backend/app/ml/calibration.json`) + explicit **high model disagreement warning** (`gap ≥ 50 pp`) + stricter multi-region flagging (`≥2` tiles or peak `≥0.62`).
- Re-verified: `krishnabrid.jpeg` → `30.36%` **`No Strong Anomaly Detected`** (`0` flagged regions); `checking.png` → `42.18%` global inconclusive + **`6/6` regional flagged** (`Potential Localized Manipulation`); `20K Faces` → **`90.0%` acc / `6.7%` FPR**.
- `pytest` **7/7 PASS**, frontend build **PASS** (`73.33 kB` gzip JS).

## Phase 9 — v4.0 SMOGY Production Switch & Exact Video Cut Localization (COMPLETED)
- Frame-by-frame audit on `video_tst_on_AR.mp4` (`sha256: 333debe28230a955…`) proved `dima806` fired `95–99.6%` false positives on real theater footage (`t=6–12s`), whereas **`SMOGY Swin-Base` full-frame** nailed **`100.0%` on `0.00–6.00s` (AI portal)** and **`0.0%` on `6.00–10.00s, 12.00s` (real footage)**!
- Switched default backend to `AI_GEN_BACKEND=smogy` (`Smogy/SMOGY-Ai-images-detector`, **`CC-BY-NC-4.0`**, non-commercial/research) with genuine `generate_swin_attribution` (`swin.layernorm`), keeping `AI_GEN_BACKEND=vit_ensemble` for instant rollback.
- Raised `video_scene_change_threshold` from `28.0 → 50.0` (fixing 9 false scene splits → **3 exact cuts `[0.0, 3.0, 6.0]`**).
- `video_tst_on_AR.mp4` runs in **`4.81s` CPU** (`484.7 MB` peak Python alloc); `OpenART_Shortfilm_1.mov` flags **`38/51 (74.5%)`** in **`13.6s` CPU** (`13×` faster than V3's `179.2s`!).
- Removed stale hardcoded `"ViT 50/50 ensemble"` label from `analysis_service.py`, PDF reports, and UI tabs.
- `pytest` **7/7 PASS** (`5.77s`), frontend build **PASS** (`3.31s`).


---

## v4.1 Master Enhancement Update (2026-12-27)

### Completed Enhancements (Committed: `5df1221`, `db307f2` + Phase 5)
1. **Saved History Blank-Page Fix (`5df1221`):**
   - Root cause: `durationBreakdown = useMemo(...)` placed after early returns in `AnalysisPage.tsx` (React Rules of Hooks violation).
   - Fixed by moving all hooks before conditional returns, adding `ErrorBoundary.tsx` with route-key auto-reset, safe null/type guards, and missing-media fallbacks.
2. **Separate Categorized Collapsible Sidebar (`db307f2`):**
   - Separate **Image Analyses**, **Video Analyses**, and Audio-ready **Audio Analyses** categories with `localStorage` persistence, expand/collapse, Show more/less, media filter chips, search, and per-item hover actions (Re-analyze, PDF, Rename, Delete).
3. **Duplicate-Name Management (`db307f2`):**
   - Non-destructive SQLite/PostgreSQL migration adding `normalized_title` with unique constraint per workspace (`uq_analysis_ws_norm_title`), preserving legacy duplicates in `metadata_json.original_title`.
   - `GET /api/analyses/check-title`, dynamic suggestions (`College Test (2)`, `College Test (3)`, `College Test - Video`), HTTP `409 DUPLICATE_TITLE`, and `DuplicateNameModal.tsx`.
4. **Re-Analysis & Revision History (`db307f2`):**
   - `POST /api/analyses/{id}/reanalyze` & `GET /api/analyses/{id}/revisions` with `parent_analysis_id`, `root_analysis_id`, `revision_number`, duplicate in-flight guard, missing-media 404 check, before/after comparison panel, and revision metadata in PDF reports.
5. **Phase 3 — Image/Video & True OS Process RSS Audit:**
   - Artifact: `evaluation/metrics/phase3_ram_and_fps_audit.json` (Win32 `GetProcessMemoryInfo`).
   - Baseline RSS: `17.1 MB` · After SMOGY V4 load: `462.1 MB` (`466.6 MB` peak) · Peak OS RSS (SMOGY + EfficientNet-B4): **`1,034.7 MB`** → Render Free Tier (512 MB) is **insufficient**; **2 GB RAM (`standard`)** required.
   - `1 FPS` (`6.78s`, `887.8 MB` peak, `6.0s` flagged) vs `2 FPS` (`11.9s`, `961.3 MB` peak, `6.0s` flagged) on `video_tst_on_AR.mp4`: retained **SMOGY V4 + 1 FPS**.
6. **Phase 4 — Audio Deepfake Detection Feasibility (Blocked — Not Integrated):**
   - Artifacts: `evaluation/metrics/audio_pilot_evaluation.json`, `evaluation/metrics/audio_model_comparison.json`.
   - Dataset: `garystafford/deepfake-audio-detection` (CC-BY-4.0, balanced 60-clip pilot: 30 real YouTube + 30 synthetic ElevenLabs).
   - `MelodyMachine/Deepfake-audio-detection-V2` (Apache-2.0, `94.57M`, `378.3 MB`, verified `id2label={0:'fake',1:'real'}`): **46.7% acc**, 3.3% rec, 0.4628 AUC, 55.0% EER, 731.5 ms CPU.
   - `MattyB95/AST-ASVspoof2019-Synthetic-Voice-Detection` (MIT, `86.19M`, `344.8 MB`, `{0:'Bonafide',1:'Spoof'}`): **53.3% acc**, 100.0% rec, 0.6400 AUC, 36.7% EER, 1,560.3 ms CPU (flagged 28/30 compressed real clips).
   - `Hemgg/Deepfake-audio-detection` (Apache-2.0, `94.57M`, `378.3 MB`, `{0:'AIVoice',1:'HumanVoice'}`): **50.0% acc**, 63.3% rec, 0.5167 AUC, 50.0% EER, 658.7 ms CPU.
   - Decision: Kept `audio_enabled=False` in production per non-negotiable reliability rules. Comparison table surfaced transparently on the Model Performance page.


---

## v5.0 Audio Deepfake Detection & Final Verification Update (2026-12-27)

- **Selected Production Audio Model:** `Gustking/wav2vec2-large-xlsr-deepfake-audio-classification` (`v5.0-xlsr`, **Apache-2.0**, `315,701,634` params, XLS-R 53 multilingual, verified `id2label = {0: 'real', 1: 'fake'}`).
- **7-Model Independent Audio Comparison (`garystafford/deepfake-audio-detection`, CC-BY-4.0, n=60):**
  - `Gustking/wav2vec2-large-xlsr-deepfake-audio-classification` (**SELECTED**): `AUC=0.9011`, `EER=13.33%`, `Acc=73.3%`, `Prec=88.9%`, `Rec=53.3%`, `F1=66.7%`, `1,263.3 ms` CPU, `1,946.4 MB` peak OS RSS.
  - `DavidCombei/wavLM-base-Deepfake_V2`: `AUC=0.6978`, `EER=35.00%`, `Acc=48.3%`.
  - `MattyB95/AST-ASVspoof2019-Synthetic-Voice-Detection` (MIT): `AUC=0.6400`, `EER=36.67%`, `Acc=53.3%`.
  - `Hemgg/Deepfake-audio-detection`: `AUC=0.5167`, `EER=50.00%`, `Acc=50.0%`.
  - `SpeechAntiSpoofingBenchmarks/AASIST-L` (MIT, `0.43 MB`): `AUC=0.5056`, `EER=51.67%`, `Acc=41.7%`.
  - `MelodyMachine/Deepfake-audio-detection-V2`: `AUC=0.4628`, `EER=55.00%`, `Acc=46.7%`.
  - `HyperMoon/wav2vec2-base-960h-finetuned-deepfake`: `AUC=0.3211`, `EER=61.67%`, `Acc=46.7%`.
- **Group-Disjoint 120-Clip Calibration (`evaluation/metrics/gustking_xlsr_calibration.json`, 0 prefix overlap):**
  - Val (`n=60`): `@0.50` Acc `66.7%`, AUC `0.7544`, EER `30.00%` | `@0.180` Acc `75.0%`, F1 `78.3%`.
  - Held-out Test (`n=60`): `@0.50` Acc `66.7%`, F1 `61.5%`, AUC **`0.8444`**, EER **`20.00%`** | `@0.180` Acc **`76.7%`**, Prec `71.0%`, Rec `90.0%`, F1 `79.4%`.
  - Production balanced threshold: **`0.30`** (`inconclusive_margin=0.08`, `0.22–0.38` → Inconclusive).
  - Format roundtrips (WAV/MP3/M4A via `soundfile` + bundled `imageio-ffmpeg`): real `0.0709 / 0.0712 / 0.0724`, fake `0.3266 / 0.1878 / 0.3492`.
- **1/2/3 FPS Video Sampling Audit (`video_tst_on_AR.mp4`, SMOGY V4):**
  - `1 FPS`: `13` frames, `6.78s`, `887.8 MB` peak RSS, `6.0s` flagged (**retained**).
  - `2 FPS`: `26` frames, `11.90s`, `961.3 MB` peak RSS, `6.0s` flagged.
  - `3 FPS`: `38` frames, `30.21s`, `927.3 MB` peak RSS, `6.0s` flagged.
- **Render Hosting Note:** `SMOGY + EfficientNet-B4` peak OS RSS is `1,034.7 MB` (**2 GB plan** minimum); adding `XLS-R` in the same process reaches **`~1,946.4 MB` peak OS RSS** (**4 GB plan** recommended when all 3 models load concurrently).
