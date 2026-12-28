# ACCURACY_EVALUATION_REPORT.md — REALVISION 3.0

**Developer:** Krishna Vamshi (Individual Project)  
**Hardware:** Intel Core i7-1355U · 16 GB RAM · Intel Iris Xe (CPU-only inference)

> **Scientific Integrity Notice:** All figures below come strictly from actual measured artifacts in `evaluation/metrics/`. None are fabricated. Diagnostic failure cases (`mano_frds_test_.jpeg`, `1000021595.mp4`, `OpenART_Shortfilm_1.mov`) are **not** independent final test sets.

---

## 1. Root-Cause Findings & Validated Cross-Model Benchmarks

### Regional Cross-Verification Benchmark (`evaluation/metrics/regional_cross_verify_diagnostic.json`)

| Image | Known Type | Global SMOGY | Primary SMOGY High Crops (`≥50%`) | Secondary `CommunityForensics ViT-Small` on Those Crops |
|---|---|---:|---|---|
| `mano_frds_test_.jpeg` | **Real night group photo** *(Case A)* | `0.1%` | `r0c1: 100%`, `r1c0: 68.9%`, `r1c1: 100%`, `person2: 100%`, `person3: 100%` | **`1.5%`, `0.0%`, `15.9%`, `0.0%`, `0.0%`** *(0 corroborated)* |
| `traffic_image_1.jpg` | **Real traffic photo** | `0.0%` | `r0c2: 98.6%`, `r1c0: 99.9%`, `r1c1: 100%`, `r1c2: 100%` | **`0.0%`, `0.0%`, `0.0%`, `0.0%`** *(0 corroborated)* |
| `krishnabrid.jpeg` | **Real selfie** | `0.0%` | None | `0.0%–0.2%` |
| `1000022239.jpg` | Real photo | `0.0%` | None | `0.1%–5.1%` |
| `checking.png` | **AI screenshot** | `1.4%` | `r0c0: 92.1%`, `r1c0: 99.8%` | **`r0c2: 94.5%`**, `r0c1: 40.8%`, `r1c2: 32.8%` *(detected in Advanced mode)* |
| `ai_and_real_test_1.jpeg` | **Partial AI composite** | `0.0%` | `r0c0: 99.4%`, `r2c1: 76.2%` | `0.0%` *(known limitation — requires TruFor/MVSS-Net)* |

### Audio Acoustic Domain & Window-Length Benchmark

| File | `<250 Hz` Bass/Music | `250–3500 Hz` Speech Core | `4.0s` Window Mean / Peak | `2.0s` Window Mean / P90 / Peak |
|---|---:|---:|---|---|
| `OpenART_Shortfilm_1.mov` *(Case C — AI film soundtrack)* | **`74.0%`** | **`25.1%`** | `10.5%` / `26.6%` (`0` ≥ `0.30`) | `14.2%` / **`31.4%`** / **`39.5%`** (`4` ≥ `0.30`) |
| `audio_test_2.m4a` | `56.7%` | `43.1%` | `7.0%` / `7.3%` | `8.1%` / `8.7%` / `9.0%` |
| `reel_12.wav` | `33.2%` | **`64.7%`** | `25.1%` / `66.1%` | **`40.2%`** / **`82.2%`** / **`89.2%`** |

### Face Detector Upgrade (Haar vs OpenCV YuNet `face_detection_yunet_2023mar.onnx`)

| File | Legacy Haar (`profileface`) | Upgraded YuNet + 5-Landmark Quality Gate |
|---|---|---|
| `1000021595.mp4` *(Case B — real video)* | **False positive on `84×84` shoe on floor (`97.5%` fake, `41.4%` flagged)** | **0 shoe detections.** Tiny/profile crowd faces (`10–31 px`, `yaw_proxy 1.31–2.08`) cleanly rejected as `insufficient_quality`. |
| `mano_frds_test_.jpeg` *(Case A — real group)* | Partial detection | All 9 frontal faces detected (`conf 0.932–0.937`, `yaw_proxy 0.01–0.13`). |
| `gemini_generated_video_82d3ff7e.mp4` *(AI video)* | Tracked | Tracked consistently across `t=0–4s` (`conf 0.80–0.90`, `eye_ratio 0.37–0.41`, `yaw_proxy 0.03–0.09`). |

---

## 2. Independent Dataset Baselines (Pre-Existing, Verified Artifacts)

- **AI-Generated Image (`Hemg/AI-Generated-vs-Real`):** `SMOGY` (`v4.0-smogy`, `n=120`) `50.0%` acc / `98.3%` recall / `0.730` AUC; `CommunityForensics ViT-Small` (`n=60`) `68.3%` acc / **`100%` precision (`0.0%` FPR)** / `0.982` AUC; `ViT Platt Ensemble` (`n=120`) `98.3%` acc / `0.997` AUC.
- **Facial Deepfake (`ts0pwo/20K_real_and_deepfake_images`, `n=80`):** `EfficientNet-B4` `92.5%` acc, `97.2%` precision, `87.5%` recall, `92.1%` F1, `0.961` AUC, **`2.5%` FPR**.
- **Audio Deepfake (`garystafford/deepfake-audio-detection`, `n=60` pilot & group-disjoint test):** `Gustking XLS-R 53` `0.901` pilot AUC, `0.844` group-disjoint test AUC (`73.3%` acc / `88.9%` precision at `0.50`; `76.7%` acc / `90.0%` recall / `36.7%` FPR at tuned `0.18`; runtime kept at `0.30`).

---

## 3. Research Targets vs Current Reality (Honest Status)
- **Balanced accuracy ≥ 95% / FPR < 5% across unseen modern generators & Indic audio:** **Not yet achieved globally.** Reaching this reliably requires GPU fine-tuning on larger cross-generator/Indic speech datasets (ASVspoof 5, MLAAD, AI4Bharat, GenImage, CASIA v2/DEFACTO) — see [MODEL_TRAINING_GUIDE.md](MODEL_TRAINING_GUIDE.md) and `notebooks/REALVISION3_GPU_Training_Guide.ipynb`.
- **Dedicated pixel-level forgery localization (TruFor / CAT-Net / MVSS-Net):** **Pending GPU** (not faked with Grad-CAM or tile boxes).
- **Measured CPU OS RSS:** Visual-only `1,034.7 MB` peak; full multimodal w/ XLS-R `1,946.4 MB` peak.
