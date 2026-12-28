# REALVISION 2.0 — Explainable Multimodal AI for Digital Media Authenticity

**Intelligence Engine:** MediaDNA  
**Developer:** Krishna Vamshi *(Individual Project)*  
**Tagline:** Detect · Localize · Explain · Verify

REALVISION 2.0 is a modular, explainable digital media authenticity platform built with **React + Vite + TypeScript + Tailwind CSS** and **FastAPI + SQLAlchemy + PyTorch**. It analyzes **images**, **videos (with embedded audio track extraction)**, and **standalone audio** using genuine pretrained detection models, classical digital forensics, and transparent uncertainty handling.

> **Important:** Model outputs are probabilistic forensic indicators — not conclusive proof of authenticity or forgery.

---

## MediaDNA Architecture

```mermaid
flowchart LR
  U["Uploaded Media (Image / Video / Audio)"] --> TP["Trust Passport (SHA-256 & Metadata)"]
  U --> P["PixelDNA (SMOGY Swin-Base + Regional + ELA/FFT/Noise)"]
  U --> V["VideoDNA (SMOGY @ 1 FPS + EffNet-B4 Face + Scenes)"]
  U --> A["AudioDNA (XLS-R 53 + Hann VAD + Waveform/Spectrogram)"]
  V -->|"FFmpeg Default Stream Extract"| A
  V --> S["SyncDNA (Status: Unavailable - No Validated Lip-Sync Model)"]
  P --> F["Adaptive Evidence Fusion (Independent Modalities)"]
  V --> F
  A --> F
  F --> C["Confidence Calibration & Uncertainty Shield"]
  C --> X["Forensic X-Ray UI & REALVISION PDF Report"]
```

---

## Active Pretrained Models (Verified)

| Engine | Task | Checkpoint ID | License | Params | Threshold | Measured Benchmark |
|---|---|---|---|---:|---:|---|
| **PixelDNA / VideoDNA** | AI-generated images & frames | `Smogy/SMOGY-Ai-images-detector` *(rollback: `vit_ensemble`)* | CC-BY-NC-4.0 | 86.75M | `0.50` | Best real-world photos & `video_tst_on_AR.mp4` (`0–6s`); `Hemg n=120`: `50.0%` acc / `0.7299` AUC |
| **VideoDNA / PixelDNA** | Facial deepfake (face-gated) | `Fealtyy/deepfake-detector-efficientnet-b4` | MIT | 17.55M | `0.50` | `ts0pwo/20K_real_and_deepfake_images` (`n=80`): **`92.5%` acc, `0.9613` AUC** |
| **AudioDNA** | Synthetic speech (standalone & video-embedded) | `Gustking/wav2vec2-large-xlsr-deepfake-audio-classification` | Apache-2.0 | 315.70M | `0.30` *(±0.08 inc.)* | `garystafford/deepfake-audio-detection`: **`0.9011` pilot AUC** (`n=60`), **`0.8444` group-disjoint test AUC** (`n=60`, `76.7%` acc @ `0.18`) |
| **SyncDNA** | Lip-sync consistency | *None installed* | — | — | — | Marked **Unavailable** (scores are never fabricated) |

---

## Measured Hardware & Render Requirements

Measured via Win32 `GetProcessMemoryInfo` (actual OS working set including native PyTorch/OpenCV allocations):
- **Visual only (`SMOGY + EfficientNet-B4`):** **`1,034.7 MB` peak OS RSS** → Render **2 GB RAM (`standard`)** minimum.
- **Full multimodal (`+ XLS-R 53 audio`):** **`1,946.4 MB` peak OS RSS** → Render **4 GB RAM** recommended if all 3 models load in one container.
- **Video sampling:** `1 FPS` retained (`6.78s`, `6.0s` flagged on `video_tst_on_AR.mp4`) vs `2 FPS` (`11.90s`, `6.0s` flagged) and `3 FPS` (`30.21s`, `6.0s` flagged).

---

## Quick Start (Windows)

Double-click **`start.bat`** (reuses `backend\.venv` and cached weights, checks port conflicts, verifies `/health`, and opens `http://127.0.0.1:5173/`). Stop servers safely with **`stop.bat`**.

Manual PowerShell commands:
```powershell
# Backend
cd backend
.\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000

# Frontend
cd frontend
npm run dev -- --host 127.0.0.1 --port 5173
```

### Local URLs
- **New Analysis (default `/`):** http://127.0.0.1:5173/
- **Saved Reports:** http://127.0.0.1:5173/reports
- **Model Performance:** http://127.0.0.1:5173/performance
- **About System (MediaDNA):** http://127.0.0.1:5173/about
- **Backend API:** http://127.0.0.1:8000/
- **Swagger Docs:** http://127.0.0.1:8000/docs

---

## Key Features
- **Default New Analysis landing page** (`/`) defaulting to Image Analysis; explicit deep links (`/analysis/:id`) preserved.
- **Combined Video + Embedded Audio Analysis** (`Analyze embedded audio track` toggle, enabled by default) reusing AudioDNA with independent aligned timelines, separate duration breakdown donuts, waveform & STFT spectrogram views, and graceful no-audio/corrupted-audio handling.
- **Re-analysis & Revision History** preserving all previous versions with before/after comparison and in-flight duplicate locking (`HTTP 409`).
- **Duplicate Name Management** with case-insensitive DB-level uniqueness and dynamic suggestions modal.
- **Trust Passport** with SHA-256 file fingerprint, privacy-safe EXIF (GPS redacted), container metadata, and downloadable **REALVISION** PDF reports.
- **Fixed 3-Zone Collapsible Sidebar** (Top: Logo/New/Search · Scrollable Middle: Image/Video/Audio · Bottom Fixed: Saved Reports, Model Performance, About System, Krishna Vamshi).

---

## Known Limitations
- **Multilingual audio (Telugu/Hindi):** Not yet benchmarked on labeled non-English datasets at scale.
- **Pixel-level splicing masks:** Dedicated neural localization (e.g., TruFor/CAT-Net) is not integrated; localized cues rely on multi-scale tiles, person crops, ELA, FFT, and noise residuals.
- **SyncDNA lip-sync:** Unavailable in this CPU release.
- **Commercial license:** `SMOGY` is `CC-BY-NC-4.0`; set `AI_GEN_BACKEND=vit_ensemble` for commercial rollback considerations.
