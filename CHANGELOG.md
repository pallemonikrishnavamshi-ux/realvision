# CHANGELOG — REALVISION

## v2.0.1 (2026-12-28) — Automatic Multimodal & Cloud Deployment Ready
- Made embedded video audio analysis **fully automatic** (no manual checkbox required); videos without audio cleanly display `Audio Track: Not Present` / `Audio Analysis: Not Applicable`.
- Added explicit **Combined Findings** panel separating visual and audio assessments without averaging unrelated probabilities.
- Upgraded `Dockerfile` to a unified 2-stage build (Node 20 → Python 3.12 + FFmpeg + `libsndfile1`) serving the compiled React UI directly from FastAPI (`STATIC_DIR`).
- Upgraded `render.yaml` to a single unified Docker Web Service (`realvision`) with honest 2 GB / 4 GB RAM documentation and persistent `/app/data` disk.
- Added `.github/workflows/ci.yml` CI workflow (`pytest`, automatic video/audio routing unit test, `tsc -b && vite build`, React Hooks ordering scan).
- Untracked local SQLite `backend/data/truepixel.db-shm` & `-wal` files from Git (kept intact on disk) and hardened `.gitignore`, `.dockerignore`, `.env.example`.
- Added `GITHUB_SETUP.md`, `DEPLOYMENT.md`, `SECURITY.md`, and `CHANGELOG.md`.

## v2.0.0 (2026-12-28) — REALVISION 2.0 Rebrand & MediaDNA
- Rebranded user-facing UI, PDF reports (`RV-...`), Swagger docs, and `/health` to **REALVISION 2.0** (Developer: **Krishna Vamshi — Individual Project**); removed `Team Null Pointer` branding.
- Introduced **MediaDNA** modular layout (`PixelDNA`, `VideoDNA`, `AudioDNA`, `SyncDNA` marked unavailable, `Adaptive Evidence Fusion`, `Confidence Calibration`, `Uncertainty Shield`, `Forensic X-Ray`, `Trust Passport` SHA-256).
- Added combined video + embedded audio extraction reusing `AudioDNA` (`Gustking XLS-R 53`), aligned clickable Visual & Audio timelines, and Windows `start.bat` / `stop.bat`.

## v1.5.0 (2026-12-27) — AudioDNA & History Management
- Evaluated 7 pretrained audio anti-spoofing models; selected **`Gustking/wav2vec2-large-xlsr-deepfake-audio-classification`** (Apache-2.0, `0.9011` pilot AUC, `0.8444` group-disjoint held-out test AUC, threshold `0.30`).
- Added Re-analysis & Revision History, Duplicate Name Management (`409 DUPLICATE_TITLE` + suggestions), fixed 3-zone collapsible sidebar, non-overlapping video duration donut chart, and React Hooks `ErrorBoundary` fix.
