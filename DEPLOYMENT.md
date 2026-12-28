# DEPLOYMENT.md — REALVISION 2.0 on Render

**Developer:** Krishna Vamshi (Individual Project)

## Selected Architecture: Unified Docker Web Service
`Dockerfile` uses a **2-stage build** (`node:20-alpine` → `python:3.12-slim` with `ffmpeg` & `libsndfile1`):
- Serves compiled React UI + FastAPI APIs from **one single public URL**.
- Eliminates CORS and cross-origin cookie failures.
- Preserves SPA deep links (`/`, `/reports`, `/performance`, `/about`, `/analysis/:id`) via FastAPI fallback in `backend/app/main.py`.

## Measured Hosting Requirements & Cost Honesty
Measured via Win32 `GetProcessMemoryInfo` (true OS working set including native PyTorch/OpenCV allocations):

| Configuration | Peak OS RSS | Free Tier (512 MB)? | Recommended Render Plan |
|---|---:|---|---|
| Visual only (`SMOGY + EfficientNet-B4`, `AUDIO_ENABLED=false`) | **`1,034.7 MB`** | **No (OOM)** | **Standard (`2 GB` RAM)** |
| Full Multimodal (`+ Gustking XLS-R 53` audio, `AUDIO_ENABLED=true`) | **`1,946.4 MB`** | **No (OOM)** | **Pro / Standard Plus (`4 GB` RAM)** |

> *Do not activate paid plans without reviewing current official pricing on https://render.com/pricing.*

## Step-by-Step First-Time Render Setup
1. Push your verified code to GitHub (see `GITHUB_SETUP.md`).
2. Sign in to https://dashboard.render.com and connect your GitHub account.
3. Grant Render access to your **`realvision`** repository.
4. Click **New → Blueprint**, select **`realvision`**, branch **`main`**, and inspect `render.yaml`.
5. Confirm environment variables (`SECRET_KEY` auto-generated, `DATABASE_URL` linked to `realvision-db`, `WORKSPACE_COOKIE_SECURE=true`).
6. Choose your approved RAM plan (**4 GB** for full multimodal, or **2 GB** with `AUDIO_ENABLED=false`), plus a persistent disk mounted at `/app/data` (10 GB) so model caches, uploaded media, and reports survive redeployments.
7. Click **Apply** and monitor **Logs** until you see `REALVISION database initialized (production)` and `/health` passes.
8. Open your assigned URL (e.g. `https://realvision.onrender.com/`) and confirm it loads **New Analysis** cleanly.

## Continuous Deployment Workflow
```
Antigravity → Local Tests → git push origin main → GitHub Actions CI → Render Auto-Deploy → Same Public URL
```
Set Render's **Auto-Deploy** to **After CI Checks Pass** so broken builds never overwrite the live website.

## Model Licensing Disclosure
- `Smogy/SMOGY-Ai-images-detector`: **CC-BY-NC-4.0** (non-commercial/research only; set `AI_GEN_BACKEND=vit_ensemble` for rollback/license review).
- `Fealtyy/deepfake-detector-efficientnet-b4`: **MIT**.
- `Gustking/wav2vec2-large-xlsr-deepfake-audio-classification`: **Apache-2.0**.

## Rollback & Database Backup
- **App rollback:** Use Render Dashboard → **Deploys → Rollback** to any previous successful build, or `git revert <hash>` and push.
- **Postgres backup:** Enable scheduled backups in Render PostgreSQL (note: Render Free Postgres expires and should be upgraded before long-term production).
