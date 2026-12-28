---
title: REALVISION API
emoji: 🔍
colorFrom: indigo
colorTo: slate
sdk: docker
app_port: 7860
pinned: false
license: cc-by-nc-4.0
---

# REALVISION 2.0 — FastAPI Multimodal Forensics Backend

**Developer:** Krishna Vamshi (Individual Project)  
**Engine:** MediaDNA (`PixelDNA`, `VideoDNA`, `AudioDNA`)

This Docker Space powers the **REALVISION 2.0** backend API on CPU hardware (`2 vCPU / 16 GB RAM`):
- `GET /health` — fast readiness check (no model inference)
- `POST /api/analysis/image` — SMOGY Swin-Base + regional + ELA/FFT/Noise/EXIF
- `POST /api/analysis/video` — automatic visual (`1 FPS`) + embedded audio extraction (`AudioDNA`)
- `POST /api/analysis/audio` — Gustking XLS-R 53 multilingual synthetic speech detection
- `POST /api/analyses/{id}/reanalyze` — revision-safe re-analysis

> **License Note:** `Smogy/SMOGY-Ai-images-detector` carries a **CC-BY-NC-4.0** (non-commercial) license; `EfficientNet-B4` is **MIT**; `Gustking XLS-R 53` is **Apache-2.0**.

### Required Space Secrets
- `SECRET_KEY` — strong random signing secret
- `DATABASE_URL` — Supabase PostgreSQL connection string
- `FRONTEND_ORIGIN` — your Vercel URL (e.g. `https://realvision.vercel.app`)
- `STORAGE_BACKEND` — `supabase`
- `SUPABASE_URL` — Supabase project URL
- `SUPABASE_SERVICE_ROLE_KEY` — Supabase service role key *(never expose to frontend)*
- `SUPABASE_STORAGE_BUCKET` — `realvision-media`
