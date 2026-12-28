# FREE_DEPLOYMENT_GUIDE.md — Zero-Cost Cloud Deployment for REALVISION 2.0

**Developer:** Krishna Vamshi (Individual Project)  
**GitHub Repo:** `https://github.com/pallemonikrishnavamshi-ux/realvision` (branch: `main`)  
**Target Monthly Cost:** **`$0 / month`**

---

## Verified Free-Tier Architecture & Limits

| Layer | Platform | Free-Tier Limits | Notes |
|---|---|---|---|
| **Source & CI** | **GitHub** | Unlimited public/private repos, Actions minutes | Already connected at `origin/main`. |
| **Frontend** | **Vercel (Hobby)** | Static React + Vite, custom HTTPS URL, auto-deploy | Always serves `/` → New Analysis (`frontend/vercel.json`). |
| **Backend + AI** | **Hugging Face Spaces (CPU Basic)** | **2 vCPU · 16 GB RAM · 50 GB ephemeral disk · port `7860`** | Easily fits REALVISION's `1,946.4 MB` peak OS RSS! Sleeps after **48h** inactivity (cold start ~30–60s). |
| **DB + Private Storage** | **Supabase (Free)** | **500 MB Postgres · 1 GB file storage (50 MB/file) · 5 GB egress/mo** | Pauses after **7 days** inactivity (restorable within 90 days; no automatic backups). |
| **Fallback Option** | **Cloudflare Tunnel (`cloudflared`)** | Free HTTPS tunnel to your 16 GB Windows laptop | Use if HF account doesn't permit free Docker Spaces. |

---

## Step 1 — Create Supabase Project (Database + Private Storage)
1. Sign up at https://supabase.com → **New Project** (name: `realvision`, choose nearest region, save the DB password safely).
2. Open **SQL Editor** → paste and run **`deploy/supabase/schema.sql`**.
3. Open **Storage** → **New bucket**:
   - Name: **`realvision-media`**
   - **Public bucket: OFF** *(keep private!)*.
4. Copy these 3 values from **Project Settings** (keep secret — never put in Vercel!):
   - `DATABASE_URL` (use the **Transaction / Session Pooler** IPv4 connection string from **Connect → ORMs → SQLAlchemy**)
   - `SUPABASE_URL` (`https://<project-ref>.supabase.co`)
   - `SUPABASE_SERVICE_ROLE_KEY` (Project Settings → API → `service_role`)

---

## Step 2 — Create Hugging Face Docker Space (Backend + AI Inference)
1. Sign in at https://huggingface.co → **New Space**:
   - Name: **`realvision-api`**
   - SDK: **Docker**
   - Hardware: **CPU basic (Free — 2 vCPU, 16 GB RAM)**
   - Visibility: **Public** or **Private** (use Public if Vercel calls it directly without extra auth headers).
2. Open Space **Settings → Variables and secrets** and add:
   - **Secret** `SECRET_KEY` = any long random string (e.g. 48+ chars)
   - **Secret** `DATABASE_URL` = your Supabase PostgreSQL pooler URL
   - **Secret** `SUPABASE_URL` = `https://<project-ref>.supabase.co`
   - **Secret** `SUPABASE_SERVICE_ROLE_KEY` = your Supabase `service_role` key
   - **Variable** `STORAGE_BACKEND` = `supabase`
   - **Variable** `SUPABASE_STORAGE_BUCKET` = `realvision-media`
   - **Variable** `FRONTEND_ORIGIN` = `https://<your-project>.vercel.app` *(update right after Step 4)*
   - **Variable** `AUDIO_ENABLED` = `true`
   - **Variable** `AI_GEN_BACKEND` = `smogy`
3. Create an access token with **Write** scope at https://huggingface.co/settings/tokens (do **not** paste it in chat!).

---

## Step 3 — Enable Automatic GitHub → Hugging Face Sync
1. Open `https://github.com/pallemonikrishnavamshi-ux/realvision/settings/secrets/actions`.
2. Add two **Repository secrets**:
   - `HF_TOKEN` = your Hugging Face Write token
   - `HF_SPACE_REPO` = `<your-hf-username>/realvision-api`
3. Go to **Actions → Sync Backend to Hugging Face Space → Run workflow** (after this, every push to `main` touching `backend/` automatically syncs!).
4. Wait ~4–6 min for the Docker build on HF Spaces, then verify:
   `https://<your-hf-username>-realvision-api.hf.space/health`

---

## Step 4 — Deploy Frontend on Vercel
1. Sign in at https://vercel.com with GitHub → **Add New Project**.
2. Import **`pallemonikrishnavamshi-ux/realvision`**.
3. Configure:
   - **Framework Preset:** `Vite`
   - **Root Directory:** `frontend`
   - **Build Command:** `npm run build`
   - **Output Directory:** `dist`
4. Add **Environment Variable**:
   - `VITE_API_BASE_URL` = `https://<your-hf-username>-realvision-api.hf.space` *(no trailing slash!)*
5. Click **Deploy**.
6. Copy your live Vercel URL (e.g. `https://realvision-xxxx.vercel.app`) and paste it into HF Space `FRONTEND_ORIGIN`, then restart the Space.

---

## Optional Free Fallback — Cloudflare Tunnel (If HF Docker Space Is Unavailable)
Run locally on your 16 GB laptop using `start.bat` + Cloudflare Quick Tunnel:
```powershell
winget install Cloudflare.cloudflared
cloudflared tunnel --url http://127.0.0.1:8000
```
Set `VITE_API_BASE_URL` in Vercel to the printed `https://*.trycloudflare.com` URL (note: laptop must stay on when using Cloudflare Tunnel).

---

## Future Update & Rollback Workflow
```powershell
git add .
git commit -m "Describe update"
git push origin main
```
- **Vercel** automatically rebuilds the frontend on every push to `main`.
- **GitHub Actions** automatically runs CI (`pytest` + `vite build` + Hooks check) and syncs backend updates to **Hugging Face Spaces**.
- **Rollback:** `git revert <commit>` + `git push origin main`, or use **Vercel → Deployments → Promote Previous**.
- **Local SQLite safety:** Your local `backend/data/truepixel.db` is untouched and excluded from Git.
