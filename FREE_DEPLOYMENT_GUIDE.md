# FREE_DEPLOYMENT_GUIDE.md — Zero-Cost Cloud Architecture for REALVISION 2.0

**Developer:** Krishna Vamshi (Individual Project)  
**GitHub Repo:** `https://github.com/pallemonikrishnavamshi-ux/realvision` (branch: `main`)  
**Target Monthly Cost:** **`$0 / month`**

---

## Current `$0/mo` Architecture (Updated After HF Spaces Check)

Hugging Face Docker/Gradio Spaces require a paid plan on this account (only Static Spaces are free), so we skip HF hosting entirely while keeping all pretrained Hugging Face model weights and detection thresholds unchanged:

| Layer | Platform | Free-Tier Limits | Status |
|---|---|---|---|
| **Source & CI** | **GitHub** | Free repo + Actions minutes | Connected (`origin/main`) |
| **Frontend** | **Vercel (Hobby)** | Static React + Vite HTTPS, auto-deploy on push to `main` | Signed in (`krishnavamshi2`), awaiting public backend URL for `VITE_API_BASE_URL` |
| **Backend + AI** | **Local FastAPI + PyTorch CPU** + **Cloudflare Quick Tunnel** (`cloudflared`) | Uses your 16 GB laptop (fits `1,946.4 MB` peak OS RSS) | Local backend running healthy on `127.0.0.1:8000`; `cloudflared` installed (`2026.12.2`); note `trycloudflare.com` / `argotunnel.com` TLS reset on restricted networks (see note below) |
| **Database + Private Storage** | **Supabase (Free)** | `500 MB` Postgres · `1 GB` private storage (`50 MB`/file) · `5 GB` egress/mo · pauses after 7d inactivity | Project `realvision` (`eyyzrvgholjanciicxqd`) Healthy, 5 tables + 14 indexes + RLS enabled, private bucket `realvision-media` created |

---

## One-Time Secure `.env` Setup (Never Commit `.env`!)

A gitignored `.env` template was created at the project root with a freshly generated random `SECRET_KEY`.
Open `.env` locally in Notepad/VS Code and fill in **only** these 3 lines from Supabase Dashboard:

1. Uncomment and paste **`DATABASE_URL`** (Supabase → **Connect → ORMs → SQLAlchemy** — use the IPv4 Session Pooler URL on port `5432`, or Transaction Pooler on `:6543`, which is also supported by `session.py`).
2. Paste **`SUPABASE_SERVICE_ROLE_KEY`** (Supabase → **Project Settings → API → `service_role`**).
3. Change **`STORAGE_BACKEND=local`** to **`STORAGE_BACKEND=supabase`**.
4. Once Vercel deploys, update **`FRONTEND_ORIGIN`** to your exact Vercel URL (e.g. `https://realvision-xxxx.vercel.app`).

---

## Windows Start / Stop / Update Scripts

| Script | Purpose |
|---|---|
| `start_realvision.bat` | Starts FastAPI backend on `127.0.0.1:8000` (skips duplicates, probes `/health`) |
| `start_tunnel.bat` | Starts Cloudflare Quick Tunnel (`cloudflared`) and prints the public `https://*.trycloudflare.com` URL |
| `start_deployment.bat` | One-click launcher: starts backend + Cloudflare Quick Tunnel |
| `stop_deployment.bat` | Stops `cloudflared.exe` and port `8000` / `5173` listeners without touching DB or media |
| `update_deployment.bat` | Pulls `origin/main`, installs deps, runs `pytest`, and restarts backend **without** dropping the tunnel URL |

### Future Update Workflow
- **Frontend updates:** `git commit` → `git push origin main` → **Vercel automatically rebuilds & deploys**.
- **Backend updates:** Run `update_deployment.bat` locally *(Vercel does NOT update your local backend)*.
- **When a Quick Tunnel URL changes** (e.g. after laptop restart): run `start_deployment.bat`, copy the new `https://*.trycloudflare.com` URL, update `VITE_API_BASE_URL` in **Vercel → Settings → Environment Variables**, and click **Redeploy**.

---

## Known Limitations
- **Laptop availability:** With local inference + tunnel, your laptop must remain awake and online for public visitors to run analyses.
- **Quick Tunnel URL rotation:** Account-less `trycloudflare.com` URLs change each time `cloudflared` restarts.
- **Network restriction notice:** On networks/ISPs that reset TLS connections to `api.trycloudflare.com` and `region1.v2.argotunnel.com` (`curl exit 35`), switch to an unrestricted network (e.g. mobile hotspot or home broadband) or use an approved alternative free tunnel (e.g. `ngrok` free static domain) before updating `VITE_API_BASE_URL`.
- **Supabase Free pause:** Project pauses after 7 days of inactivity (restorable within 90 days; no automatic backups).
- **Model licensing:** `Smogy/SMOGY-Ai-images-detector` carries **CC-BY-NC-4.0** (non-commercial); EfficientNet-B4 is **MIT**; XLS-R 53 audio is **Apache-2.0**.
