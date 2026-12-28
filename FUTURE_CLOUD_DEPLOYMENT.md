# FUTURE_CLOUD_DEPLOYMENT.md — Permanent Cloud Migration Roadmap

**Developer:** Krishna Vamshi (Individual Project)  
**Status:** Permanent cloud migration postponed (Oracle Cloud currently requires payment-card verification; HF Docker/Gradio requires PRO on this account). Zero paid infrastructure is active today (`$0/mo`).

## Ready-to-Migrate Artifacts Already in Repo
- `deploy/hf_space/Dockerfile` + `deploy/hf_space/README.md` (Python 3.12-slim, CPU PyTorch, `psycopg[binary]`, port `7860`, non-root uid `1000`)
- `Dockerfile` + `.dockerignore` (unified container option)
- `deploy/supabase/schema.sql` (PostgreSQL schema + 14 indexes + RLS enabled)
- `backend/app/services/storage.py` (`SupabaseStorageService` private bucket client)
- `frontend/vercel.json` (stays on Vercel Hobby unchanged — only update `VITE_API_BASE_URL` on cutover!)

## Resource Requirements (Measured OS Process RSS)
- **Visual-only (`SMOGY` + `EfficientNet-B4` + `YuNet` + `SSDLite`):** `~1,035 MB` peak RSS → requires **≥ 2 GB RAM** host.
- **Full Multimodal (+ `XLS-R 53` Audio + `CommunityForensics` Verifier):** **`~1,946–2,300 MB` peak RSS** → recommend **≥ 4 GB RAM** (2+ vCPU) for smooth concurrent reliability.

## Compatible Future Hosting Targets
| Platform | Minimum Tier Needed | Migration Effort |
|---|---|---|
| **Oracle Cloud Always Free (ARM)** | VM.Standard.A1.Flex (`4 OCPU / 24 GB RAM`) | Low — run `Dockerfile`, set `.env` pointing to Supabase, point Vercel `VITE_API_BASE_URL` *(requires card verification)* |
| **Hugging Face Spaces (Docker)** | CPU Basic (`2 vCPU / 16 GB RAM`) | Lowest — push via `.github/workflows/deploy-hf-space.yml` *(requires account eligibility)* |
| **Google Cloud Run / AWS App Runner / Azure Container Apps** | `4 GB RAM / 2 vCPU`, scale-to-zero | Low — deploy `Dockerfile` with `PORT=7860` & Supabase secrets |

**Frontend never needs rebuilding for a domain change** — only update `VITE_API_BASE_URL` in Vercel and `FRONTEND_ORIGIN` on the backend.
