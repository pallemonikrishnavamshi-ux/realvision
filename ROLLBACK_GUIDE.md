# ROLLBACK_GUIDE.md — REALVISION 3.0 Recovery & Rollback

**Developer:** Krishna Vamshi (Individual Project)

## 1. Roll Back AI Models via `.env` (No Code Change Needed)
- Roll back global AI detector from `SMOGY` (`v4.0-smogy`) to `v3.0` Platt-calibrated ViT ensemble:
  ```env
  AI_GEN_BACKEND=vit_ensemble
  ```
- Disable secondary CF regional verifier (revert to legacy single-model regional):
  ```env
  ENABLE_REGIONAL_SECONDARY_VERIFIER=false
  ```
- Disable multi-frame facial corroboration:
  ```env
  VIDEO_REQUIRE_CORROBORATED_FACE=false
  ```
- Disable audio deepfake detection:
  ```env
  AUDIO_ENABLED=false
  ```
Restart port `8000` with `stop_deployment.bat` then `start_realvision.bat`.

## 2. Roll Back Code & Production Frontend
- **Local / Git:** `git checkout main` (or `git revert <bad_commit>` + `git push origin main`).
- **Vercel:** Open `https://vercel.com/krishnavamshi2/realvision/deployments` → click **`...`** on last known green deployment → **Instant Rollback**.

## 3. Restore Local SQLite Database Backups
Preserved backups live under `backend/data/`:
- `backup_before_realvision3_*/truepixel.db` (created before REALVISION 3.0 changes)
- `backup_before_realvision2_20261228_112800/truepixel.db`
- `backup_before_master_v5_20261227_035608/truepixel.db`
- `backup_before_history_fix_20261227_011038/truepixel.db`

Stop backend first (`stop_deployment.bat`), copy the backup file to `backend/data/truepixel.db`, then run `start_realvision.bat`.

## 4. Recover After Laptop Restart (Live Website + Cloudflare Tunnel)
1. Run `start_deployment.bat` (starts FastAPI on `127.0.0.1:8000` + Cloudflare Quick Tunnel).
2. Copy the newly printed `https://*.trycloudflare.com` URL.
3. Open **Vercel → `realvision` → Settings → Environment Variables**, update `VITE_API_BASE_URL` (no trailing slash), and click **Redeploy**.
4. Verify `https://realvision-neon.vercel.app/` connects cleanly.
