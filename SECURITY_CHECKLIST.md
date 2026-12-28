# SECURITY_CHECKLIST.md — REALVISION 3.0

| Control | Status | Verification |
|---|---|---|
| **HMAC-signed workspace isolation** | Active & verified | `X-TruePixel-Workspace` header / `HttpOnly; SameSite=None; Secure` cookie / `?ws=` query token verified (`404` on foreign/missing token) |
| **Magic-byte upload validation** | Active & verified | `verify_image_signature`, `verify_video_signature`, `verify_audio_signature` reject spoofed extensions & empty files |
| **Upload size & duration caps** | Active | Image `10 MB`, Video `25 MB / 60s`, Audio `15 MB / 120s`, concurrent video job semaphore (`1`) |
| **Per-IP rate limiting** | Active | `120 req/min` API, `15 req/min` heavy analysis POSTs (uses `CF-Connecting-IP` / `X-Forwarded-For`) |
| **Restricted CORS** | Active & verified | Exact origin `https://realvision-neon.vercel.app` allowed; arbitrary origins return `400` with no `ACAO` header |
| **Path traversal defense** | Active | `resolve_safe_path()` enforces prefix containment inside storage base directory |
| **Request query secret hygiene** | Active | `main.py` logs `request.url.path` only (never `?ws=` tokens or uploaded payloads) |
| **Supabase Row Level Security (RLS)** | Enabled & verified | All 5 tables have `rowsecurity = true` with zero public PostgREST policies |
| **Private media bucket** | Verified | `realvision-media` has `Public: OFF` (no anonymous access) |
| **Zero secrets in Git / Vercel** | Verified | `.env` gitignored; `0` API keys, passwords, or service role keys in Git history or Vercel frontend env |
| **Temporary file cleanup** | Active | `finally: unlink(missing_ok=True)` cleans video/audio temp files after extraction/inference |
