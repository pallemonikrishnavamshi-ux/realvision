# SECURITY.md — REALVISION 2.0 Security & Privacy

**Developer:** Krishna Vamshi (Individual Project)

## Implemented Protections
- **Workspace isolation:** Signed HTTP-only cookie (`HMAC-SHA256`, `SameSite=Lax`, `WORKSPACE_COOKIE_SECURE=true` in production). Workspaces cannot read, rename, download, or delete each other's analyses.
- **Strict upload validation:** Extension allowlist + magic-byte signature verification (JPEG, PNG, WebP, BMP; MP4, MOV, AVI, MKV, WebM; WAV, MP3, FLAC, M4A, OGG) + file size and duration limits.
- **Path traversal defense:** Safe UUID storage names + `resolve_safe_path()` containment checks.
- **Privacy-safe EXIF:** GPS coordinates are redacted before saving or returning metadata.
- **Safe API errors:** Internal filesystem paths and stack traces are never returned in HTTP 500 JSON responses.
- **Repository hygiene:** `.gitignore` excludes `.env`, `*.db`, `*.db-wal`, `*.db-shm`, `backend/data/storage/`, backups, audio pilots, and large model weights.

## Production Recommendations Before Public Multi-User Launch
- Add full user accounts (OAuth/JWT) + per-IP rate limiting (e.g., `slowapi`) if opening REALVISION beyond private individual use.
- Keep `SECRET_KEY` strong and managed strictly via Render environment variables.
- Never commit Hugging Face tokens, Render API keys, or uploaded user media.
