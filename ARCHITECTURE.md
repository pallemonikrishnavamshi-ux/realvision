# TRUEPIXEL — System Architecture

## High-Level Flow

```text
React/TypeScript SPA (Vite)
        │  HTTPS / Credentials (Signed HTTP-Only Workspace Cookie)
        ▼
FastAPI Backend (Uvicorn)
  ├── Security & Validation (extensions, magic bytes, size limits, HMAC workspace isolation)
  ├── SQLAlchemy ORM ──► SQLite (local) / PostgreSQL (Render prod)
  ├── Private Object Storage ──► local private dir (dev) / configurable bucket (prod)
  ├── Analysis Service
  │     ├── ML Model Registry (CPU, thread-safe lazy cache)
  │     │     ├── CommunityForensics ViT-Small (AI-generated image detection)
  │     │     ├── OpenCV Face Detector (Haar Cascade / optional ResNet-10 SSD)
  │     │     ├── EfficientNet-B4 Deepfake Detector (face-gated)
  │     │     └── Explainability (ViT gradient patch attribution + CNN Grad-CAM)
  │     ├── Traditional Forensics (ELA, 2D FFT, privacy-safe EXIF, noise residuals)
  │     ├── Video Pipeline (OpenCV frame sampler, single-concurrency semaphore, interval aggregator)
  │     └── ReportLab PDF Generator (embeds persisted results + visualizations)
  └── Evaluation Loader ──► reads genuine evaluation/metrics/latest_evaluation.json
```

## API Contract

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Service health & configured processing limits |
| `GET` | `/health/models` | Live model readiness, loaded status & errors |
| `POST` | `/api/workspace/init` | Issues signed anonymous workspace cookie |
| `POST` | `/api/analysis/image` | Uploads & analyzes image synchronously |
| `POST` | `/api/analysis/video` | Validates & queues background video job (HTTP 202) |
| `GET` | `/api/jobs/{job_id}` | Polls video job progress & completed result |
| `GET` | `/api/analyses` | Searches & lists workspace-isolated analysis history |
| `GET` | `/api/analyses/{id}` | Full analysis session detail |
| `PATCH` | `/api/analyses/{id}` | Rename analysis session |
| `DELETE` | `/api/analyses/{id}` | Delete session + persisted media files |
| `GET` | `/api/analyses/{id}/media?asset=...` | Serves authorized private media/visualization assets |
| `GET` | `/api/analyses/{id}/report` | Generates & streams downloadable ReportLab PDF |
| `GET` | `/api/models` | Live technical metadata for configured models |
| `GET` | `/api/models/performance` | Genuine held-out evaluation metrics & confusion matrices |

## Database Schema

- **`analysis_sessions`**: id, workspace_id, title, media_type, original_filename, media_storage_key, status, progress, progress_stage, error_message, summary_verdict, summary_confidence, explanation_json, metadata_json, timestamps.
- **`analysis_results`**: per-task model name, version, status, prediction, confidence, threshold, inference_duration_ms, structured `result_data`.
- **`forensic_evidence`**: evidence_type (`ai_heatmap`, `ai_heatmap_overlay`, `face_gradcam`, `face_gradcam_overlay`, `ela`, `fft`, `noise_consistency`, `exif`), label, measurements JSON, visualization_key, explanation.
- **`video_segments`**: start/end timestamps, category, frame_count, avg_ai_score, avg_deepfake_score, max_score, representative frame/heatmap keys, notes.
- **`reports`**: audit record of generated PDF report codes, timestamps, and byte size.

## Security & Isolation

- Signed HMAC-SHA256 HTTP-only cookie (`truepixel_workspace`) enforces workspace ownership across history, media serving, rename, delete, and PDF downloads.
- Upload validation checks extension, non-empty payload, configured byte limits, and binary magic signatures (`JPEG`, `PNG`, `WebP`, `BMP`, `MP4/MOV ftyp`, `AVI`, `EBML/MKV/WebM`).
- Storage keys are UUID-based and verified via `resolve_safe_path()` to prevent path traversal.
- EXIF GPS and maker-note tags are stripped before persistence and display.
- Temporary video files are always deleted in a `finally` block.
