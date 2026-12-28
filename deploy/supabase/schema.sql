-- ============================================================
-- REALVISION 2.0 — Supabase PostgreSQL Schema (Idempotent)
-- Run in Supabase Dashboard -> SQL Editor (safe to re-run).
-- Preserves existing rows; never drops tables.
-- ============================================================

CREATE TABLE IF NOT EXISTS analysis_sessions (
    id VARCHAR(32) PRIMARY KEY,
    workspace_id VARCHAR(64) NOT NULL,
    title VARCHAR(200) NOT NULL,
    normalized_title VARCHAR(220),
    media_type VARCHAR(16) NOT NULL,
    original_filename VARCHAR(255) NOT NULL,
    media_storage_key VARCHAR(512),
    media_mime_type VARCHAR(100),
    file_size_bytes INTEGER NOT NULL DEFAULT 0,
    metadata_json JSONB,
    parent_analysis_id VARCHAR(32),
    root_analysis_id VARCHAR(32),
    revision_number INTEGER NOT NULL DEFAULT 1,
    status VARCHAR(24) NOT NULL DEFAULT 'pending',
    progress INTEGER NOT NULL DEFAULT 0,
    progress_stage VARCHAR(120),
    error_message TEXT,
    summary_verdict VARCHAR(64),
    summary_confidence DOUBLE PRECISION,
    explanation_json JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_analysis_sessions_ws_created ON analysis_sessions (workspace_id, created_at);
CREATE INDEX IF NOT EXISTS ix_analysis_sessions_ws_media ON analysis_sessions (workspace_id, media_type);
CREATE INDEX IF NOT EXISTS ix_analysis_sessions_root ON analysis_sessions (root_analysis_id);
CREATE UNIQUE INDEX IF NOT EXISTS uq_analysis_ws_norm_title ON analysis_sessions (workspace_id, normalized_title);

CREATE TABLE IF NOT EXISTS analysis_results (
    id VARCHAR(32) PRIMARY KEY,
    analysis_id VARCHAR(32) NOT NULL REFERENCES analysis_sessions(id) ON DELETE CASCADE,
    task VARCHAR(64) NOT NULL,
    model_name VARCHAR(200) NOT NULL,
    model_version VARCHAR(64) NOT NULL,
    status VARCHAR(32) NOT NULL,
    prediction VARCHAR(64),
    confidence DOUBLE PRECISION,
    threshold DOUBLE PRECISION,
    inference_duration_ms DOUBLE PRECISION,
    result_data JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_analysis_results_analysis_id ON analysis_results (analysis_id);

CREATE TABLE IF NOT EXISTS forensic_evidence (
    id VARCHAR(32) PRIMARY KEY,
    analysis_id VARCHAR(32) NOT NULL REFERENCES analysis_sessions(id) ON DELETE CASCADE,
    evidence_type VARCHAR(64) NOT NULL,
    label VARCHAR(160) NOT NULL,
    measurements JSONB,
    visualization_key VARCHAR(512),
    explanation TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_forensic_evidence_analysis_id ON forensic_evidence (analysis_id);

CREATE TABLE IF NOT EXISTS video_segments (
    id VARCHAR(32) PRIMARY KEY,
    analysis_id VARCHAR(32) NOT NULL REFERENCES analysis_sessions(id) ON DELETE CASCADE,
    start_time_s DOUBLE PRECISION NOT NULL,
    end_time_s DOUBLE PRECISION NOT NULL,
    category VARCHAR(48) NOT NULL,
    frame_count INTEGER NOT NULL DEFAULT 1,
    avg_ai_score DOUBLE PRECISION,
    avg_deepfake_score DOUBLE PRECISION,
    max_score DOUBLE PRECISION,
    representative_frame_key VARCHAR(512),
    representative_heatmap_key VARCHAR(512),
    representative_timestamp_s DOUBLE PRECISION,
    notes TEXT
);

CREATE INDEX IF NOT EXISTS ix_video_segments_analysis_id ON video_segments (analysis_id);

CREATE TABLE IF NOT EXISTS reports (
    id VARCHAR(32) PRIMARY KEY,
    analysis_id VARCHAR(32) NOT NULL REFERENCES analysis_sessions(id) ON DELETE CASCADE,
    report_code VARCHAR(64) NOT NULL UNIQUE,
    generated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    file_size_bytes INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS ix_reports_analysis_id ON reports (analysis_id);

-- Lock down direct PostgREST / anon API access via Row Level Security (RLS).
-- No public policies are defined, so anon/authenticated API keys cannot read or
-- modify any user's analyses. The REALVISION FastAPI backend connects directly
-- over PostgreSQL (DATABASE_URL) and enforces workspace isolation per session.
ALTER TABLE analysis_sessions ENABLE ROW LEVEL SECURITY;
ALTER TABLE analysis_results ENABLE ROW LEVEL SECURITY;
ALTER TABLE forensic_evidence ENABLE ROW LEVEL SECURITY;
ALTER TABLE video_segments ENABLE ROW LEVEL SECURITY;
ALTER TABLE reports ENABLE ROW LEVEL SECURITY;

-- Private Storage Bucket Setup (in Supabase Dashboard -> Storage):
-- 1. Create a bucket named: realvision-media
-- 2. Keep "Public bucket" OFF (private only; accessed via backend service_role key / signed URLs).
