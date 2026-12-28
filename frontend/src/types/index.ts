export type MediaType = 'image' | 'video' | 'audio';
export type AnalysisMode = 'standard' | 'advanced';

export interface AnalysisResult {
  id: string;
  task: string;
  model_name: string;
  model_version: string;
  status: string;
  prediction: string | null;
  confidence: number | null;
  threshold: number | null;
  inference_duration_ms: number | null;
  result_data: Record<string, unknown> | null;
}

export interface ForensicEvidence {
  id: string;
  evidence_type: string;
  label: string;
  measurements: Record<string, unknown> | null;
  visualization_url: string | null;
  explanation: string;
}

export interface VideoSegment {
  id: string;
  start_time_s: number;
  end_time_s: number;
  category: 'no_anomaly' | 'ai_generated' | 'facial_manipulation' | 'inconclusive' | 'not_analyzed' | string;
  frame_count: number;
  avg_ai_score: number | null;
  avg_deepfake_score: number | null;
  max_score: number | null;
  representative_frame_url: string | null;
  representative_heatmap_url: string | null;
  representative_timestamp_s: number | null;
  notes: string | null;
}

export interface AnalysisSummary {
  id: string;
  title: string;
  media_type: MediaType;
  original_filename: string;
  file_size_bytes: number;
  status: 'pending' | 'processing' | 'completed' | 'failed' | string;
  progress: number;
  progress_stage: string | null;
  summary_verdict: string | null;
  summary_confidence: number | null;
  thumbnail_url: string | null;
  parent_analysis_id?: string | null;
  root_analysis_id?: string | null;
  revision_number?: number;
  revision_count?: number;
  has_original_media?: boolean;
  model_version_summary?: string | null;
  created_at: string;
  updated_at: string;
}

export interface TitleCheckResponse {
  available: boolean;
  normalized_title: string;
  message?: string | null;
  suggestions: string[];
}

export interface ReanalyzeResponse {
  mode: 'sync' | 'async' | string;
  job_id: string;
  analysis_id: string;
  status: string;
  progress: number;
  stage: string | null;
  analysis: AnalysisDetail | null;
}

export interface RevisionEntry {
  id: string;
  title: string;
  parent_analysis_id: string | null;
  root_analysis_id: string | null;
  revision_number: number;
  status: string;
  summary_verdict: string | null;
  summary_confidence: number | null;
  model_name: string | null;
  model_version: string | null;
  scores_by_task: Record<string, number | null>;
  created_at: string;
}

export interface RevisionsResponse {
  root_analysis_id: string;
  current_analysis_id: string;
  revisions: RevisionEntry[];
  comparison: {
    previous_id: string;
    previous_revision: number;
    previous_model: string | null;
    previous_version: string | null;
    previous_verdict: string | null;
    previous_score: number | null;
    previous_scores_by_task: Record<string, number | null>;
    latest_id: string;
    latest_revision: number;
    latest_model: string | null;
    latest_version: string | null;
    latest_verdict: string | null;
    latest_score: number | null;
    latest_scores_by_task: Record<string, number | null>;
    verdict_changed: boolean;
    note: string;
  } | null;
}

export interface AnalysisExplanation {
  verdict?: string;
  headline?: string;
  confidence_note?: string;
  what?: string[];
  why?: string[];
  where?: string;
  limitations?: string[];
  inconclusive?: boolean;
  flags?: string[];
  summary_score?: number | null;
}

export interface AnalysisDetail extends AnalysisSummary {
  media_url: string | null;
  media_mime_type: string | null;
  metadata_json: Record<string, unknown> | null;
  error_message: string | null;
  explanation_json: AnalysisExplanation | null;
  results: AnalysisResult[];
  evidence_items: ForensicEvidence[];
  video_segments: VideoSegment[];
  has_report: boolean;
}

export interface JobStatus {
  job_id: string;
  analysis_id: string;
  status: string;
  progress: number;
  stage: string | null;
  error_message: string | null;
  analysis: AnalysisDetail | null;
}

export interface LiveModelInfo {
  id: string;
  task: string;
  display_name: string;
  architecture: string;
  version: string;
  license: string;
  input_resolution: string;
  normalization: string;
  output_activation: string;
  explainability: string;
  training_data_summary: string;
  loaded: boolean;
  enabled: boolean;
  device: string;
  threshold: number;
  parameter_count: number | null;
  load_time_s: number | null;
  face_detector?: string;
  error: string | null;
}

export interface EvaluatedModelMetrics {
  model_id: string;
  display_name: string;
  task: string;
  architecture: string;
  parameter_count: number;
  model_size_mb: number | null;
  selected: boolean;
  dataset_name: string;
  sample_count: number;
  class_distribution: Record<string, number>;
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  roc_auc: number | null;
  false_positive_rate: number | null;
  false_negative_rate: number | null;
  confusion_matrix: {
    labels: string[];
    matrix: number[][];
  };
  avg_latency_ms: number;
  median_latency_ms: number;
  device: string;
  threshold: number;
  notes?: string;
}

export interface AudioEvaluatedModel {
  model_id: string;
  architecture: string;
  license: string;
  parameter_count: number;
  model_size_mb: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  roc_auc: number;
  equal_error_rate: number;
  avg_latency_ms: number;
}

export interface ModelPerformancePayload {
  evaluated: boolean;
  generated_at: string | null;
  dataset: {
    name: string;
    source: string;
    license: string;
    split: string;
    total_samples: number;
    class_distribution: Record<string, number>;
    notes?: string;
  } | null;
  models: EvaluatedModelMetrics[];
  live_models: LiveModelInfo[];
  audio_evaluation?: {
    generated_at: string;
    dataset: string;
    models: AudioEvaluatedModel[];
  } | null;
  ram_audit?: {
    backend: string;
    rss_after_ai_load_mb: number;
    peak_process_rss_mb: number;
    fps_comparison?: Record<
      string,
      { frames: number; total_time_s: number; avg_ms_per_frame: number; flagged_duration_s: number; peak_rss_mb: number }
    >;
  } | null;
  notes?: string;
}

export interface HealthPayload {
  status: string;
  service: string;
  version: string;
  environment: string;
  storage_backend?: string;
  engines?: {
    pixel_dna?: string;
    video_dna?: string;
    audio_dna?: string;
    sync_dna?: string;
  };
  capabilities?: {
    analysis_modes?: string[];
    face_detector?: string;
    regional_secondary_verifier?: boolean;
    pixel_forgery_localization?: string;
    lip_sync_detection?: string;
  };
  limits: {
    max_image_size_mb: number;
    max_video_size_mb: number;
    max_video_duration_seconds: number;
    video_sample_fps: number;
    max_concurrent_video_jobs: number;
    audio_enabled?: boolean;
    max_audio_size_mb?: number;
    max_audio_duration_seconds?: number;
  };
}
