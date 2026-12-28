"""Application configuration using Pydantic Settings."""

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR.parent / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "REALVISION"
    app_version: str = "3.1.0"
    decision_engine_version: str = "v3.1-calibrated-fusion"
    preprocessing_version: str = "v3.1-yunet-aspect"
    pixel_dna_version: str = "v3.1-smogy-cfverify"
    video_dna_version: str = "v3.1-adaptive-yunet"
    audio_dna_version: str = "v3.1-xlsr-domain"
    environment: str = "development"

    # Database
    database_url: str = f"sqlite:///{(BASE_DIR / 'data' / 'truepixel.db').as_posix()}"

    # CORS
    frontend_origin: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173"

    # Workspace Isolation
    secret_key: str = "truepixel-dev-secret-change-in-production"
    workspace_cookie_name: str = "truepixel_workspace"
    workspace_cookie_secure: bool = False
    workspace_cookie_samesite: str = "lax"  # set "none" for cross-origin Vercel <-> HF Spaces over HTTPS
    workspace_header_name: str = "X-TruePixel-Workspace"

    # ML Models
    model_weights_path: str = str(BASE_DIR / "data" / "models_cache")
    model_device: str = "cpu"
    enable_ai_gen_model: bool = True
    # Production backend: "smogy" (default, validated best on real-world photos & video)
    # or "vit_ensemble" (rollback to v3.0 Platt-calibrated CF + dima806)
    ai_gen_backend: str = "smogy"
    smogy_model_id: str = "Smogy/SMOGY-Ai-images-detector"
    enable_ensemble_secondary: bool = True
    enable_deepfake_model: bool = True
    enable_regional_analysis: bool = True
    enable_regional_secondary_verifier: bool = True
    regional_min_crop_px: int = 180
    enable_person_locator: bool = True
    ai_gen_model_id: str = "buildborderless/CommunityForensics-DeepfakeDet-ViT"
    ai_gen_secondary_model_id: str = "dima806/ai_vs_real_image_detection"
    deepfake_model_id: str = "Fealtyy/deepfake-detector-efficientnet-b4"
    ai_gen_threshold: float = 0.50
    ai_gen_cf_only_threshold: float = 0.50
    deepfake_threshold: float = 0.50
    inconclusive_margin: float = 0.08
    regional_max_tiles: int = 6
    regional_score_threshold: float = 0.50
    inference_preload_on_startup: bool = False

    # Upload & Video Limits
    max_image_size_mb: int = 10
    max_video_size_mb: int = 25
    max_video_duration_seconds: int = 60
    video_sample_fps: float = 1.0
    video_adaptive_short_fps: float = 2.0
    video_advanced_short_fps: float = 3.0
    video_use_aspect_crops: bool = False
    video_scene_change_threshold: float = 50.0
    video_require_corroborated_face: bool = True
    max_concurrent_video_jobs: int = 1
    # Lightweight per-IP rate limiting (for public Cloudflare Tunnel protection)
    rate_limit_enabled: bool = True
    rate_limit_per_minute: int = 120
    analysis_rate_limit_per_minute: int = 15

    # Audio Deepfake Detection (validated: Gustking XLS-R 53 multilingual, Apache-2.0)
    audio_enabled: bool = True
    audio_model_id: str = "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification"
    audio_model_version: str = "v5.0-xlsr"
    audio_threshold: float = 0.30
    audio_inconclusive_margin: float = 0.08
    audio_segment_seconds: float = 4.0
    max_audio_size_mb: int = 15
    max_audio_duration_seconds: int = 120

    # Storage ("local" or "supabase")
    storage_backend: str = "local"
    storage_local_dir: str = str(BASE_DIR / "data" / "storage")
    tmp_dir: str = str(BASE_DIR / "data" / "tmp")
    supabase_url: str = ""
    supabase_service_role_key: str = ""
    supabase_storage_bucket: str = "realvision-media"

    # Evaluation metrics directory
    eval_metrics_dir: str = str(BASE_DIR.parent / "evaluation" / "metrics")

    @property
    def cors_origins(self) -> List[str]:
        return [o.strip() for o in self.frontend_origin.split(",") if o.strip()]

    @property
    def max_image_bytes(self) -> int:
        return self.max_image_size_mb * 1024 * 1024

    @property
    def max_video_bytes(self) -> int:
        return self.max_video_size_mb * 1024 * 1024

    @property
    def max_audio_bytes(self) -> int:
        return self.max_audio_size_mb * 1024 * 1024


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    Path(settings.storage_local_dir).mkdir(parents=True, exist_ok=True)
    Path(settings.tmp_dir).mkdir(parents=True, exist_ok=True)
    Path(settings.model_weights_path).mkdir(parents=True, exist_ok=True)
    if settings.database_url.startswith("sqlite:///"):
        db_path = Path(settings.database_url.replace("sqlite:///", "", 1))
        db_path.parent.mkdir(parents=True, exist_ok=True)
    return settings
