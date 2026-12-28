"""Thread-safe ML model registry: validated 50/50 ViT ensemble, regional/person analysis & EfficientNet-B4."""

import json
import logging
import math
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from app.core.config import get_settings
from app.ml.face_detector import FaceDetector
from app.ml.gradcam import (
    generate_efficientnet_gradcam,
    generate_swin_attribution,
    generate_vit_patch_gradcam,
)
from app.ml.regional import (
    build_aspect_preserving_crops,
    build_overlapping_tiles,
    person_locator,
    render_regional_score_map,
)

logger = logging.getLogger(__name__)

# Exact CommunityForensics CLIP normalization from preprocessor_config.json
_CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
_CLIP_STD = [0.26862954, 0.26130258, 0.27577711]

# Exact EfficientNet-B4 ImageNet normalization
_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]


def _preprocess_community_forensics(image: Image.Image) -> torch.Tensor:
    """
    Matches buildborderless/CommunityForensics-DeepfakeDet-ViT exact preprocessing:
      1. Convert to RGB
      2. Resize shortest_edge -> 440 (BICUBIC)
      3. Center-crop -> 384x384
      4. Scale to [0, 1] and normalize with CLIP mean/std
    """
    rgb = image.convert("RGB")
    tf = transforms.Compose(
        [
            transforms.Resize(440, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(384),
            transforms.ToTensor(),
            transforms.Normalize(mean=_CLIP_MEAN, std=_CLIP_STD),
        ]
    )
    return tf(rgb).unsqueeze(0)


def _preprocess_efficientnet_face(face_image: Image.Image) -> torch.Tensor:
    rgb = face_image.convert("RGB")
    tf = transforms.Compose(
        [
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        ]
    )
    return tf(rgb).unsqueeze(0)


def _count_parameters(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def _sigmoid(x: float) -> float:
    x_clamped = max(-30.0, min(30.0, x))
    return 1.0 / (1.0 + math.exp(-x_clamped))


def _load_calibration() -> Optional[Dict[str, Any]]:
    cal_path = Path(__file__).resolve().parent / "calibration.json"
    if not cal_path.exists():
        return None
    try:
        return json.loads(cal_path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Failed to load calibration.json: %s", exc)
        return None


class ModelRegistry:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.settings = get_settings()
        self.device = torch.device(self.settings.model_device)
        self.cache_dir = Path(self.settings.model_weights_path)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._calibration = _load_calibration()

        # Active SMOGY Swin-Base detector (default v4.0 backend — validated best on real-world videos & photos)
        self._sm_model = None
        self._sm_processor = None
        self._sm_fake_idx = 0
        self._sm_meta: Dict[str, Any] = {
            "id": self.settings.smogy_model_id,
            "task": "ai_generated",
            "display_name": "SMOGY AI Images Detector (Swin-Base)",
            "architecture": "SwinForImageClassification (swin-base-224)",
            "version": "v4.0-smogy",
            "license": "CC-BY-NC-4.0 (non-commercial / research)",
            "input_resolution": "224x224 full-frame (BICUBIC)",
            "normalization": "ImageNet mean/std",
            "output_activation": "softmax ([0: artificial, 1: human])",
            "explainability": "Swin gradient-weighted spatial token attribution",
            "training_data_summary": "50k+ real/AI paired images (fine-tuned from Organika/sdxl-detector)",
            "loaded": False,
            "parameter_count": None,
            "load_time_s": None,
            "error": None,
        }

        # Rollback primary AI-generated detector: CommunityForensics ViT-Small
        self._ai_model = None
        self._ai_meta: Dict[str, Any] = {
            "id": self.settings.ai_gen_model_id,
            "task": "ai_generated",
            "display_name": "CommunityForensics ViT-Small",
            "architecture": "ViTForImageClassification (vit_small_patch16_384)",
            "version": "v1.0-fixed-2026",
            "license": "MIT",
            "input_resolution": "384x384 (shortest_edge=440 center crop)",
            "normalization": "CLIP mean/std",
            "output_activation": "sigmoid (single logit: synthetic detector score)",
            "explainability": "ViT gradient-weighted patch token attribution",
            "training_data_summary": "2.7M samples across 4,803 generators (CVPR 2025 CommunityForensics)",
            "loaded": False,
            "parameter_count": None,
            "load_time_s": None,
            "error": None,
        }

        # Secondary complementary AI-generated detector for validated 50/50 ensemble
        self._ai2_model = None
        self._ai2_processor = None
        self._ai2_fake_idx = 1
        self._ai2_meta: Dict[str, Any] = {
            "id": self.settings.ai_gen_secondary_model_id,
            "task": "ai_generated_ensemble_partner",
            "display_name": "ViT-Base AI-vs-Real (dima806)",
            "architecture": "ViTForImageClassification (vit-base-patch16-224)",
            "version": "v1.0",
            "license": "Apache-2.0",
            "input_resolution": "224x224 (AutoImageProcessor)",
            "normalization": "ViT image processor mean/std",
            "output_activation": "softmax ([REAL, FAKE])",
            "explainability": "Paired with CF ViT-Small in validated 50/50 ensemble",
            "training_data_summary": "CIFAKE / AI-vs-Real image corpus",
            "loaded": False,
            "parameter_count": None,
            "load_time_s": None,
            "error": None,
        }

        # Facial deepfake detector: EfficientNet-B4 (conv_head Grad-CAM)
        self._df_model = None
        self._df_meta: Dict[str, Any] = {
            "id": self.settings.deepfake_model_id,
            "task": "facial_deepfake",
            "display_name": "EfficientNet-B4 Deepfake Detector",
            "architecture": "EfficientNet-B4 (timm, 2-class head)",
            "version": "v4",
            "license": "MIT",
            "input_resolution": "224x224 face crop",
            "normalization": "ImageNet mean/std",
            "output_activation": "softmax ([real, fake])",
            "explainability": "Convolutional Grad-CAM (conv_head)",
            "training_data_summary": "FaceForensics++ + StyleGAN2 + 140k Real & Fake Faces",
            "loaded": False,
            "parameter_count": None,
            "load_time_s": None,
            "error": None,
        }

        self._face_detector = FaceDetector(weights_dir=self.cache_dir / "face_detector")

    def load_smogy_model(self) -> bool:
        if not self.settings.enable_ai_gen_model:
            self._sm_meta["error"] = "Disabled via ENABLE_AI_GEN_MODEL=false"
            return False
        with self._lock:
            if self._sm_model is not None and self._sm_processor is not None:
                return True
            t0 = time.perf_counter()
            try:
                from transformers import AutoImageProcessor, AutoModelForImageClassification

                logger.info("Loading SMOGY Swin-Base detector: %s", self.settings.smogy_model_id)
                proc = AutoImageProcessor.from_pretrained(
                    self.settings.smogy_model_id,
                    cache_dir=str(self.cache_dir),
                )
                model = AutoModelForImageClassification.from_pretrained(
                    self.settings.smogy_model_id,
                    cache_dir=str(self.cache_dir),
                )
                model.to(self.device)
                model.eval()
                id2l = model.config.id2label or {}
                for k, v in id2l.items():
                    if any(tok in str(v).lower() for tok in ("artificial", "fake", "ai", "synth")):
                        self._sm_fake_idx = int(k)
                        break
                self._sm_model = model
                self._sm_processor = proc
                self._sm_meta["loaded"] = True
                self._sm_meta["parameter_count"] = _count_parameters(model)
                self._sm_meta["load_time_s"] = round(time.perf_counter() - t0, 3)
                self._sm_meta["error"] = None
                logger.info(
                    "Loaded %s (%d params, fake_idx=%d) in %.2fs",
                    self._sm_meta["display_name"],
                    self._sm_meta["parameter_count"],
                    self._sm_fake_idx,
                    self._sm_meta["load_time_s"],
                )
                return True
            except Exception as exc:
                self._sm_meta["loaded"] = False
                self._sm_meta["error"] = str(exc)
                logger.exception("Failed to load SMOGY model: %s", exc)
                return False

    def _score_smogy_single(self, image: Image.Image) -> Tuple[float, float, torch.Tensor]:
        rgb = image.convert("RGB")
        inp = self._sm_processor(images=rgb, return_tensors="pt")
        pv = inp["pixel_values"].to(self.device)
        with torch.no_grad():
            logits = self._sm_model(pixel_values=pv).logits[0]
            probs = torch.softmax(logits, dim=0)
            logit_diff = float((logits[self._sm_fake_idx] - logits[1 - self._sm_fake_idx]).item())
            fake_prob = float(probs[self._sm_fake_idx].item())
        return logit_diff, fake_prob, pv

    def load_ai_gen_model(self) -> bool:
        if not self.settings.enable_ai_gen_model:
            self._ai_meta["error"] = "Disabled via ENABLE_AI_GEN_MODEL=false"
            return False
        with self._lock:
            if self._ai_model is not None:
                return True
            t0 = time.perf_counter()
            try:
                from transformers import ViTForImageClassification

                logger.info("Loading AI-generated detector: %s", self.settings.ai_gen_model_id)
                model = ViTForImageClassification.from_pretrained(
                    self.settings.ai_gen_model_id,
                    cache_dir=str(self.cache_dir),
                )
                model.to(self.device)
                model.eval()
                self._ai_model = model
                self._ai_meta["loaded"] = True
                self._ai_meta["parameter_count"] = _count_parameters(model)
                self._ai_meta["load_time_s"] = round(time.perf_counter() - t0, 3)
                self._ai_meta["error"] = None
                logger.info("Loaded %s (%d params) in %.2fs", self._ai_meta["display_name"], self._ai_meta["parameter_count"], self._ai_meta["load_time_s"])
                return True
            except Exception as exc:
                self._ai_meta["loaded"] = False
                self._ai_meta["error"] = str(exc)
                logger.exception("Failed to load AI-generated detector: %s", exc)
                return False

    def load_secondary_ai_model(self) -> bool:
        if not self.settings.enable_ensemble_secondary:
            return False
        with self._lock:
            if self._ai2_model is not None and self._ai2_processor is not None:
                return True
            t0 = time.perf_counter()
            try:
                from transformers import AutoImageProcessor, ViTForImageClassification

                logger.info("Loading secondary ensemble model: %s", self.settings.ai_gen_secondary_model_id)
                proc = AutoImageProcessor.from_pretrained(
                    self.settings.ai_gen_secondary_model_id,
                    cache_dir=str(self.cache_dir),
                )
                model = ViTForImageClassification.from_pretrained(
                    self.settings.ai_gen_secondary_model_id,
                    cache_dir=str(self.cache_dir),
                )
                model.to(self.device)
                model.eval()
                id2l = model.config.id2label or {}
                for k, v in id2l.items():
                    if any(tok in str(v).lower() for tok in ("fake", "ai", "artificial", "synth")):
                        self._ai2_fake_idx = int(k)
                        break
                self._ai2_model = model
                self._ai2_processor = proc
                self._ai2_meta["loaded"] = True
                self._ai2_meta["parameter_count"] = _count_parameters(model)
                self._ai2_meta["load_time_s"] = round(time.perf_counter() - t0, 3)
                self._ai2_meta["error"] = None
                logger.info("Loaded %s (%d params, fake_idx=%d) in %.2fs", self._ai2_meta["display_name"], self._ai2_meta["parameter_count"], self._ai2_fake_idx, self._ai2_meta["load_time_s"])
                return True
            except Exception as exc:
                self._ai2_meta["loaded"] = False
                self._ai2_meta["error"] = str(exc)
                logger.warning("Secondary ensemble model unavailable (falling back to CF ViT-Small only): %s", exc)
                return False

    def load_deepfake_model(self) -> bool:
        if not self.settings.enable_deepfake_model:
            self._df_meta["error"] = "Disabled via ENABLE_DEEPFAKE_MODEL=false"
            return False
        with self._lock:
            if self._df_model is not None:
                return True
            t0 = time.perf_counter()
            try:
                import timm
                from huggingface_hub import hf_hub_download
                from safetensors.torch import load_file

                logger.info("Loading facial deepfake detector: %s", self.settings.deepfake_model_id)
                weights_path = hf_hub_download(
                    repo_id=self.settings.deepfake_model_id,
                    filename="model.safetensors",
                    cache_dir=str(self.cache_dir),
                )
                model = timm.create_model("efficientnet_b4", pretrained=False, num_classes=2)
                model.load_state_dict(load_file(weights_path))
                model.to(self.device)
                model.eval()
                self._df_model = model
                self._df_meta["loaded"] = True
                self._df_meta["parameter_count"] = _count_parameters(model)
                self._df_meta["load_time_s"] = round(time.perf_counter() - t0, 3)
                self._df_meta["error"] = None
                logger.info("Loaded %s (%d params) in %.2fs", self._df_meta["display_name"], self._df_meta["parameter_count"], self._df_meta["load_time_s"])
                return True
            except Exception as exc:
                self._df_meta["loaded"] = False
                self._df_meta["error"] = str(exc)
                logger.exception("Failed to load facial deepfake detector: %s", exc)
                return False

    def _score_cf_single(self, image: Image.Image) -> Tuple[float, float, torch.Tensor]:
        tensor = _preprocess_community_forensics(image).to(self.device)
        with torch.no_grad():
            logit_t = self._ai_model(pixel_values=tensor).logits[0, 0]
            logit = float(logit_t.item())
            prob = float(torch.sigmoid(logit_t).item())
        return logit, prob, tensor

    def _score_dima_single(self, image: Image.Image) -> Tuple[float, float]:
        """Returns (logit_diff = fake - real, raw_fake_probability)."""
        rgb = image.convert("RGB")
        inp = self._ai2_processor(images=rgb, return_tensors="pt")
        inp = {k: v.to(self.device) for k, v in inp.items()}
        with torch.no_grad():
            logits = self._ai2_model(**inp).logits[0]
            probs = torch.softmax(logits, dim=0)
            logit_diff = float((logits[self._ai2_fake_idx] - logits[1 - self._ai2_fake_idx]).item())
            return logit_diff, float(probs[self._ai2_fake_idx].item())

    def _platt_prob(self, key: str, logit_val: float, fallback_raw: float) -> float:
        cal = self._calibration
        if not cal or key not in cal:
            return fallback_raw
        params = cal[key]
        return _sigmoid(float(params["coef"]) * logit_val + float(params["intercept"]))

    def get_models_info(self) -> List[Dict[str, Any]]:
        if self.settings.ai_gen_backend.lower() == "smogy":
            return [
                {
                    **self._sm_meta,
                    "device": str(self.device),
                    "threshold": self.settings.ai_gen_threshold,
                    "enabled": self.settings.enable_ai_gen_model,
                    "active_backend": "smogy",
                },
                {
                    **self._df_meta,
                    "device": str(self.device),
                    "threshold": self.settings.deepfake_threshold,
                    "enabled": self.settings.enable_deepfake_model,
                    "face_detector": self._face_detector.backend,
                },
            ]
        items = [
            {
                **self._ai_meta,
                "device": str(self.device),
                "threshold": self.settings.ai_gen_threshold,
                "enabled": self.settings.enable_ai_gen_model,
            },
            {
                **self._df_meta,
                "device": str(self.device),
                "threshold": self.settings.deepfake_threshold,
                "enabled": self.settings.enable_deepfake_model,
                "face_detector": self._face_detector.backend,
            },
        ]
        if self.settings.enable_ensemble_secondary:
            items.append(
                {
                    **self._ai2_meta,
                    "device": str(self.device),
                    "threshold": self.settings.ai_gen_threshold,
                    "enabled": True,
                }
            )
        return items

    def get_health_status(self) -> Dict[str, Any]:
        is_smogy = self.settings.ai_gen_backend.lower() == "smogy"
        return {
            "device": str(self.device),
            "active_ai_backend": self.settings.ai_gen_backend,
            "ai_generated_detector": {
                "id": self._sm_meta["id"] if is_smogy else self._ai_meta["id"],
                "display_name": self._sm_meta["display_name"] if is_smogy else self._ai_meta["display_name"],
                "enabled": self.settings.enable_ai_gen_model,
                "loaded": self._sm_meta["loaded"] if is_smogy else self._ai_meta["loaded"],
                "parameter_count": self._sm_meta["parameter_count"] if is_smogy else self._ai_meta["parameter_count"],
                "error": self._sm_meta["error"] if is_smogy else self._ai_meta["error"],
            },
            "ai_ensemble_secondary": {
                "id": self._ai2_meta["id"],
                "enabled": (not is_smogy) and self.settings.enable_ensemble_secondary,
                "loaded": self._ai2_meta["loaded"],
                "parameter_count": self._ai2_meta["parameter_count"],
                "error": self._ai2_meta["error"],
            },
            "facial_deepfake_detector": {
                "id": self._df_meta["id"],
                "enabled": self.settings.enable_deepfake_model,
                "loaded": self._df_meta["loaded"],
                "parameter_count": self._df_meta["parameter_count"],
                "face_detector": self._face_detector.backend,
                "error": self._df_meta["error"],
            },
            "person_locator": {
                "id": "torchvision/ssdlite320_mobilenet_v3_large",
                "enabled": self.settings.enable_person_locator,
                "loaded": person_locator.loaded,
            },
        }

    def predict_ai_generated(
        self,
        image: Image.Image,
        with_heatmap: bool = True,
        use_aspect_crops: bool = False,
    ) -> Tuple[Dict[str, Any], Optional[bytes], Optional[bytes]]:
        # Primary v4.0 SMOGY Swin-Base path (full-frame verified superior on real-world photos & video)
        if self.settings.ai_gen_backend.lower() == "smogy":
            if not self.load_smogy_model():
                return (
                    {
                        "task": "ai_generated",
                        "model_name": self._sm_meta["display_name"],
                        "model_version": self._sm_meta["version"],
                        "status": "unavailable",
                        "prediction": None,
                        "confidence": None,
                        "threshold": self.settings.ai_gen_threshold,
                        "inference_duration_ms": None,
                        "result_data": {"error": self._sm_meta["error"], "model_id": self._sm_meta["id"]},
                    },
                    None,
                    None,
                )
            t0 = time.perf_counter()
            with self._lock:
                logit_diff, fake_prob, pv = self._score_smogy_single(image)
                real_prob = 1.0 - fake_prob
                duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                thr = self.settings.ai_gen_threshold
                margin = self.settings.inconclusive_margin

                if abs(fake_prob - thr) <= margin:
                    prediction = "inconclusive"
                elif fake_prob > thr:
                    prediction = "potential_ai_generated"
                else:
                    prediction = "no_anomaly_detected"

                hm_bytes: Optional[bytes] = None
                ov_bytes: Optional[bytes] = None
                heatmap_method = None
                if with_heatmap:
                    try:
                        target_cls = self._sm_fake_idx if fake_prob >= thr else (1 - self._sm_fake_idx)
                        hm_bytes, ov_bytes, _ = generate_swin_attribution(
                            self._sm_model, pv, target_class=target_cls, original_image=image
                        )
                        heatmap_method = "swin_gradient_weighted_spatial_attribution"
                    except Exception as exc:
                        logger.warning("Swin attribution failed: %s", exc)

            result = {
                "task": "ai_generated",
                "model_name": self._sm_meta["display_name"],
                "model_version": self._sm_meta["version"],
                "status": "completed",
                "prediction": prediction,
                "confidence": round(max(fake_prob, real_prob), 4),
                "threshold": thr,
                "inference_duration_ms": duration_ms,
                "result_data": {
                    "model_id": self._sm_meta["id"],
                    "license": self._sm_meta["license"],
                    "ensemble_used": False,
                    "calibrated": False,
                    "architecture": self._sm_meta["architecture"],
                    "parameter_count": self._sm_meta["parameter_count"],
                    "fake_class_index": self._sm_fake_idx,
                    "raw_logit": round(logit_diff, 5),
                    "fake_probability": round(fake_prob, 5),
                    "real_probability": round(real_prob, 5),
                    "heatmap_method": heatmap_method,
                },
            }
            return result, hm_bytes, ov_bytes

        # Rollback path: v3.0 Platt-calibrated CF + dima806 ViT ensemble
        if not self.load_ai_gen_model():
            return (
                {
                    "task": "ai_generated",
                    "model_name": self._ai_meta["display_name"],
                    "model_version": self._ai_meta["version"],
                    "status": "unavailable",
                    "prediction": None,
                    "confidence": None,
                    "threshold": self.settings.ai_gen_threshold,
                    "inference_duration_ms": None,
                    "result_data": {"error": self._ai_meta["error"], "model_id": self._ai_meta["id"]},
                },
                None,
                None,
            )

        t0 = time.perf_counter()
        use_secondary = self.load_secondary_ai_model()
        with self._lock:
            cf_logit, cf_prob_center, tensor = self._score_cf_single(image)
            cf_logit_eff = cf_logit
            cf_prob = cf_prob_center
            crop_scores: Optional[Dict[str, float]] = None

            if use_aspect_crops:
                crops = build_aspect_preserving_crops(image)
                if len(crops) > 1:
                    crop_scores = {}
                    crop_logits: Dict[str, float] = {}
                    for lbl, _box, cimg in crops:
                        if lbl in ("center", "middle"):
                            crop_scores[lbl] = round(cf_prob_center, 4)
                            crop_logits[lbl] = cf_logit
                        else:
                            cl, cp, _ = self._score_cf_single(cimg)
                            crop_scores[lbl] = round(cp, 4)
                            crop_logits[lbl] = cl
                    # Mean of top-2 overlapping crops reduces center-crop blindness and single-crop noise
                    top2_items = sorted(crop_logits.items(), key=lambda kv: kv[1], reverse=True)[:2]
                    cf_logit_eff = float(sum(v for _, v in top2_items) / len(top2_items))
                    cf_prob = _sigmoid(cf_logit_eff)

            cf_cal_prob = self._platt_prob("cf", cf_logit_eff, cf_prob)

            dima_logit: Optional[float] = None
            dima_prob: Optional[float] = None
            dima_cal_prob: Optional[float] = None
            if use_secondary:
                try:
                    dima_logit, dima_prob = self._score_dima_single(image)
                    dima_cal_prob = self._platt_prob("dima806", dima_logit, dima_prob)
                except Exception as exc:
                    logger.warning("Secondary AI model inference error: %s", exc)
                    dima_prob = None

            disagreement_gap: Optional[float] = None
            high_disagreement = False
            if dima_prob is not None and dima_cal_prob is not None:
                use_cal = self._calibration is not None
                fake_prob = (0.5 * cf_cal_prob + 0.5 * dima_cal_prob) if use_cal else (0.5 * cf_prob + 0.5 * dima_prob)
                disagreement_gap = round(abs(cf_prob - dima_prob), 4)
                dis_thr = float((self._calibration or {}).get("disagreement_threshold", 0.50))
                high_disagreement = disagreement_gap >= dis_thr
                thr = float((self._calibration or {}).get("threshold", 0.50)) if use_cal else self.settings.ai_gen_threshold
                margin = float((self._calibration or {}).get("inconclusive_margin", 0.08)) if use_cal else self.settings.inconclusive_margin
                model_display = "Calibrated ViT Ensemble (CF + dima806)" if use_cal else "ViT 50/50 Ensemble (CF + dima806)"
                model_ver = "v3.0-platt-cal" if use_cal else "v2.0-ensemble"
                total_params = (self._ai_meta["parameter_count"] or 0) + (self._ai2_meta["parameter_count"] or 0)
            else:
                fake_prob = cf_cal_prob if self._calibration else cf_prob
                thr = 0.50 if self._calibration else self.settings.ai_gen_cf_only_threshold
                margin = self.settings.inconclusive_margin
                model_display = self._ai_meta["display_name"]
                model_ver = self._ai_meta["version"]
                total_params = self._ai_meta["parameter_count"]

            real_prob = 1.0 - fake_prob
            duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            if abs(fake_prob - thr) <= margin:
                prediction = "inconclusive"
            elif fake_prob > thr:
                prediction = "potential_ai_generated"
            else:
                prediction = "no_anomaly_detected"

            hm_bytes: Optional[bytes] = None
            ov_bytes: Optional[bytes] = None
            heatmap_method = None
            if with_heatmap:
                try:
                    hm_bytes, ov_bytes, _ = generate_vit_patch_gradcam(
                        self._ai_model,
                        tensor,
                        image,
                        target_is_fake=(cf_prob_center >= 0.35),
                    )
                    heatmap_method = "vit_gradient_weighted_patch_attribution"
                except Exception as exc:
                    logger.warning("ViT attribution failed: %s", exc)

        result = {
            "task": "ai_generated",
            "model_name": model_display,
            "model_version": model_ver,
            "status": "completed",
            "prediction": prediction,
            "confidence": round(max(fake_prob, real_prob), 4),
            "threshold": thr,
            "inference_duration_ms": duration_ms,
            "result_data": {
                "model_id": self._ai_meta["id"],
                "secondary_model_id": self._ai2_meta["id"] if dima_prob is not None else None,
                "ensemble_used": dima_prob is not None,
                "calibrated": self._calibration is not None,
                "calibration_method": "platt_logistic_scaling" if self._calibration else None,
                "ensemble_weights": {"community_forensics": 0.5, "dima806": 0.5} if dima_prob is not None else {"community_forensics": 1.0},
                "architecture": "ViT-Small (384px) + ViT-Base (224px)" if dima_prob is not None else self._ai_meta["architecture"],
                "parameter_count": total_params,
                "raw_logit": round(cf_logit, 5),
                "fake_probability": round(fake_prob, 5),
                "real_probability": round(real_prob, 5),
                "cf_fake_probability": round(cf_prob_center, 5),
                "cf_effective_probability": round(cf_prob, 5),
                "cf_calibrated_probability": round(cf_cal_prob, 5),
                "dima806_fake_probability": round(dima_prob, 5) if dima_prob is not None else None,
                "dima806_calibrated_probability": round(dima_cal_prob, 5) if dima_cal_prob is not None else None,
                "disagreement_gap": disagreement_gap,
                "high_disagreement": high_disagreement,
                "aspect_crop_scores": crop_scores,
                "heatmap_method": heatmap_method,
            },
        }
        return result, hm_bytes, ov_bytes

    def run_regional_and_person_analysis(
        self,
        image: Image.Image,
        analysis_mode: str = "standard",
    ) -> Tuple[Optional[bytes], Dict[str, Any]]:
        """
        Runs multi-scale overlapping tile scoring + optional SSDLite person/upper-body
        crop scoring using the active AI-generated detector (SMOGY or rollback ensemble),
        PLUS secondary cross-model verification with CommunityForensics ViT-Small
        (high precision / 0.0% FPR in independent benchmark) to suppress uncalibrated
        SMOGY crop false positives on night/low-light/group photos.

        Clearly separates regional detector scores from Grad-CAM attribution and
        pixel-level splicing masks.
        """
        is_smogy = self.settings.ai_gen_backend.lower() == "smogy"
        if not self.settings.enable_regional_analysis:
            return None, {"enabled": False, "regions": [], "persons": []}
        if is_smogy and not self.load_smogy_model():
            return None, {"enabled": False, "regions": [], "persons": []}
        if (not is_smogy) and not self.load_ai_gen_model():
            return None, {"enabled": False, "regions": [], "persons": []}

        t0 = time.perf_counter()
        use_secondary_dima = (not is_smogy) and self.load_secondary_ai_model()
        use_cal = (not is_smogy) and (self._calibration is not None)
        verify_with_cf = is_smogy and self.settings.enable_regional_secondary_verifier
        verify_all_crops = (analysis_mode == "advanced")
        min_crop_px = max(64, int(self.settings.regional_min_crop_px))
        thr = self.settings.regional_score_threshold
        cf_loaded_ok = False

        regions: List[Dict[str, Any]] = []
        persons_report: List[Dict[str, Any]] = []
        skipped_low_quality = 0

        def _crop_quality(crop_img: Image.Image) -> str:
            cw, ch = crop_img.size
            if min(cw, ch) < min_crop_px:
                return "too_small"
            gray = np.asarray(crop_img.convert("L"), dtype=np.float32)
            lum = float(gray.mean())
            std = float(gray.std())
            if lum < 16.0 or std < 10.0:
                return "low_contrast_or_dark"
            return "valid"

        def _ensure_cf_loaded() -> bool:
            nonlocal cf_loaded_ok
            if cf_loaded_ok:
                return True
            if self._ai_model is not None:
                cf_loaded_ok = True
                return True
            cf_loaded_ok = self.load_ai_gen_model()
            return cf_loaded_ok

        def _score_crop(crop_img: Image.Image, run_cf_verify: bool = False) -> Tuple[float, float, Optional[float], Optional[float]]:
            if is_smogy:
                _, p_sm, _ = self._score_smogy_single(crop_img)
                p_cf_v: Optional[float] = None
                if verify_with_cf and (run_cf_verify or verify_all_crops or p_sm >= 0.45):
                    if _ensure_cf_loaded():
                        try:
                            _, p_cf_v, _ = self._score_cf_single(crop_img)
                        except Exception as exc:
                            logger.warning("Secondary CF regional verifier failed: %s", exc)
                return p_sm, p_sm, None, p_cf_v
            l_cf, p_cf, _ = self._score_cf_single(crop_img)
            c_cf = self._platt_prob("cf", l_cf, p_cf)
            p_dm = None
            c_dm = None
            if use_secondary_dima:
                try:
                    l_dm, p_dm = self._score_dima_single(crop_img)
                    c_dm = self._platt_prob("dima806", l_dm, p_dm)
                except Exception:
                    p_dm = None
            if c_dm is not None:
                ens = (0.5 * c_cf + 0.5 * c_dm) if use_cal else (0.5 * p_cf + 0.5 * p_dm)
            else:
                ens = c_cf if use_cal else p_cf
            return ens, p_cf, p_dm, p_cf

        def _build_region_entry(label: str, kind: str, box: List[int], crop_img: Image.Image) -> Dict[str, Any]:
            nonlocal skipped_low_quality
            qual = _crop_quality(crop_img)
            ens, p_cf_out, p_dm_out, p_cf_ver = _score_crop(crop_img)
            if qual != "valid":
                skipped_low_quality += 1
            verdict_corroborated = False
            disagreement_gap: Optional[float] = None
            if p_cf_ver is not None:
                disagreement_gap = round(abs(ens - p_cf_ver), 4)
                verdict_corroborated = (ens >= thr and p_cf_ver >= 0.35) or (p_cf_ver >= 0.65)
            return {
                "label": label,
                "kind": kind,
                "bbox": list(box),
                "crop_size": list(crop_img.size),
                "quality_status": qual,
                "score": round(ens, 4),
                "cf_score": round(p_cf_out, 4),
                "secondary_cf_score": round(p_cf_ver, 4) if p_cf_ver is not None else None,
                "dima806_score": round(p_dm_out, 4) if p_dm_out is not None else None,
                "corroborated": verdict_corroborated,
                "disagreement_gap": disagreement_gap,
            }

        with self._lock:
            # 1. Overlapping tile grid covering the full image
            max_t = max(self.settings.regional_max_tiles, 9) if analysis_mode == "advanced" else self.settings.regional_max_tiles
            tiles = build_overlapping_tiles(image, max_tiles=max_t)
            for label, box, crop in tiles:
                regions.append(_build_region_entry(label, "tile", list(box), crop))

            # 2. Person-region locator (SSDLite MobileNetV3 — locates only, does NOT detect AI)
            if self.settings.enable_person_locator:
                persons = person_locator.detect_persons(image, score_threshold=0.50, max_persons=3)
                for idx, p in enumerate(persons):
                    fx1, fy1, fx2, fy2 = p["person_bbox"]
                    ux1, uy1, ux2, uy2 = p["upper_body_bbox"]
                    full_crop = image.crop((fx1, fy1, fx2, fy2))
                    ub_crop = image.crop((ux1, uy1, ux2, uy2))
                    ens_full, cf_full, dm_full, cf_ver_full = _score_crop(full_crop)
                    ub_entry = _build_region_entry(f"person{idx + 1}_upper", "person_upper", list(p["upper_body_bbox"]), ub_crop)
                    p_entry = {
                        "person_index": idx + 1,
                        "locator_confidence": p["confidence"],
                        "person_bbox": p["person_bbox"],
                        "upper_body_bbox": p["upper_body_bbox"],
                        "person_score": round(ens_full, 4),
                        "person_cf_score": round(cf_full, 4),
                        "person_secondary_cf_score": round(cf_ver_full, 4) if cf_ver_full is not None else None,
                        "person_dima806_score": round(dm_full, 4) if dm_full is not None else None,
                        "upper_body_score": ub_entry["score"],
                        "upper_body_cf_score": ub_entry["cf_score"],
                        "upper_body_secondary_cf_score": ub_entry["secondary_cf_score"],
                        "upper_body_dima806_score": ub_entry["dima806_score"],
                        "corroborated": ub_entry["corroborated"],
                        "quality_status": ub_entry["quality_status"],
                    }
                    persons_report.append(p_entry)
                    regions.append(ub_entry)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        flagged_regions = [r for r in regions if r["score"] >= thr]
        corroborated_regions = [r for r in regions if r.get("corroborated")]
        uncorroborated_regions = [r for r in flagged_regions if not r.get("corroborated")]
        peak_region = max(regions, key=lambda r: r["score"]) if regions else None
        max_cf_score = max(
            (r["secondary_cf_score"] for r in regions if r.get("secondary_cf_score") is not None),
            default=None,
        )

        tile_scores = [r["score"] for r in regions if r["kind"] == "tile"]
        mean_tile = float(np.mean(tile_scores)) if tile_scores else 0.0
        std_tile = float(np.std(tile_scores)) if tile_scores else 0.0

        # Render genuine regional synthetic score map overlay
        map_bytes = render_regional_score_map(image, regions, threshold=thr) if regions else None

        score_spread = (peak_region["score"] - float(np.min(tile_scores))) if (peak_region and tile_scores) else 0.0
        measurements = {
            "enabled": True,
            "analysis_mode": analysis_mode,
            "method": "overlapping_tiles_ssdlite_plus_cf_secondary_verification",
            "secondary_verifier_used": cf_loaded_ok,
            "secondary_verifier_model": self.settings.ai_gen_model_id if cf_loaded_ok else None,
            "tiles_analyzed": len(tile_scores),
            "persons_located": len(persons_report),
            "skipped_low_quality_crops": skipped_low_quality,
            "flagged_region_count": len(flagged_regions),
            "corroborated_region_count": len(corroborated_regions),
            "uncorroborated_region_count": len(uncorroborated_regions),
            "threshold": thr,
            "mean_tile_score": round(mean_tile, 4),
            "std_tile_score": round(std_tile, 4),
            "max_region_score": round(peak_region["score"], 4) if peak_region else None,
            "max_region_label": peak_region["label"] if peak_region else None,
            "max_region_bbox": peak_region["bbox"] if peak_region else None,
            "max_secondary_cf_score": round(max_cf_score, 4) if max_cf_score is not None else None,
            "score_spread": round(score_spread, 4),
            "duration_ms": elapsed_ms,
            "regions": regions,
            "persons": persons_report,
        }
        return map_bytes, measurements

    def predict_facial_deepfake(
        self,
        image: Image.Image,
        with_heatmap: bool = True,
    ) -> Tuple[Dict[str, Any], Optional[bytes], Optional[bytes]]:
        usable_faces, rejected_faces = self._face_detector.detect_faces_with_quality(image)
        rejected_summary = [
            {
                "bbox": list(rf["raw_bbox"]),
                "det_confidence": rf["det_confidence"],
                "quality_status": rf["quality"]["quality_status"],
                "reasons": rf["quality"]["reasons"],
            }
            for rf in rejected_faces[:5]
        ]

        if not usable_faces:
            if rejected_faces:
                return (
                    {
                        "task": "facial_deepfake",
                        "model_name": self._df_meta["display_name"],
                        "model_version": self._df_meta["version"],
                        "status": "not_applicable",
                        "prediction": "insufficient_quality",
                        "confidence": None,
                        "threshold": self.settings.deepfake_threshold,
                        "inference_duration_ms": 0.0,
                        "result_data": {
                            "model_id": self._df_meta["id"],
                            "faces_detected": 0,
                            "faces_detected_total": len(rejected_faces),
                            "usable_faces": 0,
                            "rejected_faces": len(rejected_faces),
                            "rejected_face_details": rejected_summary,
                            "face_detector": self._face_detector.backend,
                            "reason": (
                                f"Detected {len(rejected_faces)} candidate face(s), but all failed quality checks "
                                "(too small, motion-blurred, or extreme side-profile) — skipped to prevent false positives."
                            ),
                        },
                    },
                    None,
                    None,
                )
            return (
                {
                    "task": "facial_deepfake",
                    "model_name": self._df_meta["display_name"],
                    "model_version": self._df_meta["version"],
                    "status": "not_applicable",
                    "prediction": "not_applicable",
                    "confidence": None,
                    "threshold": self.settings.deepfake_threshold,
                    "inference_duration_ms": 0.0,
                    "result_data": {
                        "model_id": self._df_meta["id"],
                        "faces_detected": 0,
                        "faces_detected_total": 0,
                        "usable_faces": 0,
                        "rejected_faces": 0,
                        "face_detector": self._face_detector.backend,
                        "reason": "No usable human face detected by YuNet neural detector; face-specific deepfake detector skipped.",
                    },
                },
                None,
                None,
            )

        if not self.load_deepfake_model():
            return (
                {
                    "task": "facial_deepfake",
                    "model_name": self._df_meta["display_name"],
                    "model_version": self._df_meta["version"],
                    "status": "unavailable",
                    "prediction": None,
                    "confidence": None,
                    "threshold": self.settings.deepfake_threshold,
                    "inference_duration_ms": None,
                    "result_data": {
                        "error": self._df_meta["error"],
                        "faces_detected": len(usable_faces),
                        "usable_faces": len(usable_faces),
                        "rejected_faces": len(rejected_faces),
                        "model_id": self._df_meta["id"],
                    },
                },
                None,
                None,
            )

        primary = usable_faces[0]
        primary_bbox = primary["bbox"]
        primary_crop = primary["crop"]
        det_score = primary["det_confidence"]
        primary_quality = primary["quality"]
        thr = self.settings.deepfake_threshold
        margin = self.settings.inconclusive_margin
        t0 = time.perf_counter()

        # REALVISION 3.1: Evaluate up to 4 quality-verified usable faces (not just the single largest!)
        all_face_evals: List[Dict[str, Any]] = []
        primary_probs = None
        primary_tensor = None
        with self._lock:
            for fi, fobj in enumerate(usable_faces[:4]):
                ft = _preprocess_efficientnet_face(fobj["crop"]).to(self.device)
                with torch.no_grad():
                    logits = self._df_model(ft)
                    probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
                f_real = float(probs[0])
                f_fake = float(probs[1])
                f_q = fobj["quality"]
                if abs(f_fake - thr) <= margin:
                    f_pred = "inconclusive"
                elif f_fake > thr:
                    f_pred = "potential_facial_manipulation"
                else:
                    f_pred = "no_anomaly_detected"
                all_face_evals.append({
                    "face_index": fi + 1,
                    "bbox": list(fobj["bbox"]),
                    "det_confidence": fobj["det_confidence"],
                    "quality_status": f_q["quality_status"],
                    "face_size_px": [f_q["face_width_px"], f_q["face_height_px"]],
                    "fake_probability": round(f_fake, 5),
                    "prediction": f_pred,
                })
                if fi == 0:
                    primary_probs = (f_real, f_fake)
                    primary_tensor = ft

            # Prefer the highest-scoring *valid* (non-low-quality) face if one exists;
            # otherwise fall back to primary face for transparent reporting.
            valid_evals = [e for e in all_face_evals if e["quality_status"] == "valid"]
            selected_eval = (
                max(valid_evals, key=lambda e: e["fake_probability"])
                if valid_evals
                else max(all_face_evals, key=lambda e: e["fake_probability"])
            )
            sel_idx = selected_eval["face_index"] - 1
            primary = usable_faces[sel_idx]
            primary_bbox = primary["bbox"]
            primary_quality = primary["quality"]
            det_score = primary["det_confidence"]
            fake_prob = float(selected_eval["fake_probability"])
            real_prob = max(0.0, 1.0 - fake_prob)
            tensor = primary_tensor if sel_idx == 0 else _preprocess_efficientnet_face(primary["crop"]).to(self.device)
            duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            if abs(fake_prob - thr) <= margin:
                prediction = "inconclusive"
            elif fake_prob > thr:
                prediction = "potential_facial_manipulation"
            else:
                prediction = "no_anomaly_detected"

            hm_bytes: Optional[bytes] = None
            ov_bytes: Optional[bytes] = None
            heatmap_method = None
            if with_heatmap:
                try:
                    target_cls = 1 if fake_prob >= thr else 0
                    hm_bytes, ov_bytes, _ = generate_efficientnet_gradcam(
                        self._df_model,
                        tensor,
                        target_class=target_cls,
                        original_image=image,
                        bbox_xyxy=primary_bbox,
                    )
                    heatmap_method = "cnn_gradcam_conv_head"
                except Exception as exc:
                    logger.warning("EfficientNet Grad-CAM failed: %s", exc)

        result = {
            "task": "facial_deepfake",
            "model_name": self._df_meta["display_name"],
            "model_version": self._df_meta["version"],
            "status": "completed",
            "prediction": prediction,
            "confidence": round(max(fake_prob, real_prob), 4),
            "threshold": thr,
            "inference_duration_ms": duration_ms,
            "result_data": {
                "model_id": self._df_meta["id"],
                "architecture": self._df_meta["architecture"],
                "parameter_count": self._df_meta["parameter_count"],
                "faces_detected": len(usable_faces),
                "faces_evaluated": len(all_face_evals),
                "all_face_evaluations": all_face_evals,
                "faces_detected_total": len(usable_faces) + len(rejected_faces),
                "usable_faces": len(usable_faces),
                "rejected_faces": len(rejected_faces),
                "rejected_face_details": rejected_summary,
                "primary_face_bbox": list(primary_bbox),
                "primary_face_quality": primary_quality,
                "face_detector": self._face_detector.backend,
                "face_detection_confidence": det_score,
                "fake_probability": round(fake_prob, 5),
                "real_probability": round(real_prob, 5),
                "heatmap_method": heatmap_method,
            },
        }
        return result, hm_bytes, ov_bytes


model_registry = ModelRegistry()
