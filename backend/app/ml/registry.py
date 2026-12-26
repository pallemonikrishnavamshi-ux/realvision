"""Thread-safe ML model registry with lazy loading, exact preprocessing, and real inference."""

import logging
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
from app.ml.gradcam import generate_efficientnet_gradcam, generate_vit_patch_gradcam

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
    Implemented explicitly so behavior is identical across transformers 4.x and 5.x.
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


class ModelRegistry:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.settings = get_settings()
        self.device = torch.device(self.settings.model_device)
        self.cache_dir = Path(self.settings.model_weights_path)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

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
            "output_activation": "sigmoid (single logit: fake_probability)",
            "explainability": "ViT gradient-weighted patch token attribution",
            "training_data_summary": "2.7M samples across 4,803 generators (CVPR 2025 CommunityForensics)",
            "loaded": False,
            "parameter_count": None,
            "load_time_s": None,
            "error": None,
        }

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
                # Verify config invariants from fixed CommunityForensics release
                cfg = model.config
                if getattr(cfg, "num_labels", None) != 1:
                    logger.warning("Unexpected num_labels=%s on %s", getattr(cfg, "num_labels", None), self.settings.ai_gen_model_id)
                self._ai_model = model
                self._ai_meta["loaded"] = True
                self._ai_meta["parameter_count"] = _count_parameters(model)
                self._ai_meta["load_time_s"] = round(time.perf_counter() - t0, 3)
                self._ai_meta["error"] = None
                logger.info(
                    "Loaded %s (%d params) in %.2fs",
                    self._ai_meta["display_name"],
                    self._ai_meta["parameter_count"],
                    self._ai_meta["load_time_s"],
                )
                return True
            except Exception as exc:
                self._ai_meta["loaded"] = False
                self._ai_meta["error"] = str(exc)
                logger.exception("Failed to load AI-generated detector: %s", exc)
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
                state = load_file(weights_path)
                model.load_state_dict(state)
                model.to(self.device)
                model.eval()
                self._df_model = model
                self._df_meta["loaded"] = True
                self._df_meta["parameter_count"] = _count_parameters(model)
                self._df_meta["load_time_s"] = round(time.perf_counter() - t0, 3)
                self._df_meta["error"] = None
                logger.info(
                    "Loaded %s (%d params) in %.2fs",
                    self._df_meta["display_name"],
                    self._df_meta["parameter_count"],
                    self._df_meta["load_time_s"],
                )
                return True
            except Exception as exc:
                self._df_meta["loaded"] = False
                self._df_meta["error"] = str(exc)
                logger.exception("Failed to load facial deepfake detector: %s", exc)
                return False

    def get_models_info(self) -> List[Dict[str, Any]]:
        return [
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

    def get_health_status(self) -> Dict[str, Any]:
        return {
            "device": str(self.device),
            "ai_generated_detector": {
                "id": self._ai_meta["id"],
                "enabled": self.settings.enable_ai_gen_model,
                "loaded": self._ai_meta["loaded"],
                "parameter_count": self._ai_meta["parameter_count"],
                "error": self._ai_meta["error"],
            },
            "facial_deepfake_detector": {
                "id": self._df_meta["id"],
                "enabled": self.settings.enable_deepfake_model,
                "loaded": self._df_meta["loaded"],
                "parameter_count": self._df_meta["parameter_count"],
                "face_detector": self._face_detector.backend,
                "error": self._df_meta["error"],
            },
        }

    def predict_ai_generated(
        self,
        image: Image.Image,
        with_heatmap: bool = True,
    ) -> Tuple[Dict[str, Any], Optional[bytes], Optional[bytes]]:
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
        tensor = _preprocess_community_forensics(image).to(self.device)
        with self._lock:
            with torch.no_grad():
                outputs = self._ai_model(pixel_values=tensor)
                logit = float(outputs.logits[0, 0].item())
                fake_prob = float(torch.sigmoid(outputs.logits[0, 0]).item())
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
                    hm_bytes, ov_bytes, _ = generate_vit_patch_gradcam(
                        self._ai_model,
                        tensor,
                        image,
                        target_is_fake=(fake_prob >= thr),
                    )
                    heatmap_method = "vit_gradient_weighted_patch_attribution"
                except Exception as exc:
                    logger.warning("ViT attribution failed: %s", exc)

        result = {
            "task": "ai_generated",
            "model_name": self._ai_meta["display_name"],
            "model_version": self._ai_meta["version"],
            "status": "completed",
            "prediction": prediction,
            "confidence": round(max(fake_prob, real_prob), 4),
            "threshold": thr,
            "inference_duration_ms": duration_ms,
            "result_data": {
                "model_id": self._ai_meta["id"],
                "architecture": self._ai_meta["architecture"],
                "parameter_count": self._ai_meta["parameter_count"],
                "raw_logit": round(logit, 5),
                "fake_probability": round(fake_prob, 5),
                "real_probability": round(real_prob, 5),
                "heatmap_method": heatmap_method,
            },
        }
        return result, hm_bytes, ov_bytes

    def predict_facial_deepfake(
        self,
        image: Image.Image,
        with_heatmap: bool = True,
    ) -> Tuple[Dict[str, Any], Optional[bytes], Optional[bytes]]:
        faces = self._face_detector.detect_faces(image)
        if not faces:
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
                        "face_detector": self._face_detector.backend,
                        "reason": "No human face detected in image; face-specific deepfake detector skipped.",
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
                        "faces_detected": len(faces),
                        "model_id": self._df_meta["id"],
                    },
                },
                None,
                None,
            )

        primary_bbox, primary_crop, det_score = faces[0]
        t0 = time.perf_counter()
        tensor = _preprocess_efficientnet_face(primary_crop).to(self.device)
        with self._lock:
            with torch.no_grad():
                logits = self._df_model(tensor)
                probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
                real_prob = float(probs[0])
                fake_prob = float(probs[1])

            duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            thr = self.settings.deepfake_threshold
            margin = self.settings.inconclusive_margin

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
                "faces_detected": len(faces),
                "primary_face_bbox": list(primary_bbox),
                "face_detector": self._face_detector.backend,
                "face_detection_confidence": det_score,
                "fake_probability": round(fake_prob, 5),
                "real_probability": round(real_prob, 5),
                "heatmap_method": heatmap_method,
            },
        }
        return result, hm_bytes, ov_bytes


model_registry = ModelRegistry()
