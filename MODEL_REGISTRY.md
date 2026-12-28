# MODEL_REGISTRY.md — REALVISION 3.0 (MediaDNA)

**Developer:** Krishna Vamshi (Individual Project)  
**Release:** `3.0.0`

---

## Active Production Models

| Engine / Role | Model Identifier | Architecture | Params | License | Checkpoint / Verification | Active Threshold | Status |
|---|---|---|---:|---|---|---|---|
| **PixelDNA / VideoDNA — Global AI Detector** | `Smogy/SMOGY-Ai-images-detector` | `SwinForImageClassification` (`swin-base-224`) | `86,745,274` | **`CC-BY-NC-4.0`** *(non-commercial)* | Cached via Hugging Face Hub (`AI_GEN_BACKEND=smogy`; rollback: `vit_ensemble`) | `0.50` (`±0.08` inconclusive) | Active |
| **PixelDNA — Regional Secondary Verifier** | `buildborderless/CommunityForensics-DeepfakeDet-ViT` | `ViTForImageClassification` (`vit_small_patch16_384`) | `21,811,969` | See HF card | Cached via Hugging Face Hub (`0.0%` FPR on `Hemg` `n=60` real images) | Corroboration: `>= 0.35` (or standalone `>= 0.65`) | Active *(Standard: flagged crops; Advanced: all crops)* |
| **PixelDNA / VideoDNA — Face Detector (5 Landmarks)** | `face_detection_yunet_2023mar.onnx` | OpenCV `FaceDetectorYN` (YuNet CNN) | `~232 KB` | **MIT** | `backend/app/ml/weights/face_detection_yunet_2023mar.onnx` · SHA-256: `8F2383E4DD3CFBB4553EA8718107FC0423210DC964F9F4280604804ED2552FA4` | `det_conf >= 0.72`, `min_px >= 40`, `yaw_proxy <= 0.65`, `eye_ratio >= 0.22`, `lap_var >= 25.0` | Active *(replaces Haar `profileface`)* |
| **PixelDNA / VideoDNA — Facial Deepfake** | `Fealtyy/deepfake-detector-efficientnet-b4` | EfficientNet-B4 (`timm`, 2-class head) | `17,552,202` | **MIT** | Cached via Hugging Face Hub (`92.5%` acc, `0.961` AUC on `ts0pwo/20K` `n=80`) | `0.50` (`±0.08` inconclusive) + multi-frame neighbor corroboration | Active |
| **PixelDNA — Person Locator (Cropping Only)** | `ssdlite320_mobilenet_v3_large` | SSDLite MobileNetV3-Large (COCO) | `~13.4 MB` | **BSD** | `torchvision` pretrained weights (locates boxes only; NOT a fake detector) | `score >= 0.50` | Active |
| **AudioDNA — Multilingual Speech Anti-Spoofing** | `Gustking/wav2vec2-large-xlsr-deepfake-audio-classification` | `Wav2Vec2ForSequenceClassification` (`wav2vec2-large-xlsr-53`) | `315,701,634` | **Apache-2.0** | Cached via Hugging Face Hub (`id2label={0:'real', 1:'fake'}`) | `0.30` (`±0.08` inconclusive) + acoustic domain warning (`speech_pct < 35%` or `low_bass_pct > 55%`) | Active *(Standard: 4s; Advanced: 2.5s / 1.25s overlap)* |

## Explicitly Unavailable / Pending GPU Training

| Capability | Status | Reason / Next Action |
|---|---|---|
| **Dedicated Pixel-Level Forgery Localization (TruFor / CAT-Net / MVSS-Net)** | Pending GPU | Requires multi-GB external checkpoints + GPU training/evaluation for pixel-level splicing IoU; see `notebooks/REALVISION3_GPU_Training_Guide.ipynb`. |
| **Temporal Video Deepfake Model (AltFreezing / FTCN / VideoMAE)** | Pending GPU | Frame-level + adaptive neighbor corroboration is active on CPU; temporal 3D CNN/transformer requires GPU training/hosting. |
| **SyncDNA (Audio-Visual Lip-Sync, e.g., SyncNet)** | Unavailable | No validated CPU lip-sync checkpoint installed; scores are never fabricated. |
| **Telugu / Hindi / Tamil / Kannada / Malayalam Audio Fine-Tuning** | Pending GPU | XLS-R 53 is pretrained zero-shot on ASVspoof/English-heavy data; Indic speech datasets require GPU fine-tuning on Colab/Kaggle. |
