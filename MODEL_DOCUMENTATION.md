# TRUEPIXEL — Model Documentation

All technical metadata below matches the verified Hugging Face model cards and actual backend implementation. Published benchmark figures are explicitly distinguished from TRUEPIXEL's own measured held-out evaluation results.

---

## 1. AI-Generated Image Detector (Selected)

- **Display Name:** CommunityForensics ViT-Small
- **Repository:** `buildborderless/CommunityForensics-DeepfakeDet-ViT`
- **Paper:** *Community Forensics: Using Thousands of Generators to Train Fake Image Detectors* (CVPR 2025, arXiv:2411.04125)
- **Architecture:** `ViTForImageClassification` (`vit_small_patch16_384.augreg_in21k_ft_in1k`)
  - `num_attention_heads`: 6
  - `intermediate_size`: 1536
  - `num_labels`: 1 (fixed July 2026 release)
- **Parameter Count:** `21,811,969` (also recomputed dynamically from live PyTorch model upon load)
- **License:** MIT
- **Input Resolution & Preprocessing:**
  1. Convert to RGB
  2. Resize `shortest_edge = 440` (`BICUBIC`)
  3. Center-crop `384 × 384`
  4. Scale to `[0, 1]` and normalize with CLIP mean `[0.48145466, 0.4578275, 0.40821073]`, std `[0.26862954, 0.26130258, 0.27577711]`
- **Input Tensor Shape:** `(1, 3, 384, 384)`
- **Output & Activation:** Single logit → `sigmoid(logit)` interpreted as raw `fake_probability` (`real_probability = 1 - fake_probability`)
- **Decision Threshold:** `0.50` (configurable via `AI_GEN_THRESHOLD`), inconclusive band ±`0.10`
- **Explainability:** Gradient-weighted patch token attribution hooked at `vit.layernorm` (channel-averaged gradients × patch activations, ReLU, Gaussian smoothing, projected back onto the center-cropped region of the original image).
- **Training Data (per model card):** 2.7M samples across 4,803 generators. Exact loss function / optimizer hyperparameters are not repeated here unless published in the upstream repo.
- **Known Limitations:**
  - Center cropping discards peripheral regions of very wide/tall images.
  - Heavy compression, resizing, screenshots, and post-release generators can reduce accuracy.
  - Sigmoid output is uncalibrated and should not be treated as a guaranteed probability of authenticity.

---

## 2. Facial Deepfake Detector (Selected)

- **Display Name:** EfficientNet-B4 Deepfake Detector
- **Repository:** `Fealtyy/deepfake-detector-efficientnet-b4`
- **Architecture:** `efficientnet_b4` (`timm`) with 2-class linear classification head
- **Parameter Count:** `17,552,202` (exact live count measured from PyTorch model)
- **License:** MIT
- **Face Detection Gate:** OpenCV Haar Cascade (`haarcascade_frontalface_default.xml`, zero external download) or optional OpenCV DNN ResNet-10 SSD if weights exist locally. When no face is detected, inference is skipped and labeled **Not Applicable**.
- **Input Resolution & Preprocessing:** Largest detected face cropped with 25% context margin → RGB → Resize `224 × 224` (`BICUBIC`) → ImageNet mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`.
- **Input Tensor Shape:** `(1, 3, 224, 224)`
- **Output & Activation:** `softmax(logits, dim=1)` over `[real, fake]` (index 0 = real, index 1 = fake).
- **Decision Threshold:** `0.50` (configurable via `DEEPFAKE_THRESHOLD`), inconclusive band ±`0.10`.
- **Explainability:** Classic convolutional **Grad-CAM** on `model.conv_head` (final convolutional layer), projected back onto the detected face bounding box on the full image.
- **Training Data (per model card):** Multi-dataset mix of FaceForensics++, StyleGAN2 synthetic faces, and 140k Real and Fake Faces (Kaggle). Author-reported in-distribution validation metrics: 99.24% accuracy, 0.9968 AUC-ROC (note: author's split is not published; treat strictly as upstream reported figures, NOT TRUEPIXEL test results).
- **Known Limitations:**
  - Trained mainly on face-swaps and StyleGAN2-era synthetic faces; newer diffusion face swaps may evade detection.
  - Operates frame-by-frame with no temporal sequence modeling.
  - Sensitive to extreme poses, low resolution, heavy occlusion, and Haar cascade false negatives/positives.

---

## 3. Comparison Candidate (Optional Benchmark Only)

- **Repository:** `dima806/ai_vs_real_image_detection`
- **Architecture:** `ViTForImageClassification` (`vit-base-patch16-224`, `85,800,194` params)
- **License:** Apache-2.0
- **Role:** Included in `evaluation/scripts/evaluate_models.py` for side-by-side comparison against the lighter `21.8M`-param CommunityForensics ViT-Small model. Not loaded in production inference.

---

## 4. Traditional Digital Image Forensic Algorithms

1. **Error Level Analysis (ELA):** JPEG recompression at quality `90`, pixel-wise absolute difference scaled by `15×`, visualized with `COLORMAP_INFERNO` plus block-level CV and outlier ratio.
2. **2D FFT Frequency Spectrum:** Hann-windowed grayscale 2D FFT, centered with `fftshift`, log-magnitude normalized and mapped with `COLORMAP_VIRIDIS`, plus low/mid/high radial energy ratios and outer-band peak z-score.
3. **EXIF Metadata Integrity:** Pillow `getexif()` parsing with privacy redaction (`GPSInfo`, `MakerNote`, `UserComment` stripped). Editing software keywords highlighted neutrally. Missing EXIF never flags an image as manipulated.
4. **Local Noise Residual Consistency:** Discrete 3×3 Laplacian median residual across a `16×16` spatial grid, mapped with `COLORMAP_MAGMA`. Explicitly presented as a supplementary statistical cue — NOT a trained splicing classifier.
