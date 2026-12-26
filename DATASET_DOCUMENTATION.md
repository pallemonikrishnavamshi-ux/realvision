# TRUEPIXEL — Dataset Documentation & Acquisition Guide

> **Deployment Policy:** Training and evaluation datasets are **never** deployed to Render or committed to GitHub. Only trained inference weights (downloaded into `MODEL_WEIGHTS_PATH`) and backend inference code run in production.

---

## 1. Candidate Datasets — Verified Availability, Size, License & Access

| Dataset | Purpose | Est. Download Size | License | Access Requirements | Used in TRUEPIXEL? |
|---|---|---:|---|---|---|
| **CIFAKE** (`birdy654/cifake-real-and-ai-generated-synthetic-images`) | Real vs. AI-generated (32×32 CIFAR-10 + SD v1.4) | ~1.5 – 2 GB | MIT / CC BY 4.0 (per mirror) | Open on Kaggle & HF mirror (`dragonintelligence/CIFAKE-image-dataset`) | Available for cross-dataset check |
| **GenImage** (`GenImage-Dataset/GenImage`) | Multi-generator AI-vs-Real (Midjourney, SD, ADM, GLIDE, etc.) | ~500 – 650+ GB | CC BY-NC-SA 4.0 (non-commercial research) | Public via Google Drive / Baidu / HF mirrors | Not downloaded (too large for 24h local CPU) |
| **CASIA v2** (`divg07/casia-20-image-tampering-detection-dataset`) | Splicing & copy-move image forgery (~12,600 images) | ~1.0 – 1.3 GB | Academic / non-commercial only | Kaggle account or academic mirrors | Not downloaded (no trained splicing CNN integrated) |
| **FaceForensics++** (`ondyari/FaceForensics`) | Facial deepfake videos (1,000 original + manipulated) | ~10 GB (compressed) to 50+ GB (raw) | Restricted TUM/MPG academic license | **Approval required** (Google Form request) | Used **upstream** by `Fealtyy/deepfake-detector-efficientnet-b4` |
| **Celeb-DF v2** (`yuezunli/celeb-deepfakeforensics`) | High-quality celebrity deepfake videos (590 real, 5,639 fake) | ~15 – 20 GB | Non-commercial academic terms | **Approval required** (request form) | Not downloaded (requires manual approval) |
| **DFDC** (Kaggle `deepfake-detection-challenge`) | Large-scale deepfake video benchmark (119k+ clips) | ~400 – 450 GB | DFDC Dataset License | Kaggle account + competition terms | Not downloaded (too large for 24h local CPU) |

---

## 2. Public Evaluation Subsets Accessed Automatically (No Auth Needed)

Because local Kaggle credentials (`~/.kaggle/kaggle.json`) were not configured and multi-GB downloads are unnecessary for CPU evaluation, TRUEPIXEL's evaluation scripts sample compact, balanced, labeled subsets via the public Hugging Face `datasets-server` API:

1. **`Hemg/AI-Generated-vs-Real-Images-Datasets`** (152,710 total, ungated, labels: `AiArtData` vs. `RealArt`)
   - Used by `evaluation/scripts/evaluate_models.py` to compare `buildborderless/CommunityForensics-DeepfakeDet-ViT` against `dima806/ai_vs_real_image_detection`.
2. **`ts0pwo/20K_real_and_deepfake_images`** (17,354 total, ungated, labels: `fake`, `real`)
   - Verified label polarity and used by `evaluation/scripts/refresh_face_eval.py` to benchmark `Fealtyy/deepfake-detector-efficientnet-b4` (**92.5% acc, 0.9613 AUC**) vs. `prithivMLmods/Deep-Fake-Detector-v2-Model` (**35.0% acc, 0.4569 AUC**).
   - *Data Quality Note:* `Hemg/deepfake-and-real-images` was tested first and **excluded** because its Hugging Face label polarity appeared inverted relative to both `CommunityForensics ViT-Small` (`AUC = 0.1000`) and `Deep-Fake-Detector-v2` (`AUC = 0.0289`).
3. **`dragonintelligence/CIFAKE-image-dataset`** (120,000 total, ungated)
   - Available for cross-dataset robustness checks (note: native `32×32` CIFAR resolution introduces a domain shift relative to `384×384` ViT inputs).

Every actual dataset, split, class distribution, sample count, confusion matrix, and metric measured is recorded in `evaluation/metrics/latest_evaluation.json` and served live on the **Model Performance** page (`/performance`).

---

## 3. Manual Download Instructions (If Full Local Benchmarks Are Desired)

If you wish to run larger offline evaluations or Colab/Kaggle GPU fine-tuning later:

### Option A — CIFAKE (Kaggle, ~1.5 GB)
1. Download from: https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images
2. Extract into:
   ```text
   TRUEPIXEL/evaluation/data/cifake/
   ├── train/{REAL,FAKE}/
   └── test/{REAL,FAKE}/
   ```

### Option B — CASIA v2 (Kaggle, ~1.3 GB)
1. Download from: https://www.kaggle.com/datasets/divg07/casia-20-image-tampering-detection-dataset
2. Extract into:
   ```text
   TRUEPIXEL/evaluation/data/casia2/
   ├── Au/   (authentic)
   └── Tp/   (tampered)
   ```

### Option C — FaceForensics++ / Celeb-DF v2 (Approval Required)
- **FaceForensics++:** Submit the access request form at https://github.com/ondyari/FaceForensics → run the emailed download script targeting `c23` (compressed) only.
- **Celeb-DF v2:** Submit the access request form at https://github.com/yuezunli/celeb-deepfakeforensics → extract to `TRUEPIXEL/evaluation/data/celeb_df_v2/`.

### Option D — Optional Kaggle CLI Setup
1. Visit https://www.kaggle.com/settings → **Create New Token** (downloads `kaggle.json`).
2. Save to `%USERPROFILE%\.kaggle\kaggle.json`.
3. Never commit `kaggle.json` to GitHub.

---

## 4. Upstream Training Datasets (Pretrained Weights)

TRUEPIXEL reuses two MIT-licensed pretrained checkpoints without claiming to have trained them from scratch:
- **`buildborderless/CommunityForensics-DeepfakeDet-ViT`:** Trained upstream on 2.7M images across 4,803 generators (CVPR 2025 Community Forensics, `arXiv:2411.04125`).
- **`Fealtyy/deepfake-detector-efficientnet-b4`:** Trained upstream on FaceForensics++, StyleGAN2 synthetic faces, and Kaggle 140k Real & Fake Faces.
