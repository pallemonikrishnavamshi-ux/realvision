# MODEL_TRAINING_GUIDE.md — Reproducible GPU Fine-Tuning Guide (Colab / Kaggle Free T4)

**Developer:** Krishna Vamshi (Individual Project)  
**Note:** Your laptop (`Intel Core i7-1355U`, `16 GB RAM`, `Intel Iris Xe`) is well-suited for CPU inference (`1.0–1.9 GB` RSS) and threshold calibration, **not** large-scale neural training. Use free **Google Colab T4** or **Kaggle GPU (2×T4)** for fine-tuning and export only the validated checkpoints back into `backend/app/ml/weights/` or Hugging Face Hub.

---

## Track 1 — Pixel-Level Forgery Localization (TruFor / MVSS-Net / CAT-Net)
- **Recommended datasets:** CASIA v2, Columbia Image Splicing, COVERAGE, IMD2020, DEFACTO (verify each license before download).
- **Objective:** Train/evaluate pixel-level binary forgery mask segmentation using **Dice + BCE / Focal Loss**; report **pixel IoU, pixel F1, and image-level AUC** on a held-out source-disjoint test split.
- **Export:** ONNX/FP16/TorchScript checkpoint mapped to CPU with `map_location='cpu'`. Benchmark latency on `512×512` before enabling in `PixelDNA`.

## Track 2 — Multilingual / Indic & Mixed-Audio Deepfake Fine-Tuning
- **Recommended datasets:** ASVspoof 2019 LA, ASVspoof 2021 DF, ASVspoof 5, MLAAD, In-the-Wild Audio Deepfake, plus licensed **AI4Bharat Indic speech** (Telugu, Hindi, Tamil, Kannada, Malayalam) paired with modern TTS/VC systems.
- **Key augmentations (apply equally to real & fake!):** AAC/MP3/Opus codec recompression, **background music mixing (SNR 0–15 dB)**, room reverberation, resampling, and volume jitter — directly addressing mixed cinematic soundtracks like `OpenART_Shortfilm_1.mov`.
- **Architecture:** Start from frozen `Gustking/wav2vec2-large-xlsr-deepfake-audio-classification` (or `microsoft/wavlm-base-plus` + classification head / AASIST backend), apply LoRA or top-4-layer partial fine-tuning with speaker-disjoint splits, evaluate **EER, ROC-AUC, PR-AUC, FPR, and FNR per language**.

## Track 3 — Regional Crop & Composite Calibration
- **Build a crop-specific validation set** containing authentic dark/nighttime/group/patterned-clothing/smartphone crops alongside genuine inpainted/spliced crops (`COCO` + modern inpainting).
- **Fit Platt scaling / temperature scaling** separately for full-frame vs regional tile inputs on the **validation split** only; evaluate final operating point on a **held-out test split** with zero identity/source leakage.

## Track 4 — Temporal Video Deepfake Detection (Optional GPU Track)
- Datasets: FaceForensics++, Celeb-DF v2, DFDC, FakeAVCeleb (requires dataset access agreements).
- Architectures: VideoMAE / FTCN / AltFreezing fine-tuned on face-tracked clip sequences (`8–16` aligned frames) using YuNet 5-landmark crops.

## Integrating Exported Weights Back Into REALVISION 3.0
1. Record checkpoint **SHA-256**, exact dataset splits, license, and test metrics in `MODEL_REGISTRY.md` and `evaluation/metrics/`.
2. Do **not** overwrite existing weights until the new checkpoint beats the baseline on independent held-out splits with controlled FPR (`≤ 5%` target).
3. Update `backend/app/core/config.py`, run `pytest backend\tests -v`, and re-test all 3 diagnostic cases.
