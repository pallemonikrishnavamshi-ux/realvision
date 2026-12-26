# TRUEPIXEL — Technical Knowledge & Judge Q&A Guide

**Prepared for:** Team Null Pointer  
**Tagline:** Detect. Localize. Explain. Verify.

This guide explains every concept actually implemented in TRUEPIXEL in clear, accurate language—so every member of Team Null Pointer can defend the architecture, math, limitations, and design choices independently during hackathon judging.

---

## 1. Core Concepts

### Problem Statement & Uniqueness
Modern generative AI and face-swap models produce photorealistic media. Existing black-box detectors return only "Real" or "Fake" with no justification. TRUEPIXEL answers **four forensic questions** simultaneously:
- **WHAT:** Specialized detectors classify AI-generated synthesis and facial manipulation independently.
- **WHERE:** ViT gradient-weighted patch attribution and CNN Grad-CAM highlight influential regions, alongside ELA and noise-residual maps.
- **WHEN:** Video frame sampling aggregates consecutive suspicious predictions into clickable seekable timeline intervals.
- **WHY:** Deterministic, grounded explanations list actual model outputs, forensic metrics, and explicit limitations.

### AI vs. Machine Learning vs. Deep Learning vs. Computer Vision
- **AI:** Broad field of systems performing tasks needing human-like perception/reasoning.
- **Machine Learning (ML):** Systems learning statistical patterns from data (e.g., classifying pixels into Real vs. Fake) instead of hard-coded rules.
- **Deep Learning (DL):** Subset of ML using multi-layer neural networks (CNNs, Vision Transformers) to learn hierarchical visual features automatically.
- **Computer Vision:** Enabling machines to interpret images and video (face detection, forensic transforms, classification, localization).

### Architectures Selected (and Why)
1. **AI-Generated Image Detection — `buildborderless/CommunityForensics-DeepfakeDet-ViT` (ViT-Small, 21.8M params, MIT):**
   - A Vision Transformer splits the image into `16×16` patches, projects them into embedding vectors, adds positional encodings, and passes them through self-attention blocks (`6` heads, `1536` MLP hidden dim) to capture **global** inconsistencies across the entire image.
   - Trained upstream on **2.7M images across 4,803 generators** (CVPR 2025 *Community Forensics*), making it far stronger on diverse unseen generators than small single-generator CIFAKE models.
   - Only ~21.8M parameters (roughly 4× smaller than ViT-Base's 85.8M), enabling practical CPU inference.
2. **Facial Deepfake Detection — `Fealtyy/deepfake-detector-efficientnet-b4` (EfficientNet-B4, ~17.7M params, MIT):**
   - A Convolutional Neural Network (CNN) using depthwise separable convolutions, squeeze-and-excitation attention, and compound scaling to catch **local** blending seams, eye/skin texture artifacts, and warping around faces.
   - Only runs when OpenCV detects a face; otherwise marked **Not Applicable**.
   - Exposes `conv_head` for **classic exact Grad-CAM**.

### Preprocessing, Normalization & Tensors
- **CommunityForensics ViT-Small:** RGB → resize shortest edge to `440` (`BICUBIC`) → center-crop `384×384` → scale `[0,1]` → normalize using CLIP mean/std → tensor `(1, 3, 384, 384)`. (Avoiding naïve squashing preserves aspect ratio and forensic texture geometry!)
- **EfficientNet-B4:** Face crop (+25% context margin) → RGB → resize `224×224` → scale `[0,1]` → ImageNet mean/std → tensor `(1, 3, 224, 224)`.

### Activation Functions & Confidence Thresholds
- **Sigmoid (`σ(z) = 1 / (1 + e^-z)`):** Used by CommunityForensics ViT-Small's single logit output to map any real number to `(0, 1)`.
- **Softmax (`e^z_i / Σ e^z_j`):** Used by EfficientNet-B4's 2-class head (`[real, fake]`) so scores sum to `1`.
- **Thresholding & Inconclusive Band:** Default threshold is `0.50`, with an inconclusive band `[0.40, 0.60]`. Scores near `0.50` honestly report **Inconclusive** rather than forcing a brittle guess.
- **Calibration Caveat:** Raw softmax/sigmoid outputs reflect model confidence relative to its training distribution, NOT a mathematically guaranteed probability of correctness.

### Explainability Methods
- **Classic Grad-CAM (EfficientNet-B4):** Forward-hooks activations `A^k` of `conv_head`, backpropagates target class logit `y^c` to compute gradients `∂y^c/∂A^k`, spatially averages gradients into channel weights `α_k^c`, computes `ReLU(Σ α_k^c A^k)`, normalizes `[0,1]`, and overlays onto the face box.
- **ViT Gradient-Weighted Patch Attribution (ViT-Small):** Hooks `vit.layernorm`, discards the `[CLS]` token, computes channel-weighted ReLU attribution across the `24×24` patch grid from activations × gradients, applies light Gaussian smoothing, and maps back to the center-cropped region of the original image.
- **Important:** Both heatmaps show *where the model looked*, NOT independent proof of forgery.

### Traditional Digital Image Forensics
- **Error Level Analysis (ELA):** Recompresses image as JPEG quality `90`, computes amplified (`15×`) pixel-wise absolute difference. Edited/spliced regions saved at different compression levels may respond differently, though high-contrast edges and PNG/social-reencoded images can mislead.
- **2D FFT Frequency Spectrum:** Applies a Hann window to suppress edge leakage, computes centered 2D Fast Fourier Transform, plots log magnitude (`log(1+|F|)`), and reports low/mid/high radial energy ratios and outer-band peak z-score (revealing periodic grids/resampling).
- **EXIF Metadata Integrity:** Extracts camera, date, orientation, and software tags while **redacting GPS coordinates** for privacy. Missing EXIF is neutral (common on WhatsApp/PNG/screenshots) and **never** flags an image as fake.
- **Local Noise Residual Consistency:** Applies a `3×3` Laplacian filter and computes median residual magnitude across a `16×16` grid to spot divergent noise variance (supplementary cue, NOT a trained splicing classifier).

### Evaluation Metrics Explained
- **Accuracy:** `(TP + TN) / Total` — misleading on imbalanced datasets.
- **Precision:** `TP / (TP + FP)` — of images flagged Fake, how many truly are?
- **Recall (Sensitivity):** `TP / (TP + FN)` — of truly Fake images, how many did we catch?
- **F1-Score:** Harmonic mean `2·P·R / (P+R)`.
- **ROC-AUC:** Probability a random Fake receives a higher score than a random Real across all thresholds.
- **FPR / FNR:** False alarm rate `FP/(FP+TN)` vs. missed detection rate `FN/(FN+TP)`.
- **Confusion Matrix:** `[[TN, FP], [FN, TP]]` grid showing exact prediction counts.

### Engineering & Security Stack
- **FastAPI + Uvicorn:** Async-ready Python API with automatic Pydantic validation and OpenAPI docs (`/docs`).
- **SQLAlchemy + SQLite/PostgreSQL:** Relational persistence with foreign keys, cascade deletion, and zero-code migration path to PostgreSQL on Render.
- **Workspace Isolation:** Cryptographically signed HMAC-SHA256 HTTP-only cookie prevents users from viewing, renaming, deleting, or downloading another user's sessions.
- **Upload Security:** Extension allowlist + size limit + binary magic-byte signature verification + UUID filenames + path traversal guard (`resolve_safe_path`).
- **Video Pipeline:** OpenCV `cv2.VideoCapture` frame sampling at `1 fps` (max `25 MB` / `60 s`), single-concurrency semaphore protecting CPU/RAM, background thread with progress polling (`GET /api/jobs/{id}`), temporary file cleanup in `finally`.
- **ReportLab:** Generates genuine PDF reports directly from persisted database records and stored visualization files.

---

## 2. Hackathon Judge Q&A (55 Grounded Questions & Answers)

1. **Q: What problem does TRUEPIXEL solve?**  
   A: Most detectors give an opaque "Real/Fake" label. TRUEPIXEL delivers explainable, multi-signal evidence—classification, visual heatmaps, approximate video timestamps, traditional forensics, and downloadable PDF reports—while communicating uncertainty honestly.
2. **Q: Why the name TRUEPIXEL and tagline?**  
   A: Manipulations often leave subtle pixel, compression, or frequency anomalies. "Detect. Localize. Explain. Verify." mirrors our pipeline from classification through visual/temporal localization to transparent human verification.
3. **Q: Are your AI predictions real or mocked?**  
   A: 100% real. We run two genuine, MIT-licensed pretrained PyTorch models on CPU: `CommunityForensics-DeepfakeDet-ViT` and `Fealtyy/deepfake-detector-efficientnet-b4`. If a model fails to load, the API returns an explicit error (`503`), never a fake prediction.
4. **Q: Why did you choose CommunityForensics ViT-Small over a CIFAKE-only CNN?**  
   A: CIFAKE models are trained only on 32×32 CIFAR-10 and Stable Diffusion 1.4. CommunityForensics was trained on 2.7M samples across 4,803 generators (CVPR 2025) and only uses 21.8M parameters, generalizing far better on real-world images.
5. **Q: Why use a separate model for facial deepfakes?**  
   A: Face swaps (like FaceForensics++) alter localized facial boundaries and textures inside an otherwise real frame. EfficientNet-B4 trained specifically on cropped faces specializes in those artifacts, and skipping it when no face is detected avoids irrelevant noise.
6. **Q: How do you detect faces?**  
   A: OpenCV Haar Cascade (`haarcascade_frontalface_default.xml`) by default for zero external dependencies and speed, with plug-in support for OpenCV DNN ResNet-10 SSD if its weights are placed in `models_cache/face_detector/`.
7. **Q: What happens if an uploaded image has no human face?**  
   A: The facial deepfake task is explicitly marked `Not Applicable`, while the AI-generated detector, ELA, 2D FFT, EXIF, and noise-residual analyses still execute normally.
8. **Q: Why don't you average the AI-gen and deepfake scores into one authenticity percentage?**  
   A: They measure different tasks on different input regions (whole image vs. cropped face) and are uncalibrated. Averaging unrelated raw probabilities would be statistically meaningless.
9. **Q: Do you claim 100% accuracy or proof of forgery?**  
   A: Never. Our UI, explanations, API notes, and PDF reports all clearly state that outputs are probabilistic indicators, not conclusive proof.
10. **Q: Why is there an "Inconclusive" band?**  
    A: Scores within `±0.10` of the `0.50` threshold (i.e., `0.40–0.60`) represent high uncertainty. Surfacing them as Inconclusive prevents overconfident false alarms.
11. **Q: How many parameters do your models have?**  
    A: CommunityForensics ViT-Small has `21,811,969` parameters; EfficientNet-B4 has `17,552,202` parameters. Both counts are dynamically computed from the live PyTorch models via `sum(p.numel() for p in model.parameters())`.
12. **Q: Did you train these models yourself?**  
    A: No—we transparently document that both are MIT-licensed pretrained checkpoints downloaded from Hugging Face. We avoid claiming we trained models we didn't, and we focus our engineering on faithful preprocessing, integration, Grad-CAM explainability, forensics, evaluation, and full-stack reliability.
13. **Q: Why didn't you use `Dafilab/ai-image-detector`?**  
    A: During Phase 1 feasibility probing, `Dafilab/ai-image-detector` was gated (`gated=auto`), preventing automated deployment downloads without manual auth tokens.
14. **Q: What subtle bug did you avoid on CommunityForensics?**  
    A: The repo requires `shortest_edge=440` resize followed by `384×384` center crop and CLIP normalization (not naïve squashing to `384×384`). We verified `preprocessor_config.json` directly and coded that exact pipeline explicitly so it works across `transformers` 4.x and 5.x.
15. **Q: What is Grad-CAM and how do you compute it?**  
    A: Gradient-weighted Class Activation Mapping uses forward activations and backward gradients at EfficientNet-B4's final `conv_head` layer, globally averages gradients to weight each feature map channel, sums them with ReLU, and overlays the result on the detected face region.
16. **Q: Does ViT support classic convolutional Grad-CAM?**  
    A: No—ViTs lack spatial convolutional feature maps at the head. For ViT-Small we implement genuine gradient-weighted patch token attribution at `vit.layernorm` (channel-weighted ReLU over the `24×24` patch grid) and label it honestly as ViT patch attribution.
17. **Q: Does a red region on a Grad-CAM heatmap prove that region was edited?**  
    A: No. It only shows which spatial regions most influenced the network's output score—even authentic images produce highlighted regions.
18. **Q: How does Error Level Analysis (ELA) work?**  
    A: We re-save the image as JPEG quality `90`, subtract the recompressed pixels from the input, amplify differences `15×`, and measure block-level variance. Regions edited at a different compression history may appear brighter.
19. **Q: When does ELA fail or mislead?**  
    A: On lossless PNG/WebP images, heavily recompressed social-media JPEGs, screenshots, or sharp natural high-contrast edges.
20. **Q: Why include a 2D FFT frequency spectrum?**  
    A: Resampling, periodic compression grids, and some generative upsamplers can create abnormal spikes in the frequency domain. We apply a Hann window to eliminate border leakage before computing the centered log-magnitude spectrum.
21. **Q: Can FFT alone prove an image is AI-generated?**  
    A: No. Modern diffusion models mimic natural spectral decay closely, and normal resizing/JPEG compression also alters high-frequency bands.
22. **Q: If EXIF metadata is missing, do you mark the image as fake?**  
    A: Never. Messaging apps, screenshots, and web exports routinely strip EXIF. Missing metadata is explicitly reported as neutral.
23. **Q: How do you protect privacy in EXIF parsing?**  
    A: We explicitly strip/redact `GPSInfo`, `MakerNote`, and `UserComment` so sensitive location coordinates are never saved or displayed.
24. **Q: Do you have a trained neural splicing/copy-move forgery model?**  
    A: Not in this release—we checked public Hugging Face weights and avoided using unrelated document-forgery or ImageNet checkpoints. General splicing cues are honestly provided via traditional ELA, FFT, and Laplacian noise-residual maps.
25. **Q: How does video analysis work?**  
    A: OpenCV validates metadata and enforces size (`25 MB`) and duration (`60 s`) limits, extracts frames at `1 fps`, runs both neural detectors on each sampled frame, classifies each frame, and aggregates consecutive matching frames into estimated timeline intervals.
26. **Q: Is your video detector a temporal 3D-CNN / Video Transformer?**  
    A: No. It is a frame-level image classifier sampled at discrete intervals, and our UI and reports explicitly state that limitation.
27. **Q: Are unsampled intermediate video frames guaranteed to be authentic?**  
    A: No. At `1 fps`, a sub-second manipulation between frames could be missed. Timestamp boundaries are approximate.
28. **Q: How does clickable timestamp seeking work?**  
    A: Clicking any colour-coded timeline segment, table row, or flagged thumbnail sets `videoRef.current.currentTime` to that segment's representative timestamp and pauses the player for inspection.
29. **Q: What do the timeline colours mean?**  
    A: Green = no anomaly in sampled frames; Red = potential facial manipulation; Purple = potential AI-generated; Amber = inconclusive; Grey = not analyzed / unavailable.
30. **Q: Why make video processing asynchronous with polling?**  
    A: Running two neural networks over 30–60 video frames on CPU takes tens of seconds. Returning HTTP `202` with a background job ID prevents HTTP timeouts and powers the live progress bar.
31. **Q: How do you prevent CPU/RAM exhaustion from concurrent video uploads?**  
    A: A thread semaphore (`MAX_CONCURRENT_VIDEO_JOBS=1`) serializes heavy video jobs so memory remains bounded.
32. **Q: Why limit video uploads to 25 MB and 60 seconds?**  
    A: To ensure predictable turnaround and prevent DoS/OOM crashes on CPU-only hosting tiers. All limits are configurable via environment variables.
33. **Q: How do you handle corrupted or disguised files (e.g., an `.exe` renamed `.jpg`)?**  
    A: We check extension allowlists, byte limits, binary magic-byte signatures (`JPEG/PNG/WebP/BMP`, `MP4/MOV ftyp`, `AVI`, `EBML`), and full Pillow/OpenCV decode verification before accepting a file.
34. **Q: How do you prevent path traversal attacks on stored media?**  
    A: Every uploaded and generated file gets a UUID-based storage key, and `resolve_safe_path()` verifies the resolved absolute path remains strictly inside `storage_local_dir`.
35. **Q: How does workspace isolation work without mandatory login?**  
    A: `POST /api/workspace/init` sets an HMAC-SHA256-signed HTTP-only cookie (`truepixel_workspace`). Every list, detail, media, rename, delete, and PDF query filters strictly by the verified `workspace_id`.
36. **Q: Where are analysis results stored?**  
    A: Five normalized SQLAlchemy tables (`analysis_sessions`, `analysis_results`, `forensic_evidence`, `video_segments`, `reports`), running on SQLite locally and PostgreSQL in production on Render.
37. **Q: What happens when a user deletes a session?**  
    A: Both the persisted storage folder (`{workspace_id}/{analysis_id}`) and all cascading database rows are permanently deleted.
38. **Q: How are PDF reports generated?**  
    A: On demand using ReportLab directly from persisted DB rows and stored images—embedding the original media, overlay, ELA, FFT, video intervals table, flagged thumbnails, model metadata, and disclaimers.
39. **Q: Why React + TypeScript + Vite + Tailwind?**  
    A: Fast HMR, strict type safety across API contracts, tiny production bundle (~72 KB gzipped JS), and clean minimal utility styling matching the ChatGPT/Linear/Vercel aesthetic.
40. **Q: Why FastAPI over Flask?**  
    A: Built-in Pydantic v2 schema validation, clean dependency injection, automatic Swagger docs (`/docs`), fast JSON serialization, and native ASGI support.
41. **Q: What is the difference between validation accuracy and test accuracy?**  
    A: Validation data is used during training/tuning (e.g., model selection or threshold tuning). Test data must remain strictly held out to measure unbiased generalization.
42. **Q: Why distinguish upstream model-card accuracy from TRUEPIXEL's measured accuracy?**  
    A: Upstream authors report results on private/in-distribution splits. Scientific honesty requires separating published claims from metrics we actually measured locally using `evaluation/scripts/evaluate_models.py`.
43. **Q: What is data leakage and how do you avoid it?**  
    A: Data leakage happens when duplicates, near-duplicates, or frames from the same video appear in both training and test splits, inflating accuracy. Our evaluation script pulls external held-out datasets untouched during training.
44. **Q: What is overfitting?**  
    A: When a model memorizes training-set artifacts (e.g., specific generator watermarks or image resolutions) and fails to generalize to unseen real-world images.
45. **Q: What is false positive vs. false negative cost in forensics?**  
    A: A false positive wrongly accuses authentic media (reputational harm); a false negative misses manipulated media (misinformation spread). Tracking FPR, FNR, and F1 captures this balance better than accuracy alone.
46. **Q: Why is the Model Performance page showing real artifacts instead of hardcoded numbers?**  
    A: `/api/models/performance` reads `evaluation/metrics/latest_evaluation.json` generated by our actual evaluation script. If absent, the UI explicitly displays "Not Evaluated."
47. **Q: Why did you keep the model weights out of GitHub?**  
    A: PyTorch weights are tens of MBs each; committing binaries bloats git history. Instead, weights download dynamically from Hugging Face into `MODEL_WEIGHTS_PATH` (gitignored).
48. **Q: Can Render's free tier run TRUEPIXEL's backend?**  
    A: Realistically no for full dual-model PyTorch CPU inference—Render's free tier has 512 MB RAM, whereas PyTorch + ViT-Small + EfficientNet-B4 needs ~1.5–2 GB RAM (`standard` plan). We explicitly documented this in `render.yaml`.
49. **Q: Why use Docker for the backend on Render?**  
    A: Guarantees consistent Python 3.12 runtime, FFmpeg, `libglib2.0-0`, `libgomp1`, and reproducible PyTorch CPU wheels.
50. **Q: What features did you intentionally exclude?**  
    A: YouTube/Instagram downloading, live webcam/streaming, audio deepfake detection, unverified AI generator attribution, frontend model training, and chatbot fluff—keeping the system focused, honest, and reliable.
51. **Q: How could TRUEPIXEL scale further after the hackathon?**  
    A: Export models to quantized INT8 ONNX Runtime (CommunityForensics already ships `onnx/model_int8.onnx`), add S3/Supabase persistent object storage, add a dedicated TruFor-style pixel-level splicing localizer, and replace Haar cascade with RetinaFace/YuNet.
52. **Q: What is the difference between `no_anomaly_detected` and "Authentic"?**  
    A: We intentionally say "No Strong Anomaly Detected" instead of "Authentic" because absence of detected forensic artifacts never proves an image is genuine.
53. **Q: How are explanations generated—do you call an LLM?**  
    A: No LLM is needed or called! Deterministic templates grounded directly in measured model probabilities, face counts, ELA/FFT/noise stats, and EXIF fields guarantee zero hallucinated evidence.
54. **Q: What happens if the frontend cannot reach the backend or models fail?**  
    A: Clear inline error banners explain the exact failure (validation error, `503` model unavailable, network error) without crashing the UI or masking errors.
55. **Q: How do you test TRUEPIXEL?**  
    A: Pytest unit/integration tests cover forensic math, video segment aggregation, upload magic-byte rejection, workspace isolation, and health/model APIs; live E2E tests verify real model inference, video processing, PDF generation, and browser UI rendering across desktop/mobile and light/dark modes.
