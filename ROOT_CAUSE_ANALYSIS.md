# ROOT_CAUSE_ANALYSIS.md — REALVISION 3.1 Investigation

**Developer:** Krishna Vamshi (Individual Project)

---

## 1. Why `TRUEPIXEL_Report_a5f6f5da (1).pdf` Contradicted Recent Upgrades

Direct inspection of SQLite record `a5f6f5da3d51465fbbbad5eb8b0bb44d` (`mano_frds_test_.jpeg`) proved **three distinct causes**:

1. **Stale pre-v3.0 analysis revision (NOT fresh inference):**
   - `a5f6f5da` was created at **`2026-12-28 09:13:04 UTC`** — **33 minutes BEFORE** REALVISION 3.0 deployed at `09:46 UTC`.
   - Stored metadata had `secondary_verifier_used = None`, `analysis_mode = None`, `corroborated = None`.
   - Re-downloading the PDF at `09:50:21 UTC` (`RV-20261228-763961`) **only re-rendered the old stored Revision 1 row**; downloading a PDF never runs new AI inference.
   - By contrast, the **fresh re-analysis** `mano frds test (Rev 2)` (`37306640`, `09:48:02 UTC`) returned **`inconclusive`** with **`summary_confidence = 0.0006`** (NOT `100%`!).
2. **Legacy filename & branding bugs (fixed in v3.1):**
   - `frontend/src/pages/AnalysisPage.tsx:165` explicitly passed `TRUEPIXEL_Report_${id}.pdf`, overriding the backend's `REALVISION_Report_${id}.pdf`.
   - `backend/app/reports/pdf_generator.py` and `frontend/src/pages/AboutPage.tsx` still contained hardcoded `"REALVISION 2.0"` strings.
3. **Underlying regional false-positive mechanism (fixed structurally in v3.0/v3.1):**
   - Full-image `SMOGY` (`swin-base-224`) is severely uncalibrated on arbitrary low-light/tightly cropped regions: it scored `r0c1 = 100%`, `r1c1 = 100%`, `person2_upper = 100%`, `person3_upper = 100%` on `mano_frds_test_.jpeg` (and `98.6%–100%` on 4 tiles of real `traffic_image_1.jpg`) while global full-image scores were **`0.06%`** and **`0.0%`**.
   - Pre-v3.0 `explain.py` escalated ANY image with `>= 2` flagged tiles or `peak >= 0.62` straight to **`potential_localized_manipulation` (`100%`)** even when global AI, facial deepfake, ELA, FFT, and Noise were all calm!
   - Fixed via **secondary cross-model verification** using high-precision `CommunityForensics ViT-Small` (`0.0%` FPR baseline): it scored **`0.0%–15.9%`** on every spiked tile of `mano_frds_test_.jpeg` and **`0.0%`** across all tiles of `traffic_image_1.jpg`.

---

## 2. Verification of `1000021595.mp4` Video Regression (Preserved & Verified 3/3)

- **Pre-v3.0 (`e6b2bd45`, `09:11 UTC`):** `potential_facial_manipulation` **`0.9749`** (`41.4%` duration) — caused by Haar `profileface` falsely detecting an **`84×84` shoe on the tile floor**.
- **After YuNet 5-landmark + quality gate + neighbor corroboration (ALL 3 live runs `09:51–09:53 UTC`):**
  - `49a19eaa`: **`no_detected_anomaly` (`0.0669`)** ✅
  - `f8b3d32d` (`Rev 2`): **`no_detected_anomaly` (`0.0187`)** ✅
  - `4bfc3d13`: **`no_detected_anomaly` (`0.0187`)** ✅

---

## 3. Additional REALVISION 3.1 Structural Improvements
- **Multi-face evaluation:** `predict_facial_deepfake` now evaluates **up to 4** quality-verified usable faces (instead of only `usable_faces[0]`), tracking `all_face_evaluations` and selecting the highest-scoring *valid* face while downgrading `low_quality` heavily upscaled faces to `inconclusive`.
- **Historical analysis warnings:** Both `AnalysisPage.tsx` and `pdf_generator.py` detect pre-v3.1 records lacking `decision_engine_version` / `secondary_verifier_used` and clearly warn users to click **Re-analyze**.
- **Honest score separation in PDF:** PDF reports now separate **Global AI Score**, **Facial Deepfake Score**, **Reference Summary Score**, and **Dedicated Pixel Localization (`Unavailable / Pending GPU`)** instead of presenting a raw crop spike as overall confidence.
