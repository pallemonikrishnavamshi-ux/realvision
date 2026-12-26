"""Deterministic, evidence-grounded explanation builder (global + regional + person + face + forensics)."""

from typing import Any, Dict, List, Optional


def build_image_explanation(
    ai_result: Optional[Dict[str, Any]],
    deepfake_result: Optional[Dict[str, Any]],
    ela_stats: Optional[Dict[str, Any]],
    fft_stats: Optional[Dict[str, Any]],
    exif_stats: Optional[Dict[str, Any]],
    noise_stats: Optional[Dict[str, Any]],
    regional_stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Produces a structured, transparent explanation strictly grounded in actual
    model outputs and forensic measurements. Never invents evidence and never
    treats a low global score as proof against localized manipulation.
    """
    findings: List[str] = []
    supporting_evidence: List[str] = []
    limitations: List[str] = [
        "Synthetic detector scores reflect statistical similarity to training distributions and do NOT conclusively prove authenticity or manipulation.",
        "A low global synthetic score does NOT rule out localized edits or AI-inserted subjects inside an otherwise real photograph.",
        "Heatmaps (Grad-CAM / ViT patch attribution) and regional score maps are distinct evidence types; neither is a confirmed pixel-level forgery mask.",
        "Heavy compression, resizing, screenshots, and unseen generative models can increase false positives or false negatives.",
    ]

    flags: List[str] = []
    inconclusive = False
    summary_score: Optional[float] = None

    # 1. Global AI-generated detector (50/50 ensemble or single fallback)
    global_flagged = False
    global_inconclusive = False
    if ai_result and ai_result.get("status") == "completed":
        pred = ai_result.get("prediction")
        rd = ai_result.get("result_data", {}) or {}
        fake_prob = float(rd.get("fake_probability", 0.0))
        cf_p = rd.get("cf_fake_probability")
        dm_p = rd.get("dima806_fake_probability")
        cf_cal = rd.get("cf_calibrated_probability")
        dm_cal = rd.get("dima806_calibrated_probability")
        dis_gap = rd.get("disagreement_gap")
        high_dis = bool(rd.get("high_disagreement"))
        summary_score = fake_prob

        breakdown = ""
        if cf_p is not None and dm_p is not None:
            cal_tag = (
                f", calibrated CF {cf_cal * 100:.1f}% / dima806 {dm_cal * 100:.1f}%"
                if (cf_cal is not None and dm_cal is not None)
                else ""
            )
            breakdown = f" (raw CF {cf_p * 100:.1f}% / dima806 {dm_p * 100:.1f}%{cal_tag})"

        if high_dis and dis_gap is not None:
            limitations.append(
                f"High model disagreement ({dis_gap * 100:.1f} percentage points between raw CF ViT-Small and dima806 ViT-Base). "
                "Interpret with caution — screenshots, wide-angle smartphone sharpening, and stylized composites commonly trigger disagreement."
            )
            supporting_evidence.append(
                f"Substantial inter-model disagreement observed (raw CF {cf_p * 100:.1f}% vs. raw dima806 {dm_p * 100:.1f}%, gap {dis_gap * 100:.1f} pp)."
            )

        if pred == "potential_ai_generated":
            global_flagged = True
            flags.append("potential_ai_generated")
            findings.append(
                f"Global synthetic detector ({ai_result['model_name']}) flagged this image as potentially AI-generated "
                f"(score: {fake_prob * 100:.1f}%{breakdown}, threshold: {ai_result['threshold']:.2f})."
            )
            supporting_evidence.append(
                f"Ensemble synthetic detector score of {fake_prob:.4f}{breakdown} exceeded the {ai_result['threshold']:.2f} decision threshold."
            )
        elif pred == "inconclusive":
            global_inconclusive = True
            inconclusive = True
            findings.append(
                f"Global synthetic detector returned a borderline/inconclusive score ({fake_prob * 100:.1f}%{breakdown}), "
                f"within the uncertainty band around threshold {ai_result['threshold']:.2f}."
            )
        else:
            findings.append(
                f"Global synthetic detector found no strong full-image synthetic anomaly "
                f"(synthetic detector score: {fake_prob * 100:.1f}%{breakdown}, threshold: {ai_result['threshold']:.2f})."
            )
    elif ai_result and ai_result.get("status") in ("unavailable", "failed"):
        limitations.append(
            f"AI-generated image detector was unavailable: {ai_result.get('result_data', {}).get('error', 'unknown error')}."
        )

    # 2. Localized regional & person-region evidence
    regional_flagged = False
    if regional_stats and regional_stats.get("enabled"):
        n_tiles = regional_stats.get("tiles_analyzed", 0)
        n_persons = regional_stats.get("persons_located", 0)
        n_flag = regional_stats.get("flagged_region_count", 0)
        peak_score = regional_stats.get("max_region_score")
        peak_label = regional_stats.get("max_region_label")
        peak_bbox = regional_stats.get("max_region_bbox")
        spread = float(regional_stats.get("score_spread", 0.0))
        r_thr = float(regional_stats.get("threshold", 0.45))

        # Require stronger multi-region evidence (or high single-region peak >= 0.62)
        # to reduce false positives on authentic text/UI/sky crops.
        strong_regional = (n_flag >= 2) or (peak_score is not None and peak_score >= 0.62)
        if strong_regional and peak_score is not None:
            regional_flagged = True
            flags.append("potential_localized_manipulation")
            findings.append(
                f"Regional multi-scale scan ({n_tiles} overlapping tiles, {n_persons} person box(es)) flagged "
                f"{n_flag} elevated region(s); peak region '{peak_label}' scored {peak_score * 100:.1f}% "
                f"(bbox {peak_bbox}, regional threshold {r_thr:.2f})."
            )
            supporting_evidence.append(
                f"Regional detector score spread across tiles was {spread * 100:.1f} percentage points (peak: {peak_score * 100:.1f}%)."
            )
            if summary_score is None or peak_score > summary_score:
                summary_score = peak_score
        else:
            supporting_evidence.append(
                f"Regional scan across {n_tiles} overlapping tiles ({n_persons} person box(es)) found insufficient localized evidence "
                f"({n_flag} tile(s) ≥ {r_thr:.2f}, peak: {peak_score * 100:.1f}%)." if peak_score is not None else f"Regional scan analyzed {n_tiles} tiles."
            )

        for p in regional_stats.get("persons") or []:
            supporting_evidence.append(
                f"Person #{p['person_index']} located (locator conf {p['locator_confidence'] * 100:.0f}%): "
                f"full-body synthetic score {p['person_score'] * 100:.1f}%, upper-body score {p['upper_body_score'] * 100:.1f}%."
            )

    # 3. Facial deepfake detector
    if deepfake_result:
        st = deepfake_result.get("status")
        if st == "completed":
            pred = deepfake_result.get("prediction")
            rd = deepfake_result.get("result_data", {}) or {}
            fake_prob = float(rd.get("fake_probability", 0.0))
            face_count = rd.get("faces_detected", 1)
            detector = rd.get("face_detector", "haar")
            if pred == "potential_facial_manipulation":
                flags.append("potential_facial_manipulation")
                findings.append(
                    f"Facial deepfake detector ({deepfake_result['model_name']}) flagged the primary detected face "
                    f"(score: {fake_prob * 100:.1f}%, {face_count} face(s), detector: {detector})."
                )
                supporting_evidence.append(
                    f"EfficientNet-B4 facial detector scored the cropped face at {fake_prob:.4f} (threshold: {deepfake_result['threshold']:.2f})."
                )
                if summary_score is None or fake_prob > summary_score:
                    summary_score = fake_prob
            elif pred == "inconclusive":
                inconclusive = True
                findings.append(
                    f"Facial deepfake detector returned an inconclusive score ({fake_prob * 100:.1f}%) on the detected face."
                )
            else:
                findings.append(
                    f"Facial deepfake detector found no face-swap anomaly on the detected face "
                    f"(deepfake score: {fake_prob * 100:.1f}%, detector: {detector}). Note: face-swap detectors do not catch every AI-inserted person."
                )
        elif st == "not_applicable":
            findings.append(
                "Facial deepfake detection was skipped (Not Applicable) because no usable human face was detected."
            )

    # 4. Traditional forensic cues
    if ela_stats:
        if ela_stats.get("outlier_block_ratio", 0) > 0.08 and ela_stats.get("block_cv", 0) > 0.75:
            supporting_evidence.append(
                f"ELA shows elevated regional error variation (block CV {ela_stats['block_cv']:.2f}, "
                f"{ela_stats['outlier_block_ratio'] * 100:.1f}% outlier blocks)."
            )
        else:
            supporting_evidence.append(
                f"ELA error distribution appears relatively consistent (mean error {ela_stats['mean_error']:.2f}, block CV {ela_stats['block_cv']:.2f})."
            )
    if fft_stats and fft_stats.get("outer_band_peak_zscore", 0) > 3.8:
        supporting_evidence.append(
            f"2D FFT detected outer-band spectral peaks (z-score {fft_stats['outer_band_peak_zscore']:.2f})."
        )
    if exif_stats:
        tools = exif_stats.get("matched_editing_software") or []
        if tools:
            supporting_evidence.append(f"EXIF software tag references: {', '.join(tools)}.")
        elif not exif_stats.get("exif_present"):
            supporting_evidence.append("EXIF metadata is absent (neutral finding — common after social media re-encoding or screenshots).")
    if noise_stats and noise_stats.get("outlier_block_ratio", 0) > 0.12:
        supporting_evidence.append(
            f"Laplacian noise-residual map shows elevated regional variance ({noise_stats['outlier_block_ratio'] * 100:.1f}% outlier blocks)."
        )

    limitations.append(
        "General splicing localization uses multi-scale regional synthetic scores plus traditional cues (ELA, 2D FFT, noise residuals), "
        "not a dedicated pixel-level TruFor/CAT-Net splicing neural network."
    )

    # Final structured verdict (distinguishing global vs localized vs facial!)
    has_face_flag = "potential_facial_manipulation" in flags
    if global_flagged and has_face_flag:
        verdict = "potential_ai_and_face_manipulation"
        headline = "Potential AI-Generated & Facial Manipulation Signals Detected"
    elif has_face_flag:
        verdict = "potential_facial_manipulation"
        headline = "Potential Facial Manipulation Detected"
    elif global_flagged:
        verdict = "potential_ai_generated"
        headline = "Potential AI-Generated Content Detected"
    elif regional_flagged:
        verdict = "potential_localized_manipulation"
        headline = "Potential Localized Manipulation / Regional Anomaly"
    elif global_inconclusive or inconclusive:
        verdict = "inconclusive"
        headline = "Inconclusive — Borderline Detector Signal"
    else:
        verdict = "no_detected_anomaly"
        headline = "No Strong Anomaly Detected Within Analyzed Scope"

    return {
        "verdict": verdict,
        "headline": headline,
        "confidence_note": (
            "Displayed values are synthetic detector scores (not percentages of manipulated pixels). "
            "Regional scores are separated from global scores and should not be treated as calibrated authenticity probabilities."
        ),
        "what": findings,
        "why": supporting_evidence,
        "where": (
            "Compare the ViT patch attribution overlay, the multi-scale Regional Score Map (with bounding boxes), "
            "Facial Grad-CAM (when a face is present), and ELA/Noise forensic maps."
        ),
        "limitations": limitations,
        "inconclusive": inconclusive,
        "flags": flags,
        "summary_score": round(summary_score, 4) if summary_score is not None else None,
    }
