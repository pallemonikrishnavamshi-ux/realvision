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

    # 2. Localized regional & person-region evidence (with secondary CF cross-verification)
    regional_flagged = False
    regional_inconclusive = False
    if regional_stats and regional_stats.get("enabled"):
        n_tiles = regional_stats.get("tiles_analyzed", 0)
        n_persons = regional_stats.get("persons_located", 0)
        n_flag = regional_stats.get("flagged_region_count", 0)
        n_corr = regional_stats.get("corroborated_region_count", 0)
        n_uncorr = regional_stats.get("uncorroborated_region_count", 0)
        verifier_used = bool(regional_stats.get("secondary_verifier_used"))
        max_cf = regional_stats.get("max_secondary_cf_score")
        peak_score = regional_stats.get("max_region_score")
        peak_label = regional_stats.get("max_region_label")
        peak_bbox = regional_stats.get("max_region_bbox")
        spread = float(regional_stats.get("score_spread", 0.0))
        r_thr = float(regional_stats.get("threshold", 0.50))

        trad_ela_elev = bool(ela_stats and ela_stats.get("outlier_block_ratio", 0) > 0.08 and ela_stats.get("block_cv", 0) > 0.75)
        trad_noise_elev = bool(noise_stats and noise_stats.get("outlier_block_ratio", 0) > 0.12)
        trad_elev = trad_ela_elev or trad_noise_elev

        if verifier_used:
            # Corroborated evidence rule: primary SMOGY crop flag confirmed by high-precision CF ViT-Small
            # (or standalone CF >= 0.65 on any crop, since CF achieved 0.0% FPR in benchmark).
            if n_corr >= 1 or (max_cf is not None and max_cf >= 0.65):
                regional_flagged = True
                flags.append("potential_localized_manipulation")
                findings.append(
                    f"Regional multi-scale scan ({n_tiles} tiles, {n_persons} person box(es)) detected corroborated localized "
                    f"anomaly ({n_corr} corroborated region(s); primary peak '{peak_label}' {peak_score * 100:.1f}%, "
                    f"secondary CommunityForensics peak {(max_cf or 0.0) * 100:.1f}%)."
                )
                supporting_evidence.append(
                    f"Two independent detectors corroborated elevated regional signal (spread {spread * 100:.1f} pp)."
                )
                if summary_score is None or (peak_score is not None and peak_score > summary_score):
                    summary_score = max(float(peak_score or 0.0), float(max_cf or 0.0))
            elif n_uncorr >= 1:
                # SMOGY alone spiked on crops while global is calm — check CF & traditional forensics
                if (max_cf is not None and max_cf >= 0.20) or trad_elev:
                    regional_inconclusive = True
                    inconclusive = True
                    findings.append(
                        f"Regional scan showed uncorroborated disagreement: primary detector flagged {n_uncorr} crop(s) "
                        f"(peak {peak_score * 100:.1f}%), secondary CommunityForensics peaked at {(max_cf or 0.0) * 100:.1f}% "
                        f"with {'elevated' if trad_elev else 'consistent'} traditional cues."
                    )
                else:
                    # High-certainty uncorroborated crop artifact (e.g., low-light / dark / tight real-photo tiles)
                    findings.append(
                        f"Primary regional crop scan raised {n_uncorr} uncorroborated spike(s) (peak {peak_score * 100:.1f}%), "
                        f"but independent CommunityForensics ViT-Small ({(max_cf or 0.0) * 100:.1f}% max) and traditional "
                        "ELA/FFT/Noise cues did not corroborate manipulation."
                    )
                    limitations.append(
                        "Full-image synthetic classifiers can produce false spikes on cropped night/low-light/patterned regions; "
                        "secondary cross-model verification suppressed this uncorroborated crop artifact."
                    )
                supporting_evidence.append(
                    f"Regional cross-verification: {n_flag} primary flag(s), 0 corroborated by CF ViT-Small "
                    f"(max CF {(max_cf or 0.0) * 100:.1f}%)."
                )
            else:
                supporting_evidence.append(
                    f"Regional scan across {n_tiles} overlapping tiles ({n_persons} person box(es)) found no elevated localized regions."
                )
        else:
            # Legacy single-model fallback (only when CF secondary verifier is disabled)
            strong_regional = (n_flag >= 2) and trad_elev
            if strong_regional and peak_score is not None:
                regional_flagged = True
                flags.append("potential_localized_manipulation")
                findings.append(
                    f"Regional multi-scale scan ({n_tiles} tiles, {n_persons} person box(es)) flagged "
                    f"{n_flag} elevated region(s) alongside elevated ELA/noise cues; peak '{peak_label}' scored {peak_score * 100:.1f}%."
                )
            elif n_flag >= 1:
                regional_inconclusive = True
                inconclusive = True
                findings.append(
                    f"Regional scan showed {n_flag} unverified crop spike(s) (peak {(peak_score or 0.0) * 100:.1f}%) without secondary verifier confirmation."
                )
            else:
                supporting_evidence.append(
                    f"Regional scan across {n_tiles} overlapping tiles ({n_persons} person box(es)) found no elevated regions."
                )

        for p in regional_stats.get("persons") or []:
            cf_note = (
                f", secondary CF {p['upper_body_secondary_cf_score'] * 100:.1f}%"
                if p.get("upper_body_secondary_cf_score") is not None
                else ""
            )
            supporting_evidence.append(
                f"Person #{p['person_index']} located (locator conf {p['locator_confidence'] * 100:.0f}%): "
                f"full-body score {p['person_score'] * 100:.1f}%, upper-body score {p['upper_body_score'] * 100:.1f}%{cf_note}."
            )

    # 3. Facial deepfake detector (YuNet 5-landmark + face quality assessment)
    if deepfake_result:
        st = deepfake_result.get("status")
        rd = deepfake_result.get("result_data", {}) or {}
        rej_n = int(rd.get("rejected_faces", 0) or 0)
        if st == "completed":
            pred = deepfake_result.get("prediction")
            fake_prob = float(rd.get("fake_probability", 0.0))
            face_count = rd.get("faces_detected", 1)
            detector = rd.get("face_detector", "opencv_yunet_2023mar")
            fq = rd.get("primary_face_quality") or {}
            q_label = fq.get("quality_status", "valid")
            rej_note = f", {rej_n} rejected as low-quality/profile" if rej_n else ""
            if pred == "potential_facial_manipulation":
                if q_label == "low_quality":
                    # Small/low-res/borderline-pose face upscaled heavily for EfficientNet-B4 (380x380)
                    # must NOT alone trigger a high-certainty facial manipulation verdict.
                    inconclusive = True
                    findings.append(
                        f"Facial deepfake detector scored a low-quality face crop at {fake_prob * 100:.1f}% "
                        f"(detector: {detector}, {face_count} usable face(s){rej_note}). "
                        "Because small/low-sharpness/angled faces are heavily upscaled for EfficientNet-B4, "
                        "this result is treated as inconclusive rather than confirmed facial manipulation."
                    )
                    supporting_evidence.append(
                        f"Face quality gate downgraded facial score {fake_prob:.4f} to inconclusive: "
                        + "; ".join(fq.get("reasons") or ["borderline crop quality"])
                    )
                else:
                    flags.append("potential_facial_manipulation")
                    findings.append(
                        f"Facial deepfake detector ({deepfake_result['model_name']}) flagged the primary detected face "
                        f"(score: {fake_prob * 100:.1f}%, quality: {q_label}, {face_count} usable face(s){rej_note}, detector: {detector})."
                    )
                    supporting_evidence.append(
                        f"EfficientNet-B4 facial detector scored the quality-verified face crop at {fake_prob:.4f} (threshold: {deepfake_result['threshold']:.2f})."
                    )
                    if summary_score is None or fake_prob > summary_score:
                        summary_score = fake_prob
            elif pred == "inconclusive":
                inconclusive = True
                findings.append(
                    f"Facial deepfake detector returned an inconclusive score ({fake_prob * 100:.1f}%, quality: {q_label}) on the detected face."
                )
            else:
                findings.append(
                    f"Facial deepfake detector found no face-swap anomaly on the primary usable face "
                    f"(deepfake score: {fake_prob * 100:.1f}%, quality: {q_label}, {face_count} usable face(s){rej_note}, detector: {detector})."
                )
        elif st == "not_applicable":
            if deepfake_result.get("prediction") == "insufficient_quality":
                findings.append(
                    f"Facial deepfake detection was skipped (Insufficient Quality): {rej_n} candidate face(s) failed "
                    "resolution, blur, or head-pose quality checks."
                )
            else:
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
    elif global_inconclusive or regional_inconclusive or inconclusive:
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
