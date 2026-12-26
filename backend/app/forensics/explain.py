"""Deterministic, evidence-grounded explanation builder."""

from typing import Any, Dict, List, Optional


def build_image_explanation(
    ai_result: Optional[Dict[str, Any]],
    deepfake_result: Optional[Dict[str, Any]],
    ela_stats: Optional[Dict[str, Any]],
    fft_stats: Optional[Dict[str, Any]],
    exif_stats: Optional[Dict[str, Any]],
    noise_stats: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Produces a structured, transparent explanation strictly grounded in actual
    model outputs and forensic measurements. Never invents evidence.
    """
    findings: List[str] = []
    supporting_evidence: List[str] = []
    limitations: List[str] = [
        "AI detector scores reflect statistical similarity to training distributions and do NOT conclusively prove authenticity or manipulation.",
        "Heatmap visualizations highlight regions that influenced the model's prediction; they do not independently prove image editing or splicing.",
        "Heavy compression, resizing, screenshots, and unseen generative models can increase false positives or false negatives.",
    ]

    flags = []
    inconclusive = False
    summary_confidence: Optional[float] = None

    if ai_result and ai_result.get("status") == "completed":
        pred = ai_result.get("prediction")
        conf = float(ai_result.get("confidence", 0.0))
        fake_prob = float(ai_result.get("result_data", {}).get("fake_probability", 0.0))
        summary_confidence = fake_prob
        if pred == "potential_ai_generated":
            flags.append("potential_ai_generated")
            findings.append(
                f"AI-generated image detector ({ai_result['model_name']}) flagged this image as potentially AI-generated "
                f"(synthetic score: {fake_prob * 100:.1f}%, threshold: {ai_result['threshold']:.2f})."
            )
            supporting_evidence.append(
                f"CommunityForensics ViT-Small produced a sigmoid synthetic score of {fake_prob:.4f}."
            )
        elif pred == "inconclusive":
            inconclusive = True
            findings.append(
                f"AI-generated image detector returned an inconclusive score ({fake_prob * 100:.1f}%), "
                f"close to the decision threshold ({ai_result['threshold']:.2f})."
            )
        else:
            findings.append(
                f"AI-generated image detector found no strong synthetic anomaly "
                f"(authentic score: {(1.0 - fake_prob) * 100:.1f}%, synthetic score: {fake_prob * 100:.1f}%)."
            )
    elif ai_result and ai_result.get("status") in ("unavailable", "failed"):
        limitations.append(
            f"AI-generated image detector was unavailable during this run: {ai_result.get('result_data', {}).get('error', 'unknown error')}."
        )

    if deepfake_result:
        st = deepfake_result.get("status")
        if st == "completed":
            pred = deepfake_result.get("prediction")
            fake_prob = float(deepfake_result.get("result_data", {}).get("fake_probability", 0.0))
            face_count = deepfake_result.get("result_data", {}).get("faces_detected", 1)
            if pred == "potential_facial_manipulation":
                flags.append("potential_facial_manipulation")
                findings.append(
                    f"Facial deepfake detector ({deepfake_result['model_name']}) flagged the primary detected face "
                    f"as potentially manipulated (score: {fake_prob * 100:.1f}%, {face_count} face(s) detected)."
                )
                supporting_evidence.append(
                    f"EfficientNet-B4 facial detector scored the cropped face at {fake_prob:.4f} (threshold: {deepfake_result['threshold']:.2f})."
                )
                if summary_confidence is None or fake_prob > summary_confidence:
                    summary_confidence = fake_prob
            elif pred == "inconclusive":
                inconclusive = True
                findings.append(
                    f"Facial deepfake detector returned an inconclusive score ({fake_prob * 100:.1f}%) on the detected face."
                )
            else:
                findings.append(
                    f"Facial deepfake detector found no strong manipulation signal on the primary detected face "
                    f"(authentic score: {(1.0 - fake_prob) * 100:.1f}%)."
                )
        elif st == "not_applicable":
            findings.append(
                "Facial deepfake detection was marked Not Applicable because no human face was detected."
            )
        elif st in ("unavailable", "failed"):
            limitations.append(
                f"Facial deepfake detector was unavailable during this run: {deepfake_result.get('result_data', {}).get('error', 'unknown error')}."
            )

    # Traditional forensic cues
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

    if fft_stats:
        if fft_stats.get("outer_band_peak_zscore", 0) > 3.8:
            supporting_evidence.append(
                f"2D FFT detected outer-band spectral peaks (z-score {fft_stats['outer_band_peak_zscore']:.2f}), "
                "which may reflect resampling, compression grids, or synthetic upsampling."
            )

    if exif_stats:
        tools = exif_stats.get("matched_editing_software") or []
        if tools:
            supporting_evidence.append(
                f"EXIF software tag references editing/generative software: {', '.join(tools)}."
            )
        elif not exif_stats.get("exif_present"):
            supporting_evidence.append(
                "EXIF metadata is absent (neutral finding — common after social media re-encoding or screenshots)."
            )
        elif exif_stats.get("has_camera_info"):
            cam = f"{exif_stats.get('camera_make') or ''} {exif_stats.get('camera_model') or ''}".strip()
            supporting_evidence.append(
                f"EXIF metadata lists camera '{cam}' (note: EXIF headers can be copied or edited)."
            )

    if noise_stats and noise_stats.get("outlier_block_ratio", 0) > 0.12:
        supporting_evidence.append(
            f"Noise-residual map indicates elevated regional variance ({noise_stats['outlier_block_ratio'] * 100:.1f}% outlier blocks; note depth-of-field blur can also trigger this)."
        )

    # Note explicitly that no dedicated neural splicing/forgery classifier is currently loaded
    limitations.append(
        "General splicing/copy-move forgery analysis uses traditional forensic cues (ELA, 2D FFT, Laplacian noise consistency) "
        "rather than a dedicated trained pixel-level splicing neural network."
    )

    if "potential_ai_generated" in flags and "potential_facial_manipulation" in flags:
        verdict = "potential_ai_and_face_manipulation"
        headline = "Potential AI-Generated & Facial Manipulation Signals Detected"
    elif "potential_ai_generated" in flags:
        verdict = "potential_ai_generated"
        headline = "Potential AI-Generated Image"
    elif "potential_facial_manipulation" in flags:
        verdict = "potential_facial_manipulation"
        headline = "Potential Facial Manipulation Detected"
    elif inconclusive:
        verdict = "inconclusive"
        headline = "Inconclusive — Borderline Model Score"
    else:
        verdict = "no_detected_anomaly"
        headline = "No Strong Anomaly Detected"

    return {
        "verdict": verdict,
        "headline": headline,
        "confidence_note": (
            "Displayed scores are raw model probabilities (sigmoid/softmax) from individual specialized detectors—"
            "they are not averaged across unrelated models and should not be interpreted as guaranteed authenticity probabilities."
        ),
        "what": findings,
        "why": supporting_evidence,
        "where": (
            "Inspect the heatmap overlay tab (ViT gradient-weighted patch attribution for AI-generated detection "
            "and convolutional Grad-CAM for facial deepfake detection) alongside the ELA and noise-residual maps."
        ),
        "limitations": limitations,
        "inconclusive": inconclusive,
        "flags": flags,
        "summary_score": round(summary_confidence, 4) if summary_confidence is not None else None,
    }
