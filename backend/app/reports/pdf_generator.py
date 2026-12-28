"""REALVISION 2.0 PDF Forensic Report Generator (ReportLab) — MediaDNA Intelligence Engine."""

import io
from datetime import datetime, timezone
from typing import Any, List, Optional

from PIL import Image as PILImage
from reportlab.graphics.charts.piecharts import Pie
from reportlab.graphics.shapes import Circle, Drawing, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from app.database.models import AnalysisSession
from app.services.storage import storage_service

INDIGO = colors.HexColor("#4F46E5")
SLATE_900 = colors.HexColor("#0F172A")
SLATE_600 = colors.HexColor("#475569")
SLATE_400 = colors.HexColor("#94A3B8")
SLATE_200 = colors.HexColor("#E2E8F0")
SLATE_50 = colors.HexColor("#F8FAFC")


def _safe_rl_image(storage_key: Optional[str], max_w: float, max_h: float) -> Optional[RLImage]:
    if not storage_key:
        return None
    raw = storage_service.read_bytes(storage_key)
    if not raw:
        return None
    try:
        pil = PILImage.open(io.BytesIO(raw)).convert("RGB")
        w, h = pil.size
        ratio = min(max_w / max(w, 1), max_h / max(h, 1))
        dw, dh = max(1.0, w * ratio), max(1.0, h * ratio)
        buf = io.BytesIO()
        pil.thumbnail((960, 960), PILImage.Resampling.LANCZOS)
        pil.save(buf, format="JPEG", quality=85)
        buf.seek(0)
        return RLImage(buf, width=dw, height=dh)
    except Exception:
        return None


def _format_verdict(verdict: Optional[str]) -> str:
    mapping = {
        "no_detected_anomaly": "No Strong Anomaly Detected Within Scope",
        "no_anomaly": "No Strong Anomaly Detected (Sampled)",
        "no_anomaly_detected": "No Strong Anomaly Detected",
        "potential_ai_generated": "Potential AI-Generated Content",
        "potential_localized_manipulation": "Potential Localized Manipulation",
        "potential_facial_manipulation": "Potential Facial Manipulation",
        "potential_ai_and_face_manipulation": "Potential AI & Facial Manipulation",
        "ai_generated": "Potential AI-Generated",
        "facial_manipulation": "Potential Facial Manipulation",
        "inconclusive": "Inconclusive",
        "insufficient_speech": "Insufficient Speech or Unsupported Audio",
        "not_applicable": "Not Applicable",
        "not_analyzed": "Not Analyzed",
    }
    return mapping.get(verdict or "", (verdict or "Unknown").replace("_", " ").title())


def _format_ts(seconds: float) -> str:
    m = int(seconds // 60)
    s = seconds - m * 60
    return f"{m:02d}:{s:05.2f}"


def compute_video_duration_breakdown(segments: List[Any], total_duration_s: float) -> List[dict]:
    """
    Computes exact non-overlapping duration percentages across 4 categories
    summing to 100.0% of total video duration. Works for historical reports too.
    """
    safe_total = total_duration_s if total_duration_s > 0 else max((float(s.end_time_s) for s in segments), default=0.0)
    durations = {"ai_generated": 0.0, "no_anomaly": 0.0, "inconclusive": 0.0, "unanalyzed": 0.0}

    cursor = 0.0
    for seg in sorted(segments, key=lambda x: float(x.start_time_s)):
        start = max(cursor, max(0.0, float(seg.start_time_s)))
        end = min(safe_total, float(seg.end_time_s)) if safe_total > 0 else float(seg.end_time_s)
        if end <= start:
            continue
        cursor = end
        length = end - start
        if seg.category in ("ai_generated", "facial_manipulation"):
            durations["ai_generated"] += length
        elif seg.category == "no_anomaly":
            durations["no_anomaly"] += length
        elif seg.category == "inconclusive":
            durations["inconclusive"] += length
        else:
            durations["unanalyzed"] += length

    covered = sum(durations.values())
    if safe_total > covered:
        durations["unanalyzed"] += safe_total - covered

    denom = safe_total if safe_total > 0 else 1.0
    rounded = {k: round((v / denom) * 100.0, 1) for k, v in durations.items()}
    diff = round(100.0 - sum(rounded.values()), 1)
    if safe_total > 0 and abs(diff) > 0:
        largest = max(durations, key=lambda k: durations[k])
        rounded[largest] = max(0.0, round(rounded[largest] + diff, 1))

    has_face = any(s.category == "facial_manipulation" for s in segments)
    return [
        {
            "key": "ai_generated",
            "label": "Potential AI-generated / manipulated content" if has_face else "Potential AI-generated content",
            "color": colors.HexColor("#EF4444"),
            "hex": "#EF4444",
            "duration_s": round(durations["ai_generated"], 2),
            "percentage": rounded["ai_generated"] if safe_total > 0 else 0.0,
        },
        {
            "key": "no_anomaly",
            "label": "No strong anomaly detected",
            "color": colors.HexColor("#10B981"),
            "hex": "#10B981",
            "duration_s": round(durations["no_anomaly"], 2),
            "percentage": rounded["no_anomaly"] if safe_total > 0 else 0.0,
        },
        {
            "key": "inconclusive",
            "label": "Inconclusive content",
            "color": colors.HexColor("#EAB308"),
            "hex": "#EAB308",
            "duration_s": round(durations["inconclusive"], 2),
            "percentage": rounded["inconclusive"] if safe_total > 0 else 0.0,
        },
        {
            "key": "unanalyzed",
            "label": "Unanalyzed content",
            "color": colors.HexColor("#94A3B8"),
            "hex": "#94A3B8",
            "duration_s": round(durations["unanalyzed"], 2),
            "percentage": rounded["unanalyzed"] if safe_total > 0 else 0.0,
        },
    ]


def _build_donut_drawing(buckets: List[dict]) -> Drawing:
    d = Drawing(120, 110)
    non_zero = [b for b in buckets if b["percentage"] > 0]
    if non_zero:
        pie = Pie()
        pie.x = 12
        pie.y = 7
        pie.width = 96
        pie.height = 96
        pie.data = [b["percentage"] for b in non_zero]
        pie.labels = None
        pie.sideLabels = 0
        pie.startAngle = 90
        pie.direction = "clockwise"
        pie.slices.strokeWidth = 0.5
        pie.slices.strokeColor = colors.white
        for i, b in enumerate(non_zero):
            pie.slices[i].fillColor = b["color"]
        d.add(pie)
    else:
        d.add(Circle(60, 55, 48, fillColor=SLATE_200, strokeColor=colors.white, strokeWidth=0.5))

    # Inner white circle turns Pie into Donut
    d.add(Circle(60, 55, 29, fillColor=colors.white, strokeColor=None))
    flagged = next((b["percentage"] for b in buckets if b["key"] == "ai_generated"), 0.0)
    d.add(String(60, 56, f"{flagged:.1f}%", fontName="Helvetica-Bold", fontSize=11, fillColor=SLATE_900, textAnchor="middle"))
    d.add(String(60, 44, "Est. flagged", fontName="Helvetica", fontSize=6.5, fillColor=SLATE_600, textAnchor="middle"))
    return d


def generate_forensic_pdf(session: AnalysisSession, report_code: str) -> bytes:
    """Generates a clean, non-overlapping PDF forensic report from persisted DB results."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=1.6 * cm,
        rightMargin=1.6 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.6 * cm,
        title=f"REALVISION Forensic Report — {session.title}",
        author="REALVISION 3.1 / Krishna Vamshi",
    )

    styles = getSampleStyleSheet()
    s_brand = ParagraphStyle("Brand", parent=styles["Normal"], fontSize=18, leading=22, textColor=INDIGO, fontName="Helvetica-Bold")
    s_sub = ParagraphStyle("Sub", parent=styles["Normal"], fontSize=8.8, leading=12, textColor=SLATE_600)
    s_h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=11.5, leading=15, textColor=SLATE_900, spaceBefore=12, spaceAfter=5)
    s_body = ParagraphStyle("Body", parent=styles["Normal"], fontSize=8.8, leading=12.5, textColor=SLATE_900)
    s_muted = ParagraphStyle("Muted", parent=styles["Normal"], fontSize=7.8, leading=11, textColor=SLATE_600)
    s_cell = ParagraphStyle("Cell", parent=styles["Normal"], fontSize=7.6, leading=10, textColor=SLATE_900)
    s_hdr = ParagraphStyle("Hdr", parent=styles["Normal"], fontSize=7.6, leading=10, textColor=colors.white, fontName="Helvetica-Bold")

    story: List[Any] = []

    # Header
    header_tbl = Table(
        [[
            Paragraph("REALVISION", s_brand),
            Paragraph(
                f"<b>Report ID:</b> {report_code}<br/>"
                f"<b>Generated:</b> {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}<br/>"
                "<b>Developer:</b> Krishna Vamshi (Individual Project)",
                ParagraphStyle("HR", parent=s_muted, alignment=2),
            ),
        ]],
        colWidths=[10.6 * cm, 7.2 * cm],
    )
    header_tbl.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story.append(header_tbl)
    story.append(Paragraph("Explainable Multimodal AI for Digital Media Authenticity · MediaDNA Engine — Detect · Localize · Explain · Verify", s_sub))
    story.append(Spacer(1, 5))
    story.append(HRFlowable(width="100%", thickness=1, color=SLATE_200))
    story.append(Spacer(1, 6))

    # 1. Summary Table
    story.append(Paragraph("1. Analysis Summary", s_h2))
    md = session.metadata_json or {}
    eng_mode = str(md.get("analysis_mode") or "legacy / standard").title()
    is_legacy_img = (
        session.media_type == "image"
        and not md.get("pixel_dna_version")
        and any(e.evidence_type == "regional_score_map" and not (e.measurements or {}).get("secondary_verifier_used") for e in (session.evidence_items or []))
    )
    if is_legacy_img:
        story.append(
            Paragraph(
                "<b>Historical Analysis Notice:</b> This PDF renders a saved pre-v3.0 analysis revision "
                "(no secondary regional cross-verifier or YuNet face quality gate was active when it ran). "
                "Re-downloading a PDF does NOT re-run AI inference — click <b>Re-analyze</b> in REALVISION for fresh REALVISION 3.1 results.",
                ParagraphStyle("Warn", parent=s_body, textColor=colors.HexColor("#92400E"), backColor=colors.HexColor("#FEF3C7"), borderPadding=5),
            )
        )
        story.append(Spacer(1, 5))

    # Separate global AI score from peak crop score — NEVER present a raw crop spike as global confidence
    ai_r = next((r for r in (session.results or []) if r.task == "ai_generated"), None)
    df_r = next((r for r in (session.results or []) if r.task == "facial_deepfake"), None)
    global_ai_val = (ai_r.result_data or {}).get("fake_probability") if (ai_r and ai_r.status == "completed") else None
    global_ai_str = f"{global_ai_val * 100:.1f}% (global full-frame detector score)" if global_ai_val is not None else "N/A"
    face_val = (df_r.result_data or {}).get("fake_probability") if (df_r and df_r.status == "completed") else None
    face_str = f"{face_val * 100:.1f}% ({_format_verdict(df_r.prediction)})" if face_val is not None else (_format_verdict(df_r.prediction) if df_r else "N/A")

    conf_str = (
        f"{session.summary_confidence * 100:.1f}% (reference score — NOT percentage manipulated or certainty)"
        if session.summary_confidence is not None
        else "N/A"
    )
    meta_rows = [
        ["Analysis ID", session.id],
        ["Session Title", session.title],
        ["Report / Engine Version", f"REALVISION 3.1 · Mode: {eng_mode} · Decision: {md.get('decision_engine_version', 'legacy pre-v3.1')}"],
        ["Revision", f"Revision {max(1, getattr(session, 'revision_number', 1) or 1)}" + (f" (parent: {session.parent_analysis_id[:8]}…)" if getattr(session, "parent_analysis_id", None) else " (original)")],
        ["Media Type", session.media_type.upper()],
        ["Original File", session.original_filename],
        ["File Size", f"{session.file_size_bytes / 1024:.1f} KB"],
        ["Analysis Date", session.created_at.strftime("%Y-%m-%d %H:%M:%S UTC")],
        ["Summary Finding", _format_verdict(session.summary_verdict)],
        ["Global AI Score", global_ai_str],
        ["Facial Deepfake Score", face_str],
        ["Reference Summary Score", conf_str],
        ["Dedicated Pixel Localization", "Unavailable / Pending GPU (TruFor/CAT-Net not installed; crop maps are screening only)"],
    ]
    if session.metadata_json and session.metadata_json.get("sha256"):
        meta_rows.append(["SHA-256 Fingerprint", str(session.metadata_json["sha256"])])
    if session.media_type == "video" and session.metadata_json:
        vm = session.metadata_json
        meta_rows.extend([
            ["Video Duration / Resolution", f"{vm.get('duration_s', 'N/A')} s · {vm.get('width', '?')}×{vm.get('height', '?')} @ {vm.get('fps', '?')} fps"],
            ["Sampling Rate / Crops", f"{vm.get('sample_fps', 'N/A')} fps · Aspect-preserving crops: {'Yes' if vm.get('aspect_crops_enabled') else 'No'}"],
            ["Analyzed / Flagged Frames", f"{vm.get('analyzed_frames', 'N/A')} analyzed · {vm.get('flagged_frames', 'N/A')} flagged · {vm.get('inconclusive_frames', 0)} inconclusive"],
            ["Detected Scenes", str(vm.get("scene_count", "N/A"))],
            ["Avg / Peak AI Score", f"{vm['avg_ai_score'] * 100:.1f}% / {vm['peak_ai_score'] * 100:.1f}%" if vm.get("avg_ai_score") is not None else "N/A"],
            ["Est. Duration Breakdown", f"Flagged: {vm.get('suspicious_duration_s', 0)}s · Inconclusive: {vm.get('inconclusive_duration_s', 0)}s · No Anomaly: {vm.get('no_anomaly_duration_s', 'N/A')}s"],
        ])
    elif session.media_type == "audio" and session.metadata_json:
        am = session.metadata_json
        vad = am.get("speech_activity") or {}
        meta_rows.extend([
            ["Audio Duration / Format", f"{am.get('duration_s', 'N/A')} s · {am.get('format', 'AUDIO')} ({am.get('decoder', 'auto')})"],
            ["Sample Rate / Channels", f"{am.get('original_sample_rate', '?')} Hz → {am.get('analysis_sample_rate', 16000)} Hz mono ({am.get('original_channels', 1)} ch orig)"],
            ["Active Speech Ratio / RMS", f"{vad.get('active_frame_ratio', 0) * 100:.1f}% active · RMS {vad.get('rms', 0):.5f}" if vad else "N/A"],
            ["Segments Analyzed", str(am.get("segments_analyzed", "N/A"))],
            ["Avg / Peak Speech Score", f"{am['avg_audio_score'] * 100:.1f}% / {am['peak_audio_score'] * 100:.1f}%" if am.get("avg_audio_score") is not None else "N/A"],
        ])

    wrapped_meta = [[Paragraph(f"<b>{k}</b>", s_cell), Paragraph(str(v), s_cell)] for k, v in meta_rows]
    mt = Table(wrapped_meta, colWidths=[5.4 * cm, 12.4 * cm])
    mt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), SLATE_50),
        ("GRID", (0, 0), (-1, -1), 0.5, SLATE_200),
        ("PADDING", (0, 0), (-1, -1), 4.5),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(mt)

    # 2. Model Results (wrapped + repeatRows)
    story.append(Paragraph("2. Model Detections", s_h2))
    if session.results:
        res_rows = [[
            Paragraph("Task", s_hdr),
            Paragraph("Model & Version", s_hdr),
            Paragraph("Status", s_hdr),
            Paragraph("Finding", s_hdr),
            Paragraph("Detector Score", s_hdr),
            Paragraph("Thr.", s_hdr),
            Paragraph("Latency", s_hdr),
        ]]
        for r in session.results:
            rd = r.result_data or {}
            score_val = rd.get("fake_probability") if rd.get("fake_probability") is not None else rd.get("max_fake_probability")
            score_str = f"{score_val * 100:.1f}%" if score_val is not None else "—"
            if rd.get("cf_fake_probability") is not None and rd.get("dima806_fake_probability") is not None:
                score_str += f"<br/>(CF {rd['cf_fake_probability']*100:.1f}% / d8 {rd['dima806_fake_probability']*100:.1f}%)"
            lat_str = f"{r.inference_duration_ms:.0f} ms" if r.inference_duration_ms is not None else "—"
            thr_str = f"{r.threshold:.2f}" if r.threshold is not None else "—"
            res_rows.append([
                Paragraph(r.task.replace("_", " ").title(), s_cell),
                Paragraph(f"{r.model_name}<br/><font color='#64748B'>{r.model_version}</font>", s_cell),
                Paragraph(r.status.replace("_", " ").title(), s_cell),
                Paragraph(_format_verdict(r.prediction), s_cell),
                Paragraph(score_str, s_cell),
                Paragraph(thr_str, s_cell),
                Paragraph(lat_str, s_cell),
            ])
        rt = Table(res_rows, colWidths=[2.3 * cm, 4.1 * cm, 1.9 * cm, 3.6 * cm, 2.9 * cm, 1.2 * cm, 1.8 * cm], repeatRows=1)
        rt.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), INDIGO),
            ("GRID", (0, 0), (-1, -1), 0.5, SLATE_200),
            ("PADDING", (0, 0), (-1, -1), 4),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]))
        story.append(rt)

    # 3. Image Visual & Regional Evidence
    if session.media_type == "image":
        story.append(Paragraph("3. Visual, Regional &amp; Forensic Evidence", s_h2))
        ev_by_type = {e.evidence_type: e for e in session.evidence_items}
        orig_img = _safe_rl_image(session.media_storage_key, 8.2 * cm, 6.0 * cm)
        overlay_ev = ev_by_type.get("regional_score_map") or ev_by_type.get("ai_heatmap_overlay") or ev_by_type.get("face_gradcam_overlay")
        overlay_img = _safe_rl_image(overlay_ev.visualization_key, 8.2 * cm, 6.0 * cm) if overlay_ev else None
        overlay_cap = (
            "Regional Synthetic Detector Score Map (tiles + person boxes)"
            if ev_by_type.get("regional_score_map")
            else "Model Influence Overlay (does not independently prove forgery)"
        )

        if orig_img or overlay_img:
            pair = Table(
                [
                    [orig_img or Paragraph("Original unavailable", s_muted), overlay_img or Paragraph("Overlay unavailable", s_muted)],
                    [Paragraph("Original Image", ParagraphStyle("C1", parent=s_muted, alignment=1)), Paragraph(overlay_cap, ParagraphStyle("C2", parent=s_muted, alignment=1))],
                ],
                colWidths=[8.9 * cm, 8.9 * cm],
            )
            pair.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
            story.append(pair)
            story.append(Spacer(1, 6))

        # Regional / Person coordinates table
        reg_ev = ev_by_type.get("regional_score_map")
        if reg_ev and reg_ev.measurements and reg_ev.measurements.get("regions"):
            story.append(Paragraph("<b>Regional &amp; Person-Region Detector Scores</b>", s_body))
            story.append(Spacer(1, 3))
            r_rows = [[
                Paragraph("Region", s_hdr),
                Paragraph("Type", s_hdr),
                Paragraph("BBox [x1,y1,x2,y2]", s_hdr),
                Paragraph("Detector Score", s_hdr),
                Paragraph("Breakdown", s_hdr),
            ]]
            for reg in reg_ev.measurements["regions"]:
                if reg.get("dima806_score") is not None:
                    bd = f"CF {reg['cf_score']*100:.1f}% / d8 {reg['dima806_score']*100:.1f}%"
                else:
                    bd = f"Active model ({reg['cf_score']*100:.1f}%)"
                r_rows.append([
                    Paragraph(str(reg["label"]), s_cell),
                    Paragraph(str(reg["kind"]).replace("_", " "), s_cell),
                    Paragraph(str(reg["bbox"]), s_cell),
                    Paragraph(f"{reg['score']*100:.1f}%", s_cell),
                    Paragraph(bd, s_cell),
                ])
            rgt = Table(r_rows, colWidths=[3.2 * cm, 3.0 * cm, 4.4 * cm, 3.2 * cm, 4.0 * cm], repeatRows=1)
            rgt.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), SLATE_900),
                ("GRID", (0, 0), (-1, -1), 0.5, SLATE_200),
                ("PADDING", (0, 0), (-1, -1), 3.5),
            ]))
            story.append(rgt)
            story.append(Spacer(1, 6))

        ela_ev = ev_by_type.get("ela")
        fft_ev = ev_by_type.get("fft")
        ela_img = _safe_rl_image(ela_ev.visualization_key, 8.2 * cm, 5.8 * cm) if ela_ev else None
        fft_img = _safe_rl_image(fft_ev.visualization_key, 8.2 * cm, 5.8 * cm) if fft_ev else None
        if ela_img or fft_img:
            pair2 = Table(
                [
                    [ela_img or Paragraph("ELA unavailable", s_muted), fft_img or Paragraph("FFT unavailable", s_muted)],
                    [Paragraph("Error Level Analysis (JPEG Q=90)", ParagraphStyle("C3", parent=s_muted, alignment=1)), Paragraph("2D FFT Log-Magnitude Spectrum", ParagraphStyle("C4", parent=s_muted, alignment=1))],
                ],
                colWidths=[8.9 * cm, 8.9 * cm],
            )
            pair2.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
            story.append(pair2)
            story.append(Spacer(1, 6))

        for e in session.evidence_items:
            if e.evidence_type in ("ela", "fft", "exif", "noise_consistency"):
                story.append(Paragraph(f"<b>{e.label}:</b> {e.explanation}", s_muted))
                story.append(Spacer(1, 2.5))

    # 3. Audio Waveform, Spectrogram & Segment Timeline
    if session.media_type == "audio":
        story.append(Paragraph("3. Audio Forensic Visualizations &amp; Segment Timeline", s_h2))
        ev_by_type = {e.evidence_type: e for e in session.evidence_items}
        wf_ev = ev_by_type.get("audio_waveform")
        sp_ev = ev_by_type.get("audio_spectrogram")
        wf_img = _safe_rl_image(wf_ev.visualization_key, 17.6 * cm, 4.2 * cm) if wf_ev else None
        sp_img = _safe_rl_image(sp_ev.visualization_key, 17.6 * cm, 4.6 * cm) if sp_ev else None
        if wf_img:
            story.append(wf_img)
            story.append(Paragraph("Mono 16 kHz Time-Domain Waveform (visual context only)", ParagraphStyle("Awf", parent=s_muted, alignment=1)))
            story.append(Spacer(1, 5))
        if sp_img:
            story.append(sp_img)
            story.append(Paragraph("Log-Magnitude STFT Spectrogram (visual context only)", ParagraphStyle("Asp", parent=s_muted, alignment=1)))
            story.append(Spacer(1, 6))
        if session.video_segments:
            total_dur = float((session.metadata_json or {}).get("duration_s") or 0.0)
            buckets = compute_video_duration_breakdown(session.video_segments, total_dur)
            donut = _build_donut_drawing(buckets)
            bd_rows = [[Paragraph("Category", s_hdr), Paragraph("Duration", s_hdr), Paragraph("Percentage", s_hdr)]]
            for b in buckets:
                lbl = b["label"].replace("AI-generated content", "synthetic speech").replace("No strong anomaly detected", "No strong speech anomaly")
                bd_rows.append([
                    Paragraph(f"<font color='{b['hex']}'>■</font> {lbl}", s_cell),
                    Paragraph(f"{b['duration_s']:.2f} s", s_cell),
                    Paragraph(f"<b>{b['percentage']:.1f}%</b>", s_cell),
                ])
            bdt = Table(bd_rows, colWidths=[8.0 * cm, 2.5 * cm, 2.5 * cm])
            bdt.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), SLATE_900),
                ("GRID", (0, 0), (-1, -1), 0.5, SLATE_200),
                ("PADDING", (0, 0), (-1, -1), 4),
            ]))
            combo = Table([[donut, bdt]], colWidths=[4.8 * cm, 13.0 * cm])
            combo.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (0, 0), (0, 0), "CENTER")]))
            story.append(combo)
            story.append(Spacer(1, 6))

            seg_rows = [[Paragraph("Interval", s_hdr), Paragraph("Category", s_hdr), Paragraph("Synthetic Score", s_hdr), Paragraph("Notes", s_hdr)]]
            for seg in session.video_segments:
                sc_str = f"{seg.max_score * 100:.1f}%" if seg.max_score is not None else "Skipped"
                seg_rows.append([
                    Paragraph(f"{_format_ts(seg.start_time_s)} – {_format_ts(seg.end_time_s)}", s_cell),
                    Paragraph(_format_verdict(seg.category), s_cell),
                    Paragraph(sc_str, s_cell),
                    Paragraph(str(seg.notes or ""), s_cell),
                ])
            stbl = Table(seg_rows, colWidths=[3.8 * cm, 4.4 * cm, 2.8 * cm, 6.8 * cm], repeatRows=1)
            stbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), SLATE_900),
                ("GRID", (0, 0), (-1, -1), 0.5, SLATE_200),
                ("PADDING", (0, 0), (-1, -1), 3.5),
            ]))
            story.append(stbl)

    # 3. Video Segments Table + Donut Percentage Breakdown (repeatRows=1 + wrapped)
    if session.media_type == "video":
        story.append(Paragraph("3. Estimated Content Breakdown &amp; Temporal Intervals", s_h2))
        if session.video_segments:
            total_dur = float((session.metadata_json or {}).get("duration_s") or 0.0)
            buckets = compute_video_duration_breakdown(session.video_segments, total_dur)
            donut = _build_donut_drawing(buckets)

            bd_rows = [[
                Paragraph("Category", s_hdr),
                Paragraph("Duration", s_hdr),
                Paragraph("Percentage", s_hdr),
            ]]
            for b in buckets:
                bd_rows.append([
                    Paragraph(f"<font color='{b['hex']}'>■</font> {b['label']}", s_cell),
                    Paragraph(f"{b['duration_s']:.2f} s", s_cell),
                    Paragraph(f"<b>{b['percentage']:.1f}%</b>", s_cell),
                ])
            bd_rows.append([
                Paragraph("<b>Total Video Duration</b>", s_cell),
                Paragraph(f"<b>{(total_dur if total_dur > 0 else sum(b['duration_s'] for b in buckets)):.2f} s</b>", s_cell),
                Paragraph("<b>100.0%</b>", s_cell),
            ])
            bdt = Table(bd_rows, colWidths=[8.0 * cm, 2.5 * cm, 2.5 * cm])
            bdt.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), SLATE_900),
                ("BACKGROUND", (0, -1), (-1, -1), SLATE_50),
                ("GRID", (0, 0), (-1, -1), 0.5, SLATE_200),
                ("PADDING", (0, 0), (-1, -1), 4),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]))
            combo = Table([[donut, bdt]], colWidths=[4.8 * cm, 13.0 * cm])
            combo.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (0, 0), (0, 0), "CENTER")]))
            story.append(combo)
            story.append(Paragraph(
                "Note: Percentages are estimated strictly from non-overlapping sampled-frame intervals divided by total video duration. "
                "They do NOT represent model confidence scores or definitive proof of authenticity.",
                ParagraphStyle("BdNote", parent=s_muted, fontSize=7.1, spaceBefore=3, spaceAfter=7),
            ))

            seg_rows = [[
                Paragraph("Interval", s_hdr),
                Paragraph("Category", s_hdr),
                Paragraph("Frames", s_hdr),
                Paragraph("Avg AI Score", s_hdr),
                Paragraph("Avg Face Score", s_hdr),
                Paragraph("Peak Score", s_hdr),
            ]]
            for seg in session.video_segments:
                seg_rows.append([
                    Paragraph(f"{_format_ts(seg.start_time_s)} – {_format_ts(seg.end_time_s)}", s_cell),
                    Paragraph(_format_verdict(seg.category), s_cell),
                    Paragraph(str(seg.frame_count), s_cell),
                    Paragraph(f"{seg.avg_ai_score * 100:.1f}%" if seg.avg_ai_score is not None else "—", s_cell),
                    Paragraph(f"{seg.avg_deepfake_score * 100:.1f}%" if seg.avg_deepfake_score is not None else "—", s_cell),
                    Paragraph(f"{seg.max_score * 100:.1f}%" if seg.max_score is not None else "—", s_cell),
                ])
            st = Table(seg_rows, colWidths=[3.4 * cm, 5.2 * cm, 1.5 * cm, 2.6 * cm, 2.6 * cm, 2.5 * cm], repeatRows=1)
            st.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), SLATE_900),
                ("GRID", (0, 0), (-1, -1), 0.5, SLATE_200),
                ("PADDING", (0, 0), (-1, -1), 4),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]))
            story.append(st)
            story.append(Spacer(1, 8))

            susp = [s for s in session.video_segments if s.category in ("ai_generated", "facial_manipulation", "inconclusive") and s.representative_frame_key][:3]
            if susp:
                story.append(Paragraph("<b>Representative Flagged Frames</b>", s_body))
                story.append(Spacer(1, 4))
                img_cells = [_safe_rl_image(s.representative_frame_key, 5.5 * cm, 4.0 * cm) or Paragraph("N/A", s_muted) for s in susp]
                cap_cells = [Paragraph(f"t={_format_ts(s.representative_timestamp_s or s.start_time_s)} — {_format_verdict(s.category)}", ParagraphStyle("FC", parent=s_muted, alignment=1)) for s in susp]
                ft = Table([img_cells, cap_cells], colWidths=[5.9 * cm] * len(img_cells))
                ft.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
                story.append(ft)

        # Embedded Audio (AudioDNA) & SyncDNA section for combined video/audio reports
        emb = (session.metadata_json or {}).get("embedded_audio")
        if isinstance(emb, dict):
            story.append(Spacer(1, 8))
            story.append(Paragraph("<b>Embedded Audio Track (AudioDNA) &amp; SyncDNA</b>", s_body))
            story.append(Spacer(1, 3))
            story.append(Paragraph(
                f"Status: <b>{str(emb.get('status', 'unknown')).replace('_', ' ')}</b>"
                + (f" · Stream: {emb.get('stream_id')} ({emb.get('stream_info', '')})" if emb.get("stream_id") else "")
                + (f" · Mean synthetic speech score: {emb['avg_audio_score'] * 100:.1f}%" if isinstance(emb.get("avg_audio_score"), (int, float)) else "")
                + (f" · {emb.get('reason')}" if emb.get("reason") else ""),
                s_muted,
            ))
            ev_by_type = {e.evidence_type: e for e in session.evidence_items}
            wf_ev = ev_by_type.get("audio_waveform")
            sp_ev = ev_by_type.get("audio_spectrogram")
            wf_img = _safe_rl_image(wf_ev.visualization_key, 8.6 * cm, 3.0 * cm) if wf_ev else None
            sp_img = _safe_rl_image(sp_ev.visualization_key, 8.6 * cm, 3.0 * cm) if sp_ev else None
            if wf_img or sp_img:
                apair = Table(
                    [
                        [wf_img or Paragraph("Waveform N/A", s_muted), sp_img or Paragraph("Spectrogram N/A", s_muted)],
                        [Paragraph("Extracted Audio Waveform", ParagraphStyle("AWF", parent=s_muted, alignment=1)), Paragraph("Extracted Audio Spectrogram", ParagraphStyle("ASP", parent=s_muted, alignment=1))],
                    ],
                    colWidths=[8.9 * cm, 8.9 * cm],
                )
                apair.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
                story.append(Spacer(1, 4))
                story.append(apair)
            asegs = emb.get("segments") or []
            if asegs:
                arows = [[Paragraph("Audio Interval", s_hdr), Paragraph("Category", s_hdr), Paragraph("Synthetic Score", s_hdr), Paragraph("Notes", s_hdr)]]
                for aseg in asegs:
                    sc = f"{aseg['max_score'] * 100:.1f}%" if isinstance(aseg.get("max_score"), (int, float)) else "Skipped"
                    arows.append([
                        Paragraph(f"{_format_ts(float(aseg.get('start_time_s', 0)))} – {_format_ts(float(aseg.get('end_time_s', 0)))}", s_cell),
                        Paragraph(_format_verdict(aseg.get("category")), s_cell),
                        Paragraph(sc, s_cell),
                        Paragraph(str(aseg.get("notes") or ""), s_cell),
                    ])
                atbl = Table(arows, colWidths=[3.8 * cm, 4.4 * cm, 2.8 * cm, 6.8 * cm], repeatRows=1)
                atbl.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), SLATE_900),
                    ("GRID", (0, 0), (-1, -1), 0.5, SLATE_200),
                    ("PADDING", (0, 0), (-1, -1), 3.5),
                ]))
                story.append(Spacer(1, 4))
                story.append(atbl)
            sync = (session.metadata_json or {}).get("sync_dna")
            if isinstance(sync, dict):
                story.append(Spacer(1, 3))
                story.append(Paragraph(f"<b>SyncDNA (Audio-Visual Consistency):</b> {sync.get('status', 'unavailable').title()} — {sync.get('reason', '')}", s_muted))

    # 4. Explanations & Disclaimers
    story.append(Paragraph("4. Evidence-Based Explanation &amp; Limitations", s_h2))
    exp = session.explanation_json or {}
    for key, heading in [("what", "What Was Detected"), ("why", "Supporting Evidence"), ("limitations", "Known Limitations & Disclaimers")]:
        items = exp.get(key) or []
        if items:
            story.append(Paragraph(f"<b>{heading}:</b>", s_body))
            for item in items:
                story.append(Paragraph(f"• {item}", s_muted))
            story.append(Spacer(1, 3.5))

    story.append(Spacer(1, 6))
    story.append(HRFlowable(width="100%", thickness=0.6, color=SLATE_200))
    story.append(
        Paragraph(
            "Disclaimer: REALVISION 3.1 (MediaDNA) provides probabilistic AI-assisted forensic indicators. Synthetic detector scores "
            "do NOT represent the percentage of manipulated pixels, video duration, or audio duration, and do NOT conclusively prove "
            "authenticity or forgery. Generated by REALVISION 3.1 — Developed by Krishna Vamshi (Individual Project).",
            ParagraphStyle("Disc", parent=s_muted, fontSize=7.2, textColor=SLATE_400),
        )
    )
    doc.build(story)
    return buf.getvalue()
