"""TRUEPIXEL PDF Forensic Report Generator (ReportLab)."""

import io
from datetime import datetime, timezone
from typing import Any, List, Optional

from PIL import Image as PILImage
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

# Clean TruePixel editorial palette
INDIGO = colors.HexColor("#4F46E5")
SLATE_900 = colors.HexColor("#0F172A")
SLATE_600 = colors.HexColor("#475569")
SLATE_400 = colors.HexColor("#94A3B8")
SLATE_200 = colors.HexColor("#E2E8F0")
SLATE_50 = colors.HexColor("#F8FAFC")
GREEN = colors.HexColor("#15803D")
RED = colors.HexColor("#B91C1C")
PURPLE = colors.HexColor("#6D28D9")
AMBER = colors.HexColor("#B45309")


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
        # Re-encode as compact JPEG for clean PDF size
        buf = io.BytesIO()
        pil.thumbnail((900, 900), PILImage.Resampling.LANCZOS)
        pil.save(buf, format="JPEG", quality=85)
        buf.seek(0)
        return RLImage(buf, width=dw, height=dh)
    except Exception:
        return None


def _format_verdict(verdict: Optional[str]) -> str:
    mapping = {
        "no_detected_anomaly": "No Strong Anomaly Detected",
        "no_anomaly": "No Strong Anomaly Detected",
        "potential_ai_generated": "Potential AI-Generated Content",
        "potential_facial_manipulation": "Potential Facial Manipulation",
        "potential_ai_and_face_manipulation": "Potential AI-Generated & Facial Manipulation",
        "inconclusive": "Inconclusive",
        "not_applicable": "Not Applicable",
        "not_analyzed": "Not Analyzed",
    }
    return mapping.get(verdict or "", verdict or "Unknown")


def _format_ts(seconds: float) -> str:
    m = int(seconds // 60)
    s = seconds - m * 60
    return f"{m:02d}:{s:05.2f}"


def generate_forensic_pdf(session: AnalysisSession, report_code: str) -> bytes:
    """
    Generates a clean, publication-grade PDF forensic report strictly from
    persisted database results and stored evidence visualizations.
    """
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
        title=f"TRUEPIXEL Forensic Report — {session.title}",
        author="TRUEPIXEL / Team Null Pointer",
    )

    styles = getSampleStyleSheet()
    s_brand = ParagraphStyle(
        "Brand", parent=styles["Normal"], fontSize=18, leading=22, textColor=INDIGO, fontName="Helvetica-Bold"
    )
    s_sub = ParagraphStyle(
        "Sub", parent=styles["Normal"], fontSize=9, leading=12, textColor=SLATE_600
    )
    s_h2 = ParagraphStyle(
        "H2", parent=styles["Heading2"], fontSize=12, leading=16, textColor=SLATE_900, spaceBefore=12, spaceAfter=5
    )
    s_body = ParagraphStyle(
        "Body", parent=styles["Normal"], fontSize=9.2, leading=13, textColor=SLATE_900
    )
    s_muted = ParagraphStyle(
        "Muted", parent=styles["Normal"], fontSize=8.2, leading=11.5, textColor=SLATE_600
    )

    story: List[Any] = []

    # Header
    header_tbl = Table(
        [
            [
                Paragraph("TRUEPIXEL", s_brand),
                Paragraph(
                    f"<b>Report ID:</b> {report_code}<br/>"
                    f"<b>Generated:</b> {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}<br/>"
                    "<b>Team:</b> Null Pointer",
                    ParagraphStyle("HR", parent=s_muted, alignment=2),
                ),
            ]
        ],
        colWidths=[10.4 * cm, 7.0 * cm],
    )
    header_tbl.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story.append(header_tbl)
    story.append(Paragraph("Explainable AI for Image &amp; Video Authenticity Analysis — Detect. Localize. Explain. Verify.", s_sub))
    story.append(Spacer(1, 6))
    story.append(HRFlowable(width="100%", thickness=1, color=SLATE_200))
    story.append(Spacer(1, 8))

    # Session Metadata Table
    story.append(Paragraph("1. Analysis Summary", s_h2))
    conf_str = (
        f"{session.summary_confidence * 100:.1f}% (raw detector score — not certainty)"
        if session.summary_confidence is not None
        else "N/A"
    )
    meta_rows = [
        ["Session Title", session.title],
        ["Media Type", session.media_type.upper()],
        ["Original File", session.original_filename],
        ["File Size", f"{session.file_size_bytes / 1024:.1f} KB"],
        ["Analysis Date", session.created_at.strftime("%Y-%m-%d %H:%M:%S UTC")],
        ["Summary Finding", _format_verdict(session.summary_verdict)],
        ["Peak Synthetic Score", conf_str],
    ]
    if session.media_type == "video" and session.metadata_json:
        vm = session.metadata_json
        meta_rows.extend([
            ["Video Duration", f"{vm.get('duration_s', 'N/A')} s"],
            ["Resolution / Source FPS", f"{vm.get('width', '?')}×{vm.get('height', '?')} @ {vm.get('fps', '?')} fps"],
            ["Sampled Frames Analyzed", str(vm.get("analyzed_frames", "N/A"))],
            ["Sampling Rate", f"{vm.get('sample_fps', 'N/A')} frame(s)/sec"],
            ["Estimated Suspicious Duration", f"{vm.get('suspicious_duration_s', 0)} s"],
        ])

    mt = Table(meta_rows, colWidths=[5.6 * cm, 11.8 * cm])
    mt.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), SLATE_50),
                ("TEXTCOLOR", (0, 0), (0, -1), SLATE_600),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.6),
                ("GRID", (0, 0), (-1, -1), 0.5, SLATE_200),
                ("PADDING", (0, 0), (-1, -1), 5),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    story.append(mt)

    # Model Results
    story.append(Paragraph("2. Model Detections", s_h2))
    if session.results:
        res_rows = [["Task", "Model", "Status", "Prediction", "Score / Conf.", "Latency"]]
        for r in session.results:
            rd = r.result_data or {}
            score_val = rd.get("fake_probability")
            score_str = f"{score_val * 100:.1f}% fake" if score_val is not None else "—"
            lat_str = f"{r.inference_duration_ms:.0f} ms" if r.inference_duration_ms is not None else "—"
            res_rows.append(
                [
                    r.task.replace("_", " ").title(),
                    f"{r.model_name}\n({r.model_version})",
                    r.status.replace("_", " ").title(),
                    _format_verdict(r.prediction),
                    score_str,
                    lat_str,
                ]
            )
        rt = Table(res_rows, colWidths=[2.8 * cm, 4.4 * cm, 2.2 * cm, 3.8 * cm, 2.4 * cm, 1.8 * cm])
        rt.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), INDIGO),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 7.8),
                    ("GRID", (0, 0), (-1, -1), 0.5, SLATE_200),
                    ("PADDING", (0, 0), (-1, -1), 4.5),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]
            )
        )
        story.append(rt)
    else:
        story.append(Paragraph("No individual model results recorded.", s_muted))

    # Image Evidence Visualizations
    if session.media_type == "image":
        story.append(Paragraph("3. Visual &amp; Forensic Evidence", s_h2))
        orig_img = _safe_rl_image(session.media_storage_key, 8.2 * cm, 6.2 * cm)
        ev_by_type = {e.evidence_type: e for e in session.evidence_items}
        overlay_ev = ev_by_type.get("ai_heatmap_overlay") or ev_by_type.get("face_gradcam_overlay")
        overlay_img = _safe_rl_image(overlay_ev.visualization_key, 8.2 * cm, 6.2 * cm) if overlay_ev else None

        if orig_img or overlay_img:
            pair = Table(
                [
                    [
                        orig_img or Paragraph("Original unavailable", s_muted),
                        overlay_img or Paragraph("Heatmap overlay unavailable", s_muted),
                    ],
                    [
                        Paragraph("Original Image", ParagraphStyle("Cap", parent=s_muted, alignment=1)),
                        Paragraph("Model Influence Overlay (does not independently prove forgery)", ParagraphStyle("Cap2", parent=s_muted, alignment=1)),
                    ],
                ],
                colWidths=[8.7 * cm, 8.7 * cm],
            )
            pair.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
            story.append(pair)
            story.append(Spacer(1, 8))

        ela_ev = ev_by_type.get("ela")
        fft_ev = ev_by_type.get("fft")
        ela_img = _safe_rl_image(ela_ev.visualization_key, 8.2 * cm, 6.0 * cm) if ela_ev else None
        fft_img = _safe_rl_image(fft_ev.visualization_key, 8.2 * cm, 6.0 * cm) if fft_ev else None
        if ela_img or fft_img:
            pair2 = Table(
                [
                    [
                        ela_img or Paragraph("ELA unavailable", s_muted),
                        fft_img or Paragraph("FFT unavailable", s_muted),
                    ],
                    [
                        Paragraph("Error Level Analysis (JPEG Q=90)", ParagraphStyle("Cap3", parent=s_muted, alignment=1)),
                        Paragraph("2D FFT Log-Magnitude Spectrum", ParagraphStyle("Cap4", parent=s_muted, alignment=1)),
                    ],
                ],
                colWidths=[8.7 * cm, 8.7 * cm],
            )
            pair2.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
            story.append(pair2)
            story.append(Spacer(1, 8))

        # Detailed forensic evidence explanations
        for e in session.evidence_items:
            if e.evidence_type in ("ela", "fft", "exif", "noise_consistency"):
                story.append(Paragraph(f"<b>{e.label}:</b> {e.explanation}", s_muted))
                story.append(Spacer(1, 3))

    # Video Segments Table
    if session.media_type == "video":
        story.append(Paragraph("3. Temporal Intervals (Approximate — Based on Frame Sampling)", s_h2))
        if session.video_segments:
            seg_rows = [["Interval", "Category", "Frames", "Avg AI Score", "Avg Face Score", "Max Score"]]
            for seg in session.video_segments:
                seg_rows.append(
                    [
                        f"{_format_ts(seg.start_time_s)} – {_format_ts(seg.end_time_s)}",
                        _format_verdict(seg.category),
                        str(seg.frame_count),
                        f"{seg.avg_ai_score * 100:.1f}%" if seg.avg_ai_score is not None else "—",
                        f"{seg.avg_deepfake_score * 100:.1f}%" if seg.avg_deepfake_score is not None else "—",
                        f"{seg.max_score * 100:.1f}%" if seg.max_score is not None else "—",
                    ]
                )
            st = Table(seg_rows, colWidths=[3.4 * cm, 4.8 * cm, 1.6 * cm, 2.6 * cm, 2.6 * cm, 2.4 * cm])
            st.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), SLATE_900),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("FONTSIZE", (0, 0), (-1, -1), 8.0),
                        ("GRID", (0, 0), (-1, -1), 0.5, SLATE_200),
                        ("PADDING", (0, 0), (-1, -1), 4.5),
                    ]
                )
            )
            story.append(st)
            story.append(Spacer(1, 8))

            # Include up to 3 suspicious representative frame thumbnails
            susp = [s for s in session.video_segments if s.category in ("ai_generated", "facial_manipulation", "inconclusive") and s.representative_frame_key][:3]
            if susp:
                story.append(Paragraph("Representative Flagged Frames", ParagraphStyle("SubH", parent=s_body, fontName="Helvetica-Bold")))
                story.append(Spacer(1, 4))
                img_cells = []
                cap_cells = []
                for s in susp:
                    ri = _safe_rl_image(s.representative_frame_key, 5.4 * cm, 4.0 * cm)
                    img_cells.append(ri or Paragraph("N/A", s_muted))
                    cap_cells.append(
                        Paragraph(
                            f"t={_format_ts(s.representative_timestamp_s or s.start_time_s)} — {_format_verdict(s.category)}",
                            ParagraphStyle("FC", parent=s_muted, alignment=1),
                        )
                    )
                ft = Table([img_cells, cap_cells], colWidths=[5.8 * cm] * len(img_cells))
                ft.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
                story.append(ft)
        else:
            story.append(Paragraph("No video segments recorded.", s_muted))

    # Explanation & Limitations
    story.append(Paragraph("4. Evidence-Based Explanation &amp; Limitations", s_h2))
    exp = session.explanation_json or {}
    for key, heading in [("what", "What Was Detected"), ("why", "Supporting Evidence"), ("limitations", "Known Limitations & Disclaimers")]:
        items = exp.get(key) or []
        if items:
            story.append(Paragraph(f"<b>{heading}:</b>", s_body))
            for item in items:
                story.append(Paragraph(f"• {item}", s_muted))
            story.append(Spacer(1, 4))

    story.append(Spacer(1, 8))
    story.append(HRFlowable(width="100%", thickness=0.6, color=SLATE_200))
    story.append(
        Paragraph(
            "Disclaimer: TRUEPIXEL provides probabilistic, explainable AI-assisted forensic indicators. "
            "Results do NOT conclusively prove whether media is authentic or manipulated and should not be used "
            "as the sole basis for legal, journalistic, or disciplinary decisions. Generated by TRUEPIXEL — Team Null Pointer.",
            ParagraphStyle("Disc", parent=s_muted, fontSize=7.4, textColor=SLATE_400),
        )
    )

    doc.build(story)
    return buf.getvalue()
