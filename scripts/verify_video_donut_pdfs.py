import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.database.models import AnalysisSession  # noqa: E402
from app.database.session import SessionLocal  # noqa: E402
from app.reports.pdf_generator import compute_video_duration_breakdown, generate_forensic_pdf  # noqa: E402

db = SessionLocal()
videos = db.query(AnalysisSession).filter(AnalysisSession.media_type == "video").order_by(AnalysisSession.created_at.desc()).all()
print(f"Checking {len(videos)} stored video session(s):")
for s in videos:
    dur = float((s.metadata_json or {}).get("duration_s") or 0.0)
    buckets = compute_video_duration_breakdown(s.video_segments, dur)
    pdf = generate_forensic_pdf(s, f"TP-CHECK-{s.id[:6].upper()}")
    assert pdf.startswith(b"%PDF"), f"Invalid PDF for {s.original_filename}"
    pct_sum = round(sum(b["percentage"] for b in buckets), 1)
    assert pct_sum == 100.0, f"Sum != 100.0 ({pct_sum}) for {s.original_filename}"
    print(f"\n[PASS] {s.original_filename} (dur={dur:.2f}s, pdf={len(pdf):,} bytes, sum={pct_sum}%)")
    for b in buckets:
        print(f"   - {b['label']}: {b['percentage']:.1f}% ({b['duration_s']:.2f}s)")
db.close()
