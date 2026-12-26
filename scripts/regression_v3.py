"""
Final v3 Platt-Calibrated Regression Verification Script.
Tests exact original files (with SHA-256 hashes) through the actual production
`model_registry` + `build_image_explanation` code (zero hardcoding!).
"""

import hashlib
import io
import json
import sys
import time
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.forensics.ela import compute_ela  # noqa: E402
from app.forensics.exif import extract_exif  # noqa: E402
from app.forensics.explain import build_image_explanation  # noqa: E402
from app.forensics.fft import compute_fft  # noqa: E402
from app.forensics.noise import compute_noise_consistency  # noqa: E402
from app.ml.registry import model_registry  # noqa: E402

STORAGE = ROOT / "backend/data/storage"

CASES = [
    ("krishnabrid.jpeg", STORAGE / "83f7158906974ba59212927048043307/6b1ad96368e64124bea08a0f1e24bfe1/9a300942d388473e9e17a38252847e26.jpeg"),
    ("checking.png", STORAGE / "83f7158906974ba59212927048043307/724702b8c15344298f3fedb660c74268/3ad66360091c42a687fb64811ac7b2a1.png"),
    ("test_2.jpeg", STORAGE / "83f7158906974ba59212927048043307/0c3e113fe16743e09bb525710259659e/8d911d4531fc4fa6bc5a2a3d95a6cd13.jpeg"),
]


def main() -> None:
    out = {}
    for name, path in CASES:
        if not path.exists():
            print(f"[SKIP] {name}: file no longer present in local storage ({path})")
            out[name] = {"status": "file_not_present"}
            continue
        raw_b = path.read_bytes()
        sha = hashlib.sha256(raw_b).hexdigest()
        raw_img = Image.open(io.BytesIO(raw_b))
        exif_s, _ = extract_exif(raw_img, len(raw_b))
        img = ImageOps.exif_transpose(raw_img).convert("RGB")

        t0 = time.perf_counter()
        ai_res, _, _ = model_registry.predict_ai_generated(img, with_heatmap=True, use_aspect_crops=False)
        _, reg_s = model_registry.run_regional_and_person_analysis(img)
        df_res, _, _ = model_registry.predict_facial_deepfake(img, with_heatmap=True)
        _, ela_s, _ = compute_ela(img)
        _, fft_s, _ = compute_fft(img)
        _, noise_s, _ = compute_noise_consistency(img)
        expl = build_image_explanation(ai_res, df_res, ela_s, fft_s, exif_s, noise_s, reg_s)
        dt = time.perf_counter() - t0

        rd = ai_res["result_data"]
        print(f"\n=== {name} (sha256={sha[:16]}..., {img.size}, {dt:.2f}s) ===")
        print(f"  Global: {ai_res['prediction']} | cal_ens={rd['fake_probability']*100:.2f}% (thr={ai_res['threshold']}) | raw CF={rd['cf_fake_probability']*100:.2f}% (cal {rd['cf_calibrated_probability']*100:.2f}%) | raw dima={rd['dima806_fake_probability']*100:.2f}% (cal {rd['dima806_calibrated_probability']*100:.2f}%) | high_disagree={rd['high_disagreement']} (gap={rd['disagreement_gap']*100:.1f}pp)")
        print(f"  Regional: tiles={reg_s['tiles_analyzed']} persons={reg_s['persons_located']} flagged={reg_s['flagged_region_count']} peak={reg_s['max_region_label']} ({reg_s['max_region_score']*100:.2f}%)")
        print(f"  Face: status={df_res['status']} faces={df_res['result_data'].get('faces_detected')} pred={df_res['prediction']} fake_prob={df_res['result_data'].get('fake_probability')}")
        print(f"  FINAL VERDICT: {expl['verdict']} | {expl['headline']}")
        out[name] = {
            "sha256": sha,
            "dimensions": list(img.size),
            "elapsed_s": round(dt, 2),
            "global": ai_res,
            "regional_summary": {k: reg_s[k] for k in ("tiles_analyzed", "persons_located", "flagged_region_count", "max_region_label", "max_region_score")},
            "face": df_res,
            "verdict": expl["verdict"],
            "headline": expl["headline"],
        }

    out_p = ROOT / "evaluation/metrics/regression_v3_cases.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_p}")


if __name__ == "__main__":
    main()
