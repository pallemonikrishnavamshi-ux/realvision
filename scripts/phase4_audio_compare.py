"""Compare lightweight pretrained audio deepfake detectors on the cached 60-clip pilot set."""
import json
import time
from datetime import datetime, timezone
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

BASE = Path(r"C:\Users\P Krishnavamshi\.gemini\antigravity\scratch\TRUEPIXEL")
CACHE_DIR = BASE / "backend" / "data" / "models_cache"
PILOT_DIR = BASE / "evaluation" / "audio_pilot"
OUT_JSON = BASE / "evaluation" / "metrics" / "audio_model_comparison.json"

CANDIDATES = [
    ("MattyB95/AST-ASVspoof2019-Synthetic-Voice-Detection", 1, "mit", "ASTForAudioClassification", 344.8),
    ("Hemgg/Deepfake-audio-detection", 0, "apache-2.0", "Wav2Vec2ForSequenceClassification", 378.3),
]


def load_mono_16k(path: Path):
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if sr != 16000:
        g = gcd(int(sr), 16000)
        mono = resample_poly(mono, 16000 // g, int(sr) // g).astype(np.float32)
    return mono[: 16000 * 10], 16000


def compute_eer(y_true, y_score):
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[idx] + fnr[idx]) / 2.0), float(thresholds[idx])


def main():
    samples = []
    for label, sub in ((0, "real"), (1, "fake")):
        for p in sorted((PILOT_DIR / sub).glob("*.flac")):
            wav, sr = load_mono_16k(p)
            samples.append((p.name, label, wav, sr))
    print(f"Loaded {len(samples)} cached pilot clips (30 real, 30 fake)")

    # Include previously measured MelodyMachine result for full table
    prev_path = BASE / "evaluation" / "metrics" / "audio_pilot_evaluation.json"
    prev = json.loads(prev_path.read_text(encoding="utf-8")) if prev_path.exists() else None
    results = []
    if prev:
        results.append({
            k: prev[k]
            for k in (
                "model_id", "architecture", "license", "parameter_count", "model_size_mb",
                "id2label", "fake_index", "accuracy", "precision", "recall", "f1_score",
                "roc_auc", "equal_error_rate", "false_positive_rate", "false_negative_rate",
                "confusion_matrix", "avg_latency_ms", "load_time_s",
            )
            if k in prev
        })

    for model_id, fake_idx, lic, arch, size_mb in CANDIDATES:
        print(f"\n--- Evaluating {model_id} ---")
        t0 = time.perf_counter()
        fe = AutoFeatureExtractor.from_pretrained(model_id, cache_dir=str(CACHE_DIR))
        model = AutoModelForAudioClassification.from_pretrained(model_id, cache_dir=str(CACHE_DIR))
        model.eval()
        load_s = round(time.perf_counter() - t0, 2)
        params = sum(p.numel() for p in model.parameters())
        id2label = {int(k): str(v) for k, v in model.config.id2label.items()}
        target_sr = int(getattr(fe, "sampling_rate", 16000))
        print(f"Loaded in {load_s}s | params={params:,} | id2label={id2label} | fake_idx={fake_idx} | sr={target_sr}")

        y_true, y_score, lats = [], [], []
        for _name, label, wav, sr in samples:
            t1 = time.perf_counter()
            inputs = fe(wav, sampling_rate=target_sr, return_tensors="pt", padding=True)
            with torch.no_grad():
                logits = model(**inputs).logits
                probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
            lats.append((time.perf_counter() - t1) * 1000.0)
            y_true.append(label)
            y_score.append(float(probs[fake_idx]))

        yt = np.array(y_true)
        ys = np.array(y_score)
        yp = (ys >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        eer, _ = compute_eer(yt, ys)
        row = {
            "model_id": model_id,
            "architecture": arch,
            "license": lic,
            "parameter_count": params,
            "model_size_mb": size_mb,
            "id2label": id2label,
            "fake_index": fake_idx,
            "accuracy": round(float(accuracy_score(yt, yp)), 4),
            "precision": round(float(precision_score(yt, yp, zero_division=0)), 4),
            "recall": round(float(recall_score(yt, yp, zero_division=0)), 4),
            "f1_score": round(float(f1_score(yt, yp, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(yt, ys)), 4),
            "equal_error_rate": round(eer, 4),
            "false_positive_rate": round(float(fp / max(fp + tn, 1)), 4),
            "false_negative_rate": round(float(fn / max(fn + tp, 1)), 4),
            "confusion_matrix": {"labels": ["Real Speech (0)", "Synthetic Speech (1)"], "matrix": [[int(tn), int(fp)], [int(fn), int(tp)]]},
            "avg_latency_ms": round(float(np.mean(lats)), 1),
            "load_time_s": load_s,
            "mean_real_score": round(float(ys[yt == 0].mean()), 4),
            "mean_fake_score": round(float(ys[yt == 1].mean()), 4),
        }
        results.append(row)
        print(f"Acc={row['accuracy']*100:.1f}% | Prec={row['precision']*100:.1f}% | Rec={row['recall']*100:.1f}% | F1={row['f1_score']*100:.1f}% | AUC={row['roc_auc']:.4f} | EER={row['equal_error_rate']*100:.2f}% | TN={tn} FP={fp} FN={fn} TP={tp} | Lat={row['avg_latency_ms']}ms")
        print(f"  Mean score: real={row['mean_real_score']}, fake={row['mean_fake_score']}")
        del model, fe

    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "garystafford/deepfake-audio-detection (CC-BY-4.0, 30 real + 30 fake)",
        "models": results,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved comparison to {OUT_JSON}")


if __name__ == "__main__":
    main()
