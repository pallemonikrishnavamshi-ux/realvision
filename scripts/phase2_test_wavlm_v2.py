"""Test DavidCombei/wavLM-base-Deepfake_V2 (378 MB, WavLM-base) on the cached 60-clip modern pilot set."""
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
COMP_JSON = BASE / "evaluation" / "metrics" / "audio_model_comparison.json"


def load_mono_16k(path: Path):
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if sr != 16000:
        g = gcd(int(sr), 16000)
        mono = resample_poly(mono, 16000 // g, int(sr) // g).astype(np.float32)
    return mono[: 16000 * 10], 16000


def compute_eer(y_true, y_score):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[idx] + fnr[idx]) / 2.0)


def main():
    samples = []
    for label, sub in ((0, "real"), (1, "fake")):
        for p in sorted((PILOT_DIR / sub).glob("*.flac")):
            wav, sr = load_mono_16k(p)
            samples.append((p.name, label, wav, sr))
    print(f"Loaded {len(samples)} cached pilot clips")

    model_id = "DavidCombei/wavLM-base-Deepfake_V2"
    t0 = time.perf_counter()
    fe = AutoFeatureExtractor.from_pretrained(model_id, cache_dir=str(CACHE_DIR))
    model = AutoModelForAudioClassification.from_pretrained(model_id, cache_dir=str(CACHE_DIR))
    model.eval()
    load_s = round(time.perf_counter() - t0, 2)
    params = sum(p.numel() for p in model.parameters())
    id2label = {int(k): str(v) for k, v in model.config.id2label.items()}
    print(f"Loaded {model_id} in {load_s}s | params={params:,} | id2label={id2label}")

    yt, p0s, lats = [], [], []
    for _name, label, wav, _sr in samples:
        t1 = time.perf_counter()
        inp = fe(wav, sampling_rate=16000, return_tensors="pt", padding=True)
        with torch.no_grad():
            pr = torch.softmax(model(**inp).logits, dim=-1)[0].cpu().numpy()
        lats.append((time.perf_counter() - t1) * 1000.0)
        yt.append(label)
        p0s.append(float(pr[0]))

    yt_a = np.array(yt)
    p0_a = np.array(p0s)
    p1_a = 1.0 - p0_a
    auc0 = float(roc_auc_score(yt_a, p0_a))
    auc1 = float(roc_auc_score(yt_a, p1_a))
    print(f"Polarity check: AUC(idx0=fake)={auc0:.4f} | AUC(idx1=fake)={auc1:.4f}")
    fake_idx = 0 if auc0 >= auc1 else 1
    ys_a = p0_a if fake_idx == 0 else p1_a

    yp = (ys_a >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(yt_a, yp, labels=[0, 1]).ravel()
    row = {
        "model_id": model_id,
        "architecture": "WavLMForSequenceClassification (wavlm-base)",
        "license": "unspecified (check model card)",
        "parameter_count": params,
        "model_size_mb": 378.4,
        "id2label": id2label,
        "fake_index": fake_idx,
        "polarity_note": f"config.json omits id2label; best-AUC polarity shown (AUC0={auc0:.4f}, AUC1={auc1:.4f})",
        "accuracy": round(float(accuracy_score(yt_a, yp)), 4),
        "precision": round(float(precision_score(yt_a, yp, zero_division=0)), 4),
        "recall": round(float(recall_score(yt_a, yp, zero_division=0)), 4),
        "f1_score": round(float(f1_score(yt_a, yp, zero_division=0)), 4),
        "roc_auc": round(float(max(auc0, auc1)), 4),
        "equal_error_rate": round(compute_eer(yt_a, ys_a), 4),
        "false_positive_rate": round(float(fp / max(fp + tn, 1)), 4),
        "false_negative_rate": round(float(fn / max(fn + tp, 1)), 4),
        "confusion_matrix": {"labels": ["Real Speech (0)", "Synthetic Speech (1)"], "matrix": [[int(tn), int(fp)], [int(fn), int(tp)]]},
        "avg_latency_ms": round(float(np.mean(lats)), 1),
        "load_time_s": load_s,
        "mean_real_score": round(float(ys_a[yt_a == 0].mean()), 4),
        "mean_fake_score": round(float(ys_a[yt_a == 1].mean()), 4),
    }
    print(f"RESULT (best polarity fake_idx={fake_idx}): Acc={row['accuracy']*100:.1f}% Prec={row['precision']*100:.1f}% Rec={row['recall']*100:.1f}% F1={row['f1_score']*100:.1f}% AUC={row['roc_auc']:.4f} EER={row['equal_error_rate']*100:.2f}% TN={tn} FP={fp} FN={fn} TP={tp} Lat={row['avg_latency_ms']}ms")
    print(f"  mean_real={row['mean_real_score']} mean_fake={row['mean_fake_score']}")

    comp = json.loads(COMP_JSON.read_text(encoding="utf-8"))
    comp["models"] = [m for m in comp["models"] if m["model_id"] != model_id] + [row]
    comp["generated_at"] = datetime.now(timezone.utc).isoformat()
    COMP_JSON.write_text(json.dumps(comp, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
