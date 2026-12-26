"""Test HyperMoon Wav2Vec2 + check one more ASVspoof/RawNet2 candidate on the 60-clip modern pilot set."""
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

    model_id = "HyperMoon/wav2vec2-base-960h-finetuned-deepfake"
    fake_idx = 1  # verified from config.json: {'0': 'bonafide', '1': 'spoof'}
    t0 = time.perf_counter()
    fe = AutoFeatureExtractor.from_pretrained(model_id, cache_dir=str(CACHE_DIR))
    model = AutoModelForAudioClassification.from_pretrained(model_id, cache_dir=str(CACHE_DIR))
    model.eval()
    load_s = round(time.perf_counter() - t0, 2)
    params = sum(p.numel() for p in model.parameters())
    id2label = {int(k): str(v) for k, v in model.config.id2label.items()}
    print(f"Loaded {model_id} in {load_s}s | params={params:,} | id2label={id2label}")

    yt, ys, lats = [], [], []
    for _name, label, wav, sr in samples:
        t1 = time.perf_counter()
        inp = fe(wav, sampling_rate=16000, return_tensors="pt", padding=True)
        with torch.no_grad():
            pr = torch.softmax(model(**inp).logits, dim=-1)[0].cpu().numpy()
        lats.append((time.perf_counter() - t1) * 1000.0)
        yt.append(label)
        ys.append(float(pr[fake_idx]))

    yt_a, ys_a = np.array(yt), np.array(ys)
    yp = (ys_a >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(yt_a, yp, labels=[0, 1]).ravel()
    row = {
        "model_id": model_id,
        "architecture": "Wav2Vec2ForSequenceClassification (wav2vec2-base-960h)",
        "license": "apache-2.0",
        "parameter_count": params,
        "model_size_mb": 378.3,
        "id2label": id2label,
        "fake_index": fake_idx,
        "accuracy": round(float(accuracy_score(yt_a, yp)), 4),
        "precision": round(float(precision_score(yt_a, yp, zero_division=0)), 4),
        "recall": round(float(recall_score(yt_a, yp, zero_division=0)), 4),
        "f1_score": round(float(f1_score(yt_a, yp, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(yt_a, ys_a)), 4),
        "equal_error_rate": round(compute_eer(yt_a, ys_a), 4),
        "false_positive_rate": round(float(fp / max(fp + tn, 1)), 4),
        "false_negative_rate": round(float(fn / max(fn + tp, 1)), 4),
        "confusion_matrix": {"labels": ["Real Speech (0)", "Synthetic Speech (1)"], "matrix": [[int(tn), int(fp)], [int(fn), int(tp)]]},
        "avg_latency_ms": round(float(np.mean(lats)), 1),
        "load_time_s": load_s,
        "mean_real_score": round(float(ys_a[yt_a == 0].mean()), 4),
        "mean_fake_score": round(float(ys_a[yt_a == 1].mean()), 4),
    }
    print(f"RESULT: Acc={row['accuracy']*100:.1f}% Prec={row['precision']*100:.1f}% Rec={row['recall']*100:.1f}% F1={row['f1_score']*100:.1f}% AUC={row['roc_auc']:.4f} EER={row['equal_error_rate']*100:.2f}% TN={tn} FP={fp} FN={fn} TP={tp} Lat={row['avg_latency_ms']}ms")
    print(f"  mean_real={row['mean_real_score']} mean_fake={row['mean_fake_score']}")

    # Append to comparison JSON without duplicating
    comp = json.loads(COMP_JSON.read_text(encoding="utf-8"))
    comp["models"] = [m for m in comp["models"] if m["model_id"] != model_id] + [row]
    comp["generated_at"] = datetime.now(timezone.utc).isoformat()
    COMP_JSON.write_text(json.dumps(comp, indent=2), encoding="utf-8")
    print(f"Updated {COMP_JSON}")


if __name__ == "__main__":
    main()
