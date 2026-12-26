"""Benchmark MIT-licensed AASIST-L (0.43 MB) on the cached 60-clip modern pilot set."""
import importlib.util
import json
import time
import urllib.request
from datetime import datetime, timezone
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve

BASE = Path(r"C:\Users\P Krishnavamshi\.gemini\antigravity\scratch\TRUEPIXEL")
CACHE_DIR = BASE / "backend" / "data" / "models_cache" / "aasist_l"
PILOT_DIR = BASE / "evaluation" / "audio_pilot"
COMP_JSON = BASE / "evaluation" / "metrics" / "audio_model_comparison.json"
REPO = "https://huggingface.co/SpeechAntiSpoofingBenchmarks/AASIST-L/resolve/main"

D_ARGS = {
    "architecture": "AASIST",
    "nb_samp": 64600,
    "first_conv": 128,
    "filts": [70, [1, 32], [32, 32], [32, 24], [24, 24]],
    "gat_dims": [24, 32],
    "pool_ratios": [0.4, 0.5, 0.7, 0.5],
    "temperatures": [2.0, 2.0, 100.0, 100.0],
}


def pad_fixed(x: np.ndarray, max_len: int = 64600) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if len(x) >= max_len:
        return x[:max_len]
    reps = max_len // max(len(x), 1) + 1
    return np.tile(x, reps)[:max_len].astype(np.float32)


def load_mono_16k(path: Path) -> np.ndarray:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if sr != 16000:
        g = gcd(int(sr), 16000)
        mono = resample_poly(mono, 16000 // g, int(sr) // g).astype(np.float32)
    return mono


def compute_eer(y_true, y_score) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[idx] + fnr[idx]) / 2.0)


def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for fn in ("_net.py", "AASIST-L.pth"):
        dst = CACHE_DIR / fn
        if not dst.exists():
            urllib.request.urlretrieve(f"{REPO}/{fn}", str(dst))
    spec = importlib.util.spec_from_file_location("aasist_net", str(CACHE_DIR / "_net.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    t0 = time.perf_counter()
    net = mod.Model(D_ARGS)
    state = torch.load(str(CACHE_DIR / "AASIST-L.pth"), map_location="cpu", weights_only=True)
    net.load_state_dict(state)
    net.eval()
    load_s = round(time.perf_counter() - t0, 2)
    params = sum(p.numel() for p in net.parameters())
    print(f"Loaded AASIST-L in {load_s}s | params={params:,} (0.43 MB)")

    samples = []
    for label, sub in ((0, "real"), (1, "fake")):
        for p in sorted((PILOT_DIR / sub).glob("*.flac")):
            samples.append((p.name, label, pad_fixed(load_mono_16k(p))))

    # Verify clovaai/aasist output polarity: index 0 = spoof, index 1 = bonafide
    yt, ys, lats = [], [], []
    for _name, label, wav in samples:
        t1 = time.perf_counter()
        with torch.no_grad():
            x = torch.from_numpy(wav).unsqueeze(0)
            _, out = net(x)
            probs = torch.softmax(out, dim=-1)[0].cpu().numpy()
        lats.append((time.perf_counter() - t1) * 1000.0)
        yt.append(label)
        ys.append(float(probs[0]))  # index 0 = spoof in clovaai/aasist

    yt_a, ys_a = np.array(yt), np.array(ys)
    # Also check both polarities honestly so label convention is 100% verified
    auc_idx0 = float(roc_auc_score(yt_a, ys_a))
    auc_idx1 = float(roc_auc_score(yt_a, 1.0 - ys_a))
    yp = (ys_a >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(yt_a, yp, labels=[0, 1]).ravel()
    row = {
        "model_id": "SpeechAntiSpoofingBenchmarks/AASIST-L",
        "architecture": "AASIST-L (Spectro-Temporal Graph Attention)",
        "license": "mit",
        "parameter_count": params,
        "model_size_mb": 0.43,
        "id2label": {"0": "spoof", "1": "bonafide"},
        "fake_index": 0,
        "accuracy": round(float(accuracy_score(yt_a, yp)), 4),
        "precision": round(float(precision_score(yt_a, yp, zero_division=0)), 4),
        "recall": round(float(recall_score(yt_a, yp, zero_division=0)), 4),
        "f1_score": round(float(f1_score(yt_a, yp, zero_division=0)), 4),
        "roc_auc": round(auc_idx0, 4),
        "equal_error_rate": round(compute_eer(yt_a, ys_a), 4),
        "false_positive_rate": round(float(fp / max(fp + tn, 1)), 4),
        "false_negative_rate": round(float(fn / max(fn + tp, 1)), 4),
        "confusion_matrix": {"labels": ["Real Speech (0)", "Synthetic Speech (1)"], "matrix": [[int(tn), int(fp)], [int(fn), int(tp)]]},
        "avg_latency_ms": round(float(np.mean(lats)), 1),
        "load_time_s": load_s,
        "mean_real_score": round(float(ys_a[yt_a == 0].mean()), 4),
        "mean_fake_score": round(float(ys_a[yt_a == 1].mean()), 4),
    }
    print(f"AASIST-L (idx0=spoof): Acc={row['accuracy']*100:.1f}% Prec={row['precision']*100:.1f}% Rec={row['recall']*100:.1f}% F1={row['f1_score']*100:.1f}% AUC0={auc_idx0:.4f} (AUC1={auc_idx1:.4f}) EER={row['equal_error_rate']*100:.2f}% TN={tn} FP={fp} FN={fn} TP={tp} Lat={row['avg_latency_ms']}ms")
    print(f"  mean_real={row['mean_real_score']} mean_fake={row['mean_fake_score']}")

    comp = json.loads(COMP_JSON.read_text(encoding="utf-8"))
    comp["models"] = [m for m in comp["models"] if m["model_id"] != row["model_id"]] + [row]
    comp["generated_at"] = datetime.now(timezone.utc).isoformat()
    COMP_JSON.write_text(json.dumps(comp, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
