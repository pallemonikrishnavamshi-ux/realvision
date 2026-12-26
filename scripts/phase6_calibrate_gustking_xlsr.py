"""Phase 6: Expanded 120-clip (60 val / 60 held-out test, prefix-grouped) calibration
for Gustking/wav2vec2-large-xlsr-deepfake-audio-classification + format/edge tests.
"""
import json
import subprocess
import time
import urllib.request
from datetime import datetime, timezone
from math import gcd
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

BASE = Path(r"C:\Users\P Krishnavamshi\.gemini\antigravity\scratch\TRUEPIXEL")
CACHE_DIR = BASE / "backend" / "data" / "models_cache"
PILOT_DIR = BASE / "evaluation" / "audio_pilot"
OUT_JSON = BASE / "evaluation" / "metrics" / "gustking_xlsr_calibration.json"
MODEL_ID = "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification"
DATASET_ID = "garystafford/deepfake-audio-detection"


def prefix_group(fname: str) -> str:
    parts = Path(fname).stem.split("_")
    return "_".join(parts[:2]) if len(parts) >= 2 else parts[0]


def fetch_group_disjoint_120():
    meta = json.loads(urllib.request.urlopen(f"https://huggingface.co/api/datasets/{DATASET_ID}", timeout=20).read())
    siblings = [s["rfilename"] for s in meta.get("siblings", [])]
    real_files = sorted(f for f in siblings if f.startswith("real/") and f.endswith(".flac"))
    fake_files = sorted(f for f in siblings if f.startswith("fake/") and f.endswith(".flac"))

    def pick_grouped(files, target=60):
        groups = {}
        for f in files:
            groups.setdefault(prefix_group(f), []).append(f)
        # Round-robin across unique speaker/generator prefix groups
        keys = sorted(groups.keys())
        # Assign odd groups to val, even groups to test -> ZERO group overlap!
        val_keys, test_keys = keys[::2], keys[1::2]
        def take(ks, k_target):
            out = []
            i = 0
            while len(out) < k_target and any(groups[k] for k in ks):
                gk = ks[i % len(ks)]
                if groups[gk]:
                    out.append(groups[gk].pop(0))
                i += 1
            return out
        return take(val_keys, target // 2), take(test_keys, target // 2)

    r_val, r_test = pick_grouped(real_files, 60)
    f_val, f_test = pick_grouped(fake_files, 60)

    def ensure(split, label, flist):
        d = PILOT_DIR / "calib" / split / ("real" if label == 0 else "fake")
        d.mkdir(parents=True, exist_ok=True)
        out = []
        for rf in flist:
            dst = d / Path(rf).name
            if not dst.exists():
                existing = PILOT_DIR / ("real" if label == 0 else "fake") / Path(rf).name
                if existing.exists():
                    dst.write_bytes(existing.read_bytes())
                else:
                    urllib.request.urlretrieve(f"https://huggingface.co/datasets/{DATASET_ID}/resolve/main/{rf}", str(dst))
            out.append({"path": str(dst), "label": label, "source": rf, "split": split, "group": prefix_group(rf)})
        return out

    val = ensure("val", 0, r_val) + ensure("val", 1, f_val)
    test = ensure("test", 0, r_test) + ensure("test", 1, f_test)
    # Assert ZERO group overlap
    val_groups = {x["group"] for x in val}
    test_groups = {x["group"] for x in test}
    assert not (val_groups & test_groups), f"Overlap: {val_groups & test_groups}"
    return val, test


def load_mono_16k(path: Path):
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if sr != 16000:
        g = gcd(int(sr), 16000)
        mono = resample_poly(mono, 16000 // g, int(sr) // g).astype(np.float32)
    return mono[: 16000 * 10]


def metrics_at(yt, ys, thr):
    yp = (ys >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
    fpr_c, tpr_c, _ = roc_curve(yt, ys)
    fnr_c = 1.0 - tpr_c
    ei = int(np.nanargmin(np.abs(fnr_c - fpr_c)))
    return {
        "threshold": round(float(thr), 3),
        "accuracy": round(float(accuracy_score(yt, yp)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(yt, yp)), 4),
        "precision": round(float(precision_score(yt, yp, zero_division=0)), 4),
        "recall": round(float(recall_score(yt, yp, zero_division=0)), 4),
        "specificity": round(float(tn / max(tn + fp, 1)), 4),
        "f1_score": round(float(f1_score(yt, yp, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(yt, ys)), 4),
        "equal_error_rate": round(float((fpr_c[ei] + fnr_c[ei]) / 2.0), 4),
        "false_positive_rate": round(float(fp / max(fp + tn, 1)), 4),
        "false_negative_rate": round(float(fn / max(fn + tp, 1)), 4),
        "confusion_matrix": {"labels": ["Real Speech (0)", "Synthetic Speech (1)"], "matrix": [[int(tn), int(fp)], [int(fn), int(tp)]]},
    }


def main():
    val_items, test_items = fetch_group_disjoint_120()
    print(f"Prepared group-disjoint split: val={len(val_items)}, test={len(test_items)} (0 prefix overlap)")

    t0 = time.perf_counter()
    fe = AutoFeatureExtractor.from_pretrained(MODEL_ID, cache_dir=str(CACHE_DIR))
    model = AutoModelForAudioClassification.from_pretrained(MODEL_ID, cache_dir=str(CACHE_DIR))
    model.eval()
    load_s = round(time.perf_counter() - t0, 2)
    params = sum(p.numel() for p in model.parameters())
    fake_idx = 1

    def score_all(items):
        yt, ys, lats = [], [], []
        for it in items:
            wav = load_mono_16k(Path(it["path"]))
            t1 = time.perf_counter()
            inp = fe(wav, sampling_rate=16000, return_tensors="pt", padding=True)
            with torch.no_grad():
                pr = torch.softmax(model(**inp).logits, dim=-1)[0].cpu().numpy()
            lats.append((time.perf_counter() - t1) * 1000.0)
            yt.append(it["label"])
            ys.append(float(pr[fake_idx]))
        return np.array(yt), np.array(ys), float(np.mean(lats))

    yv, sv, lv = score_all(val_items)
    yt, st, lt = score_all(test_items)

    # Select optimal F1 / balanced-accuracy threshold strictly on VALIDATION split
    best_thr, best_f1 = 0.5, -1.0
    for thr in np.linspace(0.10, 0.70, 61):
        yp = (sv >= thr).astype(int)
        f1 = f1_score(yv, yp, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)

    val_default = metrics_at(yv, sv, 0.50)
    val_tuned = metrics_at(yv, sv, best_thr)
    test_default = metrics_at(yt, st, 0.50)
    test_tuned = metrics_at(yt, st, best_thr)

    print(f"\nVALIDATION (n=60): @0.50 Acc={val_default['accuracy']*100:.1f}% F1={val_default['f1_score']*100:.1f}% AUC={val_default['roc_auc']:.4f} EER={val_default['equal_error_rate']*100:.2f}%")
    print(f"VALIDATION (n=60): @{best_thr:.3f} Acc={val_tuned['accuracy']*100:.1f}% F1={val_tuned['f1_score']*100:.1f}% FPR={val_tuned['false_positive_rate']*100:.1f}% FNR={val_tuned['false_negative_rate']*100:.1f}%")
    print(f"TEST (n=60 held-out): @0.50 Acc={test_default['accuracy']*100:.1f}% F1={test_default['f1_score']*100:.1f}% AUC={test_default['roc_auc']:.4f} EER={test_default['equal_error_rate']*100:.2f}%")
    print(f"TEST (n=60 held-out): @{best_thr:.3f} Acc={test_tuned['accuracy']*100:.1f}% Prec={test_tuned['precision']*100:.1f}% Rec={test_tuned['recall']*100:.1f}% F1={test_tuned['f1_score']*100:.1f}% FPR={test_tuned['false_positive_rate']*100:.1f}% FNR={test_tuned['false_negative_rate']*100:.1f}%")

    # Format roundtrip test (WAV, MP3, M4A) via imageio-ffmpeg
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    src_real = Path(test_items[0]["path"])
    src_fake = Path(test_items[-1]["path"])
    fmt_results = {}
    for lbl, src in (("real", src_real), ("fake", src_fake)):
        orig_wav = load_mono_16k(src)
        fmt_results[lbl] = {}
        for ext, args in (
            ("wav", ["-ar", "16000", "-ac", "1"]),
            ("mp3", ["-codec:a", "libmp3lame", "-b:a", "128k"]),
            ("m4a", ["-codec:a", "aac", "-b:a", "128k"]),
        ):
            tmp_f = PILOT_DIR / f"rt_{lbl}.{ext}"
            tmp_w = PILOT_DIR / f"rt_{lbl}_{ext}.wav"
            subprocess.run([ffmpeg_exe, "-y", "-i", str(src), *args, str(tmp_f)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run([ffmpeg_exe, "-y", "-i", str(tmp_f), "-ar", "16000", "-ac", "1", str(tmp_w)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            dec = load_mono_16k(tmp_w)
            inp = fe(dec, sampling_rate=16000, return_tensors="pt", padding=True)
            with torch.no_grad():
                pr = float(torch.softmax(model(**inp).logits, dim=-1)[0][fake_idx])
            fmt_results[lbl][ext] = round(pr, 4)
            tmp_f.unlink(missing_ok=True)
            tmp_w.unlink(missing_ok=True)
    print(f"Format roundtrip scores: {fmt_results}")

    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_id": MODEL_ID,
        "dataset": DATASET_ID,
        "parameter_count": params,
        "load_time_s": load_s,
        "avg_latency_ms": round((lv + lt) / 2.0, 1),
        "split_method": "group-disjoint by filename prefix (zero speaker/source overlap)",
        "selected_threshold": round(best_thr, 3),
        "validation": {"default_0.50": val_default, "tuned": val_tuned},
        "test": {"default_0.50": test_default, "tuned": test_tuned},
        "format_roundtrip": fmt_results,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {OUT_JSON}")


if __name__ == "__main__":
    main()
