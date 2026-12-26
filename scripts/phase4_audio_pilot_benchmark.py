"""Phase 4 Audio Deepfake Feasibility & Independent CPU Pilot Benchmark.

Model: MelodyMachine/Deepfake-audio-detection-V2 (Apache-2.0, Wav2Vec2-Base, ~378 MB)
       ACTUAL config.json id2label = {"0": "fake", "1": "real"}
Dataset: garystafford/deepfake-audio-detection (CC-BY-4.0, ungated individual .flac clips)
         Pilot subset: 30 real + 30 fake (~7 MB total), distinct speaker/source prefixes.
"""
import ctypes
from ctypes import wintypes
import json
import os
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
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
OUT_JSON = BASE / "evaluation" / "metrics" / "audio_pilot_evaluation.json"
MODEL_ID = "MelodyMachine/Deepfake-audio-detection-V2"
DATASET_ID = "garystafford/deepfake-audio-detection"


class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


def get_rss_mb():
    k = ctypes.windll.kernel32
    p = ctypes.windll.psapi
    k.GetCurrentProcess.restype = wintypes.HANDLE
    p.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX), wintypes.DWORD]
    p.GetProcessMemoryInfo.restype = wintypes.BOOL
    pmc = PROCESS_MEMORY_COUNTERS_EX()
    pmc.cb = ctypes.sizeof(pmc)
    if not p.GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
        return 0.0, 0.0
    return round(pmc.WorkingSetSize / (1024 * 1024), 1), round(pmc.PeakWorkingSetSize / (1024 * 1024), 1)


def pick_diverse(files, n=30):
    """Pick n files preferring distinct prefix groups (first two underscore tokens)."""
    groups = {}
    for f in files:
        stem = Path(f).stem
        parts = stem.split("_")
        key = "_".join(parts[:2]) if len(parts) >= 2 else parts[0]
        groups.setdefault(key, []).append(f)
    picked = []
    # Round-robin across prefix groups for generator/speaker diversity
    keys = sorted(groups.keys())
    idx = 0
    while len(picked) < n and any(groups[k] for k in keys):
        k = keys[idx % len(keys)]
        if groups[k]:
            picked.append(groups[k].pop(0))
        idx += 1
    return picked


def download_pilot_subset():
    (PILOT_DIR / "real").mkdir(parents=True, exist_ok=True)
    (PILOT_DIR / "fake").mkdir(parents=True, exist_ok=True)

    meta = json.loads(urllib.request.urlopen(f"https://huggingface.co/api/datasets/{DATASET_ID}", timeout=20).read())
    siblings = [s["rfilename"] for s in meta.get("siblings", [])]
    real_files = sorted(f for f in siblings if f.startswith("real/") and f.endswith((".flac", ".wav", ".mp3")))
    fake_files = sorted(f for f in siblings if f.startswith("fake/") and f.endswith((".flac", ".wav", ".mp3")))
    print(f"Dataset index: {len(real_files)} real files, {len(fake_files)} fake files")

    chosen_real = pick_diverse(real_files, 30)
    chosen_fake = pick_diverse(fake_files, 30)
    print(f"Selected {len(chosen_real)} real + {len(chosen_fake)} fake clips (distinct prefixes)")
    print("  Sample real:", chosen_real[:4])
    print("  Sample fake:", chosen_fake[:4])

    manifest = []
    for label, lst in ((0, chosen_real), (1, chosen_fake)):
        sub = "real" if label == 0 else "fake"
        for rf in lst:
            dst = PILOT_DIR / sub / Path(rf).name
            if not dst.exists():
                url = f"https://huggingface.co/datasets/{DATASET_ID}/resolve/main/{rf}"
                urllib.request.urlretrieve(url, str(dst))
            manifest.append({"path": str(dst), "label": label, "source_file": rf})
    return manifest


def load_mono_16k(path: Path):
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if sr != 16000:
        from math import gcd
        g = gcd(int(sr), 16000)
        mono = resample_poly(mono, 16000 // g, int(sr) // g).astype(np.float32)
    return mono, 16000


def compute_eer(y_true, y_score):
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[idx] + fnr[idx]) / 2.0), float(thresholds[idx])


def main():
    rss0, peak0 = get_rss_mb()
    print(f"Baseline RSS: {rss0} MB (peak {peak0} MB)")

    manifest = download_pilot_subset()
    print(f"Downloaded/cached {len(manifest)} pilot clips in {PILOT_DIR}")

    print(f"Loading model: {MODEL_ID} ...")
    t0 = time.perf_counter()
    fe = AutoFeatureExtractor.from_pretrained(MODEL_ID, cache_dir=str(CACHE_DIR))
    model = AutoModelForAudioClassification.from_pretrained(MODEL_ID, cache_dir=str(CACHE_DIR))
    model.eval()
    load_s = round(time.perf_counter() - t0, 2)
    param_count = sum(p.numel() for p in model.parameters())
    id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    fake_idx = next((i for i, lbl in id2label.items() if "fake" in lbl or "spoof" in lbl or "synth" in lbl), 0)
    print(f"Loaded in {load_s}s | params={param_count:,} | id2label={id2label} | fake_idx={fake_idx}")

    rss_load, peak_load = get_rss_mb()
    print(f"After load RSS: {rss_load} MB (peak {peak_load} MB)")

    y_true = []
    y_score = []
    latencies = []
    per_sample = []

    for item in manifest:
        wav, sr = load_mono_16k(Path(item["path"]))
        # Cap at 10s for consistent CPU benchmark
        wav = wav[: 16000 * 10]
        t1 = time.perf_counter()
        inputs = fe(wav, sampling_rate=sr, return_tensors="pt", padding=True)
        with torch.no_grad():
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
        ms = (time.perf_counter() - t1) * 1000.0
        p_fake = float(probs[fake_idx])
        y_true.append(item["label"])
        y_score.append(p_fake)
        latencies.append(ms)
        per_sample.append({
            "file": item["source_file"],
            "label": item["label"],
            "fake_prob": round(p_fake, 4),
            "latency_ms": round(ms, 1),
            "dur_s": round(len(wav) / 16000.0, 2),
        })

    rss_end, peak_end = get_rss_mb()
    y_true_arr = np.array(y_true)
    y_score_arr = np.array(y_score)
    y_pred = (y_score_arr >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
    eer, eer_thr = compute_eer(y_true_arr, y_score_arr)
    acc = float(accuracy_score(y_true_arr, y_pred))
    prec = float(precision_score(y_true_arr, y_pred, zero_division=0))
    rec = float(recall_score(y_true_arr, y_pred, zero_division=0))
    f1 = float(f1_score(y_true_arr, y_pred, zero_division=0))
    auc = float(roc_auc_score(y_true_arr, y_score_arr))
    fpr_val = float(fp / max(fp + tn, 1))
    fnr_val = float(fn / max(fn + tp, 1))

    # Edge-case sanity: silence and 440Hz tone (should be caught by RMS/VAD guard in pipeline)
    silence = np.zeros(16000 * 3, dtype=np.float32)
    tone = (0.3 * np.sin(2 * np.pi * 440 * np.arange(16000 * 3) / 16000)).astype(np.float32)
    edge = {}
    for name, sig in (("silence_3s", silence), ("sine_440hz_3s", tone)):
        inp = fe(sig, sampling_rate=16000, return_tensors="pt", padding=True)
        with torch.no_grad():
            pr = torch.softmax(model(**inp).logits, dim=-1)[0].cpu().numpy()
        edge[name] = {"rms": round(float(np.sqrt(np.mean(sig ** 2))), 5), "raw_fake_prob": round(float(pr[fake_idx]), 4)}

    # MP3 decode check via imageio-ffmpeg
    mp3_ok = False
    try:
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        src_flac = Path(manifest[0]["path"])
        tmp_mp3 = PILOT_DIR / "test_roundtrip.mp3"
        subprocess.run([ffmpeg_exe, "-y", "-i", str(src_flac), "-codec:a", "libmp3lame", "-b:a", "128k", str(tmp_mp3)],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        tmp_wav = PILOT_DIR / "test_roundtrip.wav"
        subprocess.run([ffmpeg_exe, "-y", "-i", str(tmp_mp3), "-ac", "1", "-ar", "16000", str(tmp_wav)],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        wav_mp3, _ = load_mono_16k(tmp_wav)
        inp = fe(wav_mp3[:16000 * 10], sampling_rate=16000, return_tensors="pt", padding=True)
        with torch.no_grad():
            pr = torch.softmax(model(**inp).logits, dim=-1)[0].cpu().numpy()
        edge["mp3_roundtrip_sample0"] = {"fake_prob": round(float(pr[fake_idx]), 4), "orig_fake_prob": per_sample[0]["fake_prob"]}
        mp3_ok = True
        tmp_mp3.unlink(missing_ok=True)
        tmp_wav.unlink(missing_ok=True)
    except Exception as exc:
        edge["mp3_roundtrip_error"] = str(exc)

    summary = {
        "evaluated": True,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_id": MODEL_ID,
        "display_name": "Wav2Vec2-Base Deepfake Audio Detector V2",
        "task": "audio_deepfake",
        "architecture": "Wav2Vec2ForSequenceClassification (wav2vec2-base)",
        "license": "apache-2.0",
        "id2label": id2label,
        "fake_index": fake_idx,
        "parameter_count": param_count,
        "model_size_mb": 378.3,
        "dataset_name": DATASET_ID,
        "dataset_license": "cc-by-4.0",
        "sample_count": len(manifest),
        "class_distribution": {"real": int((y_true_arr == 0).sum()), "fake": int((y_true_arr == 1).sum())},
        "threshold": 0.5,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(auc, 4),
        "equal_error_rate": round(eer, 4),
        "eer_threshold": round(eer_thr, 4),
        "false_positive_rate": round(fpr_val, 4),
        "false_negative_rate": round(fnr_val, 4),
        "confusion_matrix": {"labels": ["Real Speech (0)", "Synthetic Speech (1)"], "matrix": [[int(tn), int(fp)], [int(fn), int(tp)]]},
        "avg_latency_ms": round(float(np.mean(latencies)), 1),
        "median_latency_ms": round(float(np.median(latencies)), 1),
        "load_time_s": load_s,
        "rss_after_load_mb": rss_load,
        "peak_process_rss_mb": peak_end,
        "device": "cpu",
        "mp3_ffmpeg_ok": mp3_ok,
        "edge_cases": edge,
        "samples": per_sample,
        "notes": "Independent pilot benchmark on 60 balanced real/synthetic speech clips from garystafford/deepfake-audio-detection (CC-BY-4.0). Does not overlap known mo-thecreator training folder directly, though generator overlap is possible. Silence/non-speech must be gated by energy/speech checks.",
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== AUDIO PILOT BENCHMARK RESULTS ===")
    print(f"Model: {MODEL_ID} ({param_count:,} params, {load_s}s load)")
    print(f"Samples: {len(manifest)} (30 real, 30 fake) | Threshold: 0.50")
    print(f"Accuracy:  {acc*100:.1f}% | Precision: {prec*100:.1f}% | Recall: {rec*100:.1f}% | F1: {f1*100:.1f}%")
    print(f"ROC-AUC:   {auc:.4f} | EER: {eer*100:.2f}% (thr={eer_thr:.3f})")
    print(f"FPR:       {fpr_val*100:.1f}% | FNR: {fnr_val*100:.1f}%")
    print(f"CM:        TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print(f"Latency:   avg={summary['avg_latency_ms']} ms, median={summary['median_latency_ms']} ms (CPU)")
    print(f"OS RSS:    load={rss_load} MB, peak={peak_end} MB")
    print(f"Edge:      {edge}")
    print(f"Saved:     {OUT_JSON}")


if __name__ == "__main__":
    main()
