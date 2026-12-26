import json
import os
import urllib.request

print("KAGGLE_JSON_EXISTS:", os.path.exists(os.path.expanduser("~/.kaggle/kaggle.json")))
print("HF_TOKEN_SET:", bool(os.environ.get("HF_TOKEN")))

DATASETS = [
    "Hemg/AI-Generated-vs-Real-Images-Datasets",
    "dragonintelligence/CIFAKE-image-dataset",
    "ts0pwo/20K_real_and_deepfake_images",
    "Hemg/deepfake-and-real-images",
    "prithivMLmods/OpenDeepfake-Preview",
    "OpenFake/OpenFake",
    "JamieWithofs/Deepfake-and-real-images",
    "dima806/deepfake_vs_real_image_detection",
]

for d in DATASETS:
    try:
        req = urllib.request.Request(f"https://huggingface.co/api/datasets/{d}", headers={"User-Agent": "tp-probe"})
        with urllib.request.urlopen(req, timeout=10) as r:
            info = json.loads(r.read().decode())
        tags = [t for t in info.get("tags", []) if t.startswith("license:") or t.startswith("size_categories:")]
        gated = info.get("gated", False)
        dl = info.get("downloads", 0)
        print(f"OK | {d} | gated={gated} | dl={dl} | {tags}")
    except Exception as e:
        print(f"ERR | {d} | {e}")
