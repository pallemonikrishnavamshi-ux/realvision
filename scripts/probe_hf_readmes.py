import urllib.request

REPOS = [
    "buildborderless/CommunityForensics-DeepfakeDet-ViT",
    "Fealtyy/deepfake-detector-efficientnet-b4",
    "SuriyaaMM/google-efficientnet-b1-deepfake",
    "prithivMLmods/Deep-Fake-Detector-v2-Model",
    "dima806/deepfake_vs_real_image_detection",
]

for r in REPOS:
    print("=" * 72)
    print(f"README: {r}")
    try:
        url = f"https://huggingface.co/{r}/raw/main/README.md"
        req = urllib.request.Request(url, headers={"User-Agent": "truepixel-probe"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            text = resp.read().decode("utf-8", errors="replace")
        print(text[:1800])
    except Exception as e:
        print(f"  ERR: {e}")
