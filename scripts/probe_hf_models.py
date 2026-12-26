import json
import urllib.request

CANDIDATES = [
    "Dafilab/ai-image-detector",
    "dima806/deepfake_vs_real_image_detection",
    "prithivMLmods/Deep-Fake-Detector-v2-Model",
    "dima806/ai_vs_real_image_detection",
    "Organika/sdxl-detector",
    "faisalishfaq2005/deepfake-detection-efficientnet-vit",
    "benjaik/trufor-ph2",
    "Wvolf/ViT_Deepfake_Detection",
    "onnx-community/ai-image-detection-ONNX",
    "prithivMLmods/AI-vs-Deepfake-vs-Real",
    "haywoodsloan/ai-image-detector-deploy",
    "NYUAD-ComNets/NYUAD_AI-generated_images_detector",
    "ashish-001/deepfake-detection-using-ViT",
    "buildborderless/CommunityForensics-DeepfakeDet-ViT",
]

for m in CANDIDATES:
    try:
        req = urllib.request.Request(
            f"https://huggingface.co/api/models/{m}",
            headers={"User-Agent": "truepixel-probe"},
        )
        with urllib.request.urlopen(req, timeout=12) as r:
            d = json.loads(r.read().decode())
        files = [
            s.get("rfilename")
            for s in d.get("siblings", [])
            if s.get("rfilename", "").endswith(
                (".safetensors", ".bin", ".pt", ".pth", ".onnx", "config.json")
            )
        ]
        tags = d.get("tags", [])
        lic = [t for t in tags if t.startswith("license:")]
        dl = d.get("downloads", 0)
        gated = d.get("gated", False)
        pipeline = d.get("pipeline_tag", "")
        print(f"OK | {m} | dl={dl} | gated={gated} | pipe={pipeline} | lic={lic} | files={files[:8]}")
    except Exception as e:
        print(f"ERR | {m} | {e}")
