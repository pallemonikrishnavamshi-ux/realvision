import json
import urllib.request

MODELS = [
    "buildborderless/CommunityForensics-DeepfakeDet-ViT",
    "haywoodsloan/ai-image-detector-deploy",
    "dima806/ai_vs_real_image_detection",
    "prithivMLmods/Deep-Fake-Detector-v2-Model",
    "dima806/deepfake_vs_real_image_detection",
    "prithivMLmods/AI-vs-Deepfake-vs-Real",
    "NYUAD-ComNets/NYUAD_AI-generated_images_detector",
    "faisalishfaq2005/deepfake-detection-efficientnet-vit",
]

for m in MODELS:
    print("=" * 70)
    print(f"MODEL: {m}")
    try:
        url = f"https://huggingface.co/{m}/raw/main/config.json"
        req = urllib.request.Request(url, headers={"User-Agent": "truepixel-probe"})
        with urllib.request.urlopen(req, timeout=10) as r:
            cfg = json.loads(r.read().decode())
        print(f"  arch={cfg.get('architectures')} model_type={cfg.get('model_type')} img_size={cfg.get('image_size')}")
        print(f"  id2label={cfg.get('id2label')}")
        print(f"  label2id={cfg.get('label2id')}")
        print(f"  problem_type={cfg.get('problem_type')} num_labels={cfg.get('num_labels')}")
    except Exception as e:
        print(f"  config ERR: {e}")

    try:
        url2 = f"https://huggingface.co/api/models/{m}"
        req2 = urllib.request.Request(url2, headers={"User-Agent": "truepixel-probe"})
        with urllib.request.urlopen(req2, timeout=10) as r:
            info = json.loads(r.read().decode())
        st = info.get("safetensors", {})
        if st:
            print(f"  safetensors_params={st.get('total')} params_by_dtype={st.get('parameters')}")
        # Show root file sizes
        siblings = info.get("siblings", [])
        for s in siblings:
            fn = s.get("rfilename", "")
            if fn in ("model.safetensors", "pytorch_model.bin", "onnx/model.onnx", "onnx/model_quantized.onnx", "onnx/model_int8.onnx"):
                print(f"  file: {fn}")
    except Exception as e:
        print(f"  info ERR: {e}")

# Also search HF for ungated CNN forgery/splicing/deepfake models
print("=" * 70)
print("HF SEARCH: efficientnet / convnext / resnet deepfake & forgery")
for q in ["efficientnet deepfake", "convnext ai generated", "resnet ai image", "image forgery casia", "splicing detection"]:
    try:
        q_enc = q.replace(" ", "%20")
        url = f"https://huggingface.co/api/models?search={q_enc}&sort=downloads&direction=-1&limit=5"
        req = urllib.request.Request(url, headers={"User-Agent": "truepixel-probe"})
        with urllib.request.urlopen(req, timeout=10) as r:
            items = json.loads(r.read().decode())
        print(f"  Query '{q}':")
        for it in items:
            print(f"    - {it.get('id')} (dl={it.get('downloads',0)}, gated={it.get('gated',False)})")
    except Exception as e:
        print(f"  Query '{q}' ERR: {e}")

# Search small public eval datasets
print("=" * 70)
print("HF SEARCH: datasets (cifake, deepfake, forgery)")
for q in ["cifake", "ai_vs_real", "deepfake image", "casia"]:
    try:
        q_enc = q.replace(" ", "%20")
        url = f"https://huggingface.co/api/datasets?search={q_enc}&sort=downloads&direction=-1&limit=4"
        req = urllib.request.Request(url, headers={"User-Agent": "truepixel-probe"})
        with urllib.request.urlopen(req, timeout=10) as r:
            items = json.loads(r.read().decode())
        print(f"  Dataset query '{q}':")
        for it in items:
            print(f"    - {it.get('id')} (dl={it.get('downloads',0)}, gated={it.get('gated',False)})")
    except Exception as e:
        print(f"  Dataset query '{q}' ERR: {e}")
