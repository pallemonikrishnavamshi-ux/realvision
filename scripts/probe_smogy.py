import json
import urllib.request

print("=== SEARCH HF: SMOGY ===")
url = "https://huggingface.co/api/models?search=SMOGY&sort=downloads&direction=-1&limit=10"
items = json.loads(urllib.request.urlopen(url, timeout=12).read().decode())
for it in items:
    print(f"  {it['id']} | dl={it.get('downloads',0)} | gated={it.get('gated',False)} | pipe={it.get('pipeline_tag')}")

REPOS = [
    "Smogy/SMOGY-Ai-images-detector",
    "onnx-community/SMOGY-Ai-images-detector-ONNX",
]
for repo in REPOS:
    print(f"\n=== REPO: {repo} ===")
    try:
        info = json.loads(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}", timeout=12).read().decode())
        tags = [t for t in info.get("tags", []) if t.startswith("license:")]
        print(f"  sha={info.get('sha')} | dl={info.get('downloads')} | gated={info.get('gated')} | lic={tags}")
        print(f"  safetensors={info.get('safetensors')}")
        files = [s["rfilename"] for s in info.get("siblings", [])]
        print(f"  files={files[:20]}")
    except Exception as e:
        print("  info ERR:", e)
    try:
        cfg = json.loads(urllib.request.urlopen(f"https://huggingface.co/{repo}/raw/main/config.json", timeout=12).read().decode())
        print(f"  arch={cfg.get('architectures')} type={cfg.get('model_type')} img_size={cfg.get('image_size')}")
        print(f"  id2label={cfg.get('id2label')} | label2id={cfg.get('label2id')}")
    except Exception as e:
        print("  cfg ERR:", e)
    try:
        pc = urllib.request.urlopen(f"https://huggingface.co/{repo}/raw/main/preprocessor_config.json", timeout=12).read().decode()
        print("  preprocessor_config:", pc.strip())
    except Exception as e:
        print("  preproc ERR:", e)
    try:
        rm = urllib.request.urlopen(f"https://huggingface.co/{repo}/raw/main/README.md", timeout=12).read().decode("utf-8", errors="replace")
        print("  README[:900]:", rm[:900])
    except Exception as e:
        print("  readme ERR:", e)
