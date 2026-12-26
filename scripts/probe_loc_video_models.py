import json
import urllib.request

for q in ["trufor", "mvss", "cat-net", "deepfake video", "ai video detection"]:
    q_enc = q.replace(" ", "%20")
    url = f"https://huggingface.co/api/models?search={q_enc}&sort=downloads&direction=-1&limit=4"
    try:
        items = json.loads(urllib.request.urlopen(url, timeout=10).read().decode())
        print(f"Query {q!r}:")
        for i in items:
            print(f"  - {i['id']} (dl={i.get('downloads',0)}, gated={i.get('gated',False)})")
    except Exception as e:
        print(f"Query {q!r} ERR: {e}")
