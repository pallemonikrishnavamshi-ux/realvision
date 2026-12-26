import json, sys, urllib.request
sys.path.insert(0, r"C:\Users\P Krishnavamshi\.gemini\antigravity\scratch\TRUEPIXEL\backend")
from app.core.config import get_settings
from app.core.security import _sign_workspace

hdr = {"Cookie": f"{get_settings().workspace_cookie_name}={_sign_workspace('83f7158906974ba59212927048043307')}"}

chk = json.loads(urllib.request.urlopen(
    urllib.request.Request("http://127.0.0.1:8000/api/analyses/check-title?title=checking&media_type=image", headers=hdr)
).read())
print("check-title (duplicate 'checking'):", chk)

rev = json.loads(urllib.request.urlopen(
    urllib.request.Request("http://127.0.0.1:8000/api/analyses/0991a8896bc84cd9938466c3980d9a62/revisions", headers=hdr)
).read())
print("revisions root:", rev["root_analysis_id"], "count:", len(rev["revisions"]))

perf = json.loads(urllib.request.urlopen("http://127.0.0.1:8000/api/models/performance").read())
print("perf audio_models:", len(perf["audio_evaluation"]["models"]), "peak_rss_mb:", perf["ram_audit"]["peak_process_rss_mb"])
