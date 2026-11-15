"""Submit chain clips to art-rium's cloud video queue. Usage: video_submit.py KEY [KEY ...] | all

Records video ids in creativa/video_jobs.json so a re-run never pays twice for a key.
"""
import json
import re
import sys
from pathlib import Path

import httpx

from video_plan import chain

API = "http://127.0.0.1:8000/api/video-api"
JOBS = Path(__file__).with_name("video_jobs.json")
BANNED = re.compile(r"\b(dissolv|fad|blend|transition|gradual|slow|soft|gentl|subtle|cinematic|epic)", re.I)

jobs = json.loads(JOBS.read_text()) if JOBS.exists() else {}
wanted = sys.argv[1:]
plan = chain()
if wanted != ["all"]:
    plan = [c for c in plan if c[0] in wanted]

for key, title, first, last, seconds, prompt in plan:
    if key in jobs:
        print(key, "already submitted:", jobs[key]["id"])
        continue
    if key.startswith("T") and BANNED.search(prompt):
        sys.exit(f"{key}: banned word {BANNED.search(prompt).group(0)!r}")
    body = {
        "prompt": prompt, "duration_s": seconds, "resolution": "2K", "ratio": "9:16",
        "title": title, "first_frame_image_id": first, "last_frame_image_id": last,
        "idempotency_key": f"creativa-ee-{key}",
    }
    r = httpx.post(f"{API}/generate", json=body, timeout=120)
    if r.status_code >= 300:
        sys.exit(f"{key}: HTTP {r.status_code} {r.text[:400]}")
    job = r.json()
    jobs[key] = {"id": job.get("id") or job.get("video_id"), "title": title}
    JOBS.write_text(json.dumps(jobs, indent=2))
    print(key, "submitted", jobs[key]["id"], job.get("cost_eur") or job)
