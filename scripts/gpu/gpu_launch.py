"""Start a Kaggle GPU job without waiting, or collect finished ones. Jobs are logged in .prism/tiny/gpu_jobs.log.
    python scripts/gpu/gpu_launch.py start scripts/gpu_jobs/JOB.py SLUG
    python scripts/gpu/gpu_launch.py collect        # status of every logged job; saves bundles of finished ones
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_kaggle as G  # noqa: E402

LOG = G.ROOT / ".prism/tiny/gpu_jobs.log"
LOG.parent.mkdir(parents=True, exist_ok=True)

if sys.argv[1] == "start":
    user, slug = G.push(Path(sys.argv[2]).read_text(), sys.argv[3])
    with LOG.open("a") as f:
        f.write(json.dumps(dict(user=user, slug=slug, job=sys.argv[2], started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))) + "\n")
    print("started", user, slug)
else:
    for ln in LOG.read_text().splitlines():
        j = json.loads(ln)
        try:
            st = G.call(f"/kernels/status?userName={j['user']}&kernelSlug={j['slug']}")
        except Exception as e:                           # status is rate-limited on its own; the output endpoint is not
            st = {"status": f"unknown ({str(e)[:40]})"}
        line = f"{j['slug']} {st.get('status')} {st.get('failureMessage', '')}"
        if st["status"].startswith("unknown"):
            try:
                out, tail, errs = G.collect(j["user"], j["slug"])
                line += f" saved={list(out)} last={tail[-1][:160] if tail else '(no log yet: still running)'}"
            except Exception as e:
                line += f" collect failed: {e}"
            print(line, flush=True); continue
        if st.get("status") in ("complete", "error", "running"):
            try:
                out, tail, errs = G.collect(j["user"], j["slug"])
                line += f" saved={list(out)} last={tail[-1][:160] if tail else ''}"
            except Exception as e:
                line += f" collect failed: {e}"
        print(line, flush=True)
