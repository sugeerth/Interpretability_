"""Run a Prism job on a free Kaggle GPU notebook and bring the results back.

The job is a Python snippet that ends by calling emit(name, obj); emitted objects are printed between markers in the
notebook log and written here to web/bundles/<name>.json. Prism's source is shipped inside the notebook (no
repository code from the Hub is ever run; trust_remote_code stays False). Kaggle's API token is injected by the
network proxy in this environment, so nothing secret is read here.
    python scripts/gpu/gpu_kaggle.py JOB.py [--slug prism-gpu-job] [--cpu]
"""
import argparse
import base64
import io
import json
import re
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
API = "https://www.kaggle.com/api/v1"
HEAD = r'''
import base64, io, json, os, subprocess, sys, tarfile, time
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.23.0", "accelerate", "safetensors", "huggingface_hub"], check=False)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(SRC)), mode="r:gz").extractall("/kaggle/working/prism_src")
sys.path.insert(0, "/kaggle/working/prism_src"); sys.path.insert(0, "/kaggle/working/prism_src/scripts")
os.environ.setdefault("PRISM_DEVICE_MAP", "auto")
import torch
print("GPUS", torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)
def emit(name, obj):
    s = json.dumps(obj, separators=(",", ":"), default=str)
    for i in range(0, len(s), 50000):
        print(f"@@PRISM {name} {i // 50000} " + s[i:i + 50000], flush=True)
    print(f"@@PRISM_END {name} {(len(s) + 49999) // 50000}", flush=True)
'''


def call(path, data=None):
    req = urllib.request.Request(API + path, data=json.dumps(data).encode() if data is not None else None, headers={"Content-Type": "application/json"})
    try:
        return json.loads(urllib.request.urlopen(req, timeout=120).read())
    except urllib.error.HTTPError as e:                      # Kaggle explains refusals in the body (e.g. the 2-GPU-session limit)
        raise RuntimeError(f"HTTP {e.code} {path}: {e.read()[:400].decode(errors='replace')}") from None


def src_b64():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        t.add(ROOT / "prism", arcname="prism", filter=lambda x: None if "__pycache__" in x.name else x)
        for f in ("build_tiny_agent.py",):                     # pipeline scripts a job can import (sys.path has scripts/)
            t.add(ROOT / "scripts" / "tiny" / f, arcname=f"scripts/{f}")
    return base64.b64encode(buf.getvalue()).decode()


def push(job: str, slug: str, gpu=True):
    """Push a new private notebook. Titles are made unique per run (Kaggle refuses a title already in use)."""
    text = f"SRC = {src_b64()!r}\n" + HEAD + "\n" + job
    r = call("/kernels/push", dict(newTitle=f"{slug}-{time.strftime('%m%d-%H%M%S')}", text=text, language="python", kernelType="script", isPrivate=True, enableGpu=gpu, enableInternet=True,
                                   **({"machineShape": "NvidiaTeslaT4"} if gpu else {})))
    if r.get("hasError"):
        raise RuntimeError(r["error"])
    user, kslug = r["ref"].rstrip("/").split("/")[-2:]
    return user, kslug


def wait(user, slug, every=30):
    while True:
        st = call(f"/kernels/status?userName={user}&kernelSlug={slug}")
        print(time.strftime("%H:%M:%S"), st.get("status"), st.get("failureMessage", ""), flush=True)
        if st.get("status") in ("complete", "error", "cancelAcknowledged"):
            return st
        time.sleep(every)


def collect(user, slug):
    o = call(f"/kernels/output?userName={user}&kernelSlug={slug}")
    log = json.loads(o.get("logNullable") or o.get("log") or "[]")
    lines = "".join(x.get("data", "") for x in log if x.get("stream_name") == "stdout").splitlines()
    parts, done = {}, {}
    for ln in lines:
        m = re.match(r"@@PRISM (\S+) (\d+) (.*)", ln)
        if m:
            parts.setdefault(m[1], {})[int(m[2])] = m[3]
        m = re.match(r"@@PRISM_END (\S+) (\d+)", ln)
        if m:
            done[m[1]] = int(m[2])
    out = {}
    for name, n in done.items():
        out[name] = json.loads("".join(parts[name][i] for i in range(n)))
        (ROOT / "web" / "bundles" / f"{name}.json").write_text(json.dumps(out[name], ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    tail = [ln for ln in lines if not ln.startswith("@@PRISM")][-40:]
    errs = "".join(x.get("data", "") for x in log if x.get("stream_name") == "stderr")[-3000:]
    return out, tail, errs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("job"); ap.add_argument("--slug", default="prism-gpu-job"); ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    user, kslug = push(Path(a.job).read_text(), a.slug, gpu=not a.cpu)
    print("pushed", user, kslug, flush=True)
    time.sleep(20)
    st = wait(user, kslug)
    out, tail, errs = collect(user, kslug)
    print("\n".join(tail)); print("saved", list(out))
    if st.get("status") != "complete" or not out:
        print("STDERR TAIL\n" + errs)
        sys.exit(1)
