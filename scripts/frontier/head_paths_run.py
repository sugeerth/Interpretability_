"""Add a head-path test to a stored frontier run: which attention heads carry the donor's difference to the answer.

    python scripts/frontier/head_paths_run.py <model> <prompt> <target> <contrast> <donor> <name> [k]
        -> adds "head_paths" and one board fact to web/bundles/frontier_<name>.json"""
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from prism.agent.frontier import Instrument, head_paths_text  # noqa: E402
from prism.stream import StreamedModel  # noqa: E402

torch.set_num_threads(4)


def main(model, prompt, target, contrast, donor, name, k=4):
    out = ROOT / f"web/bundles/frontier_{name}.json"
    r = json.loads(out.read_text())
    sm = StreamedModel(model, dtype=torch.bfloat16, expert_cache_gb=float(os.environ.get("EXPERT_CACHE_GB", 5)))
    t0 = time.time()
    ins = Instrument(sm, prompt, target, contrast)
    hp = ins.head_paths(donor, k=k)
    hp["fetched_gb"] = round(sm.src.bytes_read / 1e9, 2); hp["total_seconds"] = round(time.time() - t0, 1)
    text = head_paths_text(hp)
    print(text, flush=True)
    facts = [f for f in r["board"]["facts"] if not f["text"].startswith("[measured by intervention] Head paths")]
    n = len(facts) - 1
    facts.append(dict(id=f"f{n:03d}", text=text, label="head paths", data=None))
    r["board"]["facts"] = facts
    r["head_paths"] = hp
    out.write_text(json.dumps(r, default=str, separators=(",", ":")))
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:7], k=int(sys.argv[7]) if len(sys.argv) > 7 else 4)
