"""Frontier investigations stored as bundles: a large open-weights model run on this CPU by streaming its weights, the
answer's logit gap split exactly over its parts, and the largest parts switched off at the answer position.

    python scripts/frontier/frontier_runs.py rules  <model> <prompt> <target> <contrast> <name>
        Prism's rule planner proposes the tests          -> web/bundles/frontier_<name>.json
    ... [budget] [donor prompt]   with a donor, the investigation starts by tracing where the differing word travels
    python scripts/frontier/frontier_runs.py cairn  <model> <prompt> <target> <contrast> <name>
        the same on a Cairn blackboard: Cairn's dispatcher runs Claude Code workers that reason over the board and
        propose the tests; this process is the only worker that executes them  -> web/bundles/frontier_<name>.json

The cairn mode starts `cairn serve` and `cairn dispatch` itself (Cairn installed separately, github.com/oritera/Cairn)."""
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from prism.agent.cairn_config import dispatch_yaml  # noqa: E402
from prism.agent.frontier import GOAL, CairnBoard, investigate, origin_text  # noqa: E402
from prism.stream import StreamedModel  # noqa: E402

torch.set_num_threads(4)


def main(mode, model, prompt, target, contrast, name, budget=10, donor=None):
    out = ROOT / f"web/bundles/frontier_{name}.json"
    sm = StreamedModel(model, dtype=torch.bfloat16, expert_cache_gb=float(os.environ.get("EXPERT_CACHE_GB", 5)))
    procs, board = [], None
    if mode == "cairn":
        work = ROOT / ".prism/cairn"; work.mkdir(parents=True, exist_ok=True)
        s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
        url = f"http://127.0.0.1:{port}"
        log = open(work / "cairn.log", "a")
        procs.append(subprocess.Popen(["cairn", "serve", "--port", str(port), "--db-path", str(work / f"{name}.db"), "--no-access-log"], stdout=log, stderr=log))
        time.sleep(4)
        (work / "dispatch.yaml").write_text(dispatch_yaml(url))
        procs.append(subprocess.Popen(["cairn", "dispatch", "--config", str(work / "dispatch.yaml")], cwd=work, stdout=log, stderr=log))
        made = []
        def board():
            made.append(CairnBoard(url, f"Prism: {model}", origin_text(model, prompt, sm.n_layers, sm.is_moe,
                        extra=f"Explain the gap between {target!r} and {contrast!r}. Propose one switch-off per intent, "
                              f"at most {budget} in all, and complete when the strongest credited parts have been tested."), GOAL))
            return made[0]
    try:
        r = investigate(sm, prompt, target, contrast, budget=budget, board=board, donor=donor, reasoner="cairn" if board else "rules",
                        wait_for_reasoner=900, say=lambda *x: print(*x, flush=True))
        if board is not None:
            r["board"] = made[0].export()
            r["harness"] = dict(name="Cairn", source="github.com/oritera/Cairn", reasoner="Claude Code workers (reason tasks only)",
                                executor="this Prism process (the only worker that runs intents)")
    finally:
        for p in procs[::-1]:
            p.terminate()
    r["recorded"] = time.strftime("%Y-%m-%d")
    out.write_text(json.dumps(r, default=str, separators=(",", ":")))
    print("wrote", out, r["summary"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:7], budget=int(sys.argv[7]) if len(sys.argv) > 7 else 10, donor=sys.argv[8] if len(sys.argv) > 8 else None)
