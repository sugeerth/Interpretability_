"""Router lens for the map: who routes the answer word to each layer's key expert, on the map's own prompt.

Adds b["moe"]["router_attr"] (per layer: the chosen expert with the largest effect, its router margin split exactly
over every upstream head, expert layer and the embedding) and b["moe"]["task_freq"] (how often each expert is chosen
at the answer word across 40 prompts of the same task) to the Granite indirect-object map bundle.
    python scripts/bundles/build_router_map.py
"""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from prism import methods as M  # noqa: E402
from prism.backend import WhiteBoxModel  # noqa: E402
from prism.moe_deep import router_attribution  # noqa: E402
from prism.study import prompts_for  # noqa: E402

P = ROOT / "web" / "bundles" / "granite-moe-ioi.json"
b = json.loads(P.read_text())
rq = b["request"]
m = WhiteBoxModel.load(rq["model"])
task = M.make_task(m, rq["prompt"], rq["target"], rq["contrast"])
L, H = m.n_layers, m.n_heads
out = []
for l in range(L):
    ex = max(b["moe"]["layers"][l]["experts"], key=lambda x: abs(x["effect"]))
    ra = router_attribution(m, task, l, ex["expert"], top=10 ** 6)
    heads = [[0.0] * H for _ in range(l + 1)]
    experts = [0.0] * l
    for p in ra["parts"]:
        n = p["name"]
        if n.startswith("head "):
            a, h = n[5:].split(".")
            heads[int(a)][int(h)] = p["margin"]
        elif n.startswith("experts "):
            experts[int(n[8:])] = p["margin"]
    out.append(dict(layer=l, expert=ex["expert"], effect=ex["effect"], weight=ra["routing_weight"], chosen=ra["chosen"], rival=ra["rival"],
                    margin=ra["margin"], exact=ra["exact"], error=ra["error"], embedding=ra["embedding"], heads=heads, experts=experts))
    print(l, ex["expert"], ra["margin"], ra["exact"], flush=True)
freq = torch.zeros(L, m.n_experts)
wsum = torch.zeros(L, m.n_experts)
items = prompts_for(m, 40)
for it in items:
    t = M.make_task(m, it["prompt"], it["target"], it["contrast"])
    c = m.forward(t.ids, cache=["moe"])
    for l in range(L):
        idx = c.moe[l]["index"][0, -1]
        freq[l, idx] += 1
        if "weights" in c.moe[l]:
            wsum[l, idx] += c.moe[l]["weights"][0, -1].float()
b["moe"]["router_attr"] = out
b["moe"]["task_freq"] = dict(n=len(items), share=[[round(float(v) / len(items), 3) for v in row] for row in freq],
                             mean_weight=[[round(float(wsum[l, e] / freq[l, e]), 3) if freq[l, e] else 0.0 for e in range(m.n_experts)] for l in range(L)])
P.write_text(json.dumps(b, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
print("done")
