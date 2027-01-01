"""Causal audit and expert steering on Granite MoE; merged into moe_deep.json.   python scripts/bundles/build_moe_causal.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from prism import methods as M  # noqa: E402
from prism.backend import WhiteBoxModel  # noqa: E402
from prism.moe_deep import causal_audit, steering  # noqa: E402
from prism.study import prompts_for  # noqa: E402

OUT = ROOT / "web" / "bundles"
NAME = "ibm-granite/granite-3.0-1b-a400m-base"
p = OUT / "moe_deep.json"
d = json.loads(p.read_text())
m = WhiteBoxModel.load(NAME)
items = prompts_for(m, 40)
tasks = [M.make_task(m, it["prompt"], it["target"], it["contrast"]) for it in items]
usage = {}
rs = (d.get("routing") or {}).get(NAME)
if rs:                                                   # how often each expert is the busiest choice on ordinary text, from the router measures
    for x in rs["layers"]:
        usage[x["layer"]] = {b["expert"]: b["mass"] for b in x["busiest"]}
a = causal_audit(m, tasks[:20], list(range(12, m.n_layers)))
print("audit", a["n"], {k: v for k, v in a["metrics"].items()}, "sign", a["direct_sign_agreement"], "negligible", a["share_negligible"], flush=True)
d["audit"] = a
steer = [steering(m, tasks, 22, 15)]
# the expert that most supports the answer at the last word on these prompts, for contrast
best = max(((x["d"], x["l"], x["e"]) for x in a["points"]), key=lambda z: z[0])
steer.append(steering(m, tasks, best[1], best[2]))
for s in steer:
    print("steer", s, flush=True)
d["steering"] = steer
p.write_text(json.dumps(d, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
print("done")
