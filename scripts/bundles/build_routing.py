"""Router measures from the MoE literature on every MoE model that fits; merged into moe_deep.json.   python scripts/bundles/build_routing.py"""
import gc
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from prism.backend import WhiteBoxModel  # noqa: E402
from prism.moe_deep import routing_stats  # noqa: E402

OUT = ROOT / "web" / "bundles"
MODELS = ["ibm-granite/granite-3.0-1b-a400m-base", "ibm-granite/granite-3.1-1b-a400m-base", "ibm-granite/granite-3.0-1b-a400m-instruct"]
stats = {}
for name in sys.argv[1:] or MODELS:
    m = WhiteBoxModel.load(name)
    s = routing_stats(m)
    stats[name] = s
    for x in s["layers"][::4] + [s["layers"][-1]]:
        print(name.split("/")[-1], x["layer"], "same", x["same_token"], "diff", x["different_tokens"], "cons", x["consecutive"], x["consecutive_chance"], "pos", x["pos_accuracy"], x["pos_majority"], "top3", x["top3_mass"], "co<.5", x["coactivation_low"], [b["promotes"][:3] for b in x["busiest"][:1]], flush=True)
    del m; gc.collect()
p = OUT / "moe_deep.json"
d = json.loads(p.read_text()) if p.exists() else dict(kind="moe_deep")
d["routing"] = stats
p.write_text(json.dumps(d, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
print("done")
