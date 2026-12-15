"""Grade two newer methods on every stored sweep example and store one bundle.

AtP* (GradDrop) against plain AtP, both graded by exact head patching; and a token-identity patchscope beside the
logit lens.   python scripts/bundles/build_newer_methods.py [example ids...]
"""
import gc
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from prism.backend import WhiteBoxModel  # noqa: E402
from prism.methods import head_patching, make_task  # noqa: E402
from prism.newer import IDENTITY, atp_star, patchscope  # noqa: E402

OUT = ROOT / "web" / "bundles"
path = OUT / "newer_methods.json"
index = json.loads((OUT / "index.json").read_text())
ids = sys.argv[1:] or [x["id"] for x in index if x["kind"] == "sweep"]
old = {x["id"]: x for x in json.loads(path.read_text())["examples"]} if path.exists() else {}
models = {}
for bid in ids:
    b = json.loads((OUT / f"{bid}.json").read_text())
    models.setdefault(b["model"]["name"], []).append((bid, b))
for name, items in models.items():
    try:
        m = WhiteBoxModel.load(name)
    except Exception as e:
        print(name, "SKIPPED", type(e).__name__, str(e)[:120], flush=True)
        continue
    for bid, b in items:
        t0 = time.time()
        q = b["request"]
        try:
            t = make_task(m, q["prompt"], q.get("target"), q.get("contrast"))
            cor = m.encode(q["corrupt"])
            hp = b.get("head_patching") or {}
            exact = hp["heads"] if hp.get("measured") == hp.get("total") else head_patching(m, t, cor)["heads"]
            a = atp_star(m, t, cor, exact=exact)
            p = patchscope(m, t)
        except Exception as e:
            print(bid, "FAILED", type(e).__name__, str(e)[:160], flush=True)
            continue
        old[bid] = dict(id=bid, title=next(x["title"] for x in index if x["id"] == bid), model=name,
                        prompt=q["prompt"], corrupt=q["corrupt"], atp=a, patchscope=p, seconds=round(time.time() - t0, 1))
        print(bid, old[bid]["seconds"], "s | large", a["n_large"], "| AtP", a["atp"], "| AtP*", a["atp_star"],
              "| lens answer from", p["first_top1"]["lens"], "| current word read", p["current_readable"], flush=True)
        path.write_text(json.dumps(dict(version=1, kind="newer", inspect=IDENTITY,
                                        examples=[old[k] for k in sorted(old)]), indent=1))
    del m
    gc.collect()
