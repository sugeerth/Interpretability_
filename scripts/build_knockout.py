"""Knock out the parts each stored map credits, strongest first, and measure what is left; write web/bundles/knockout.json.

For every stored sweep (the maps in the Prism app):
  ranked   switch off the K heads / MLP layers with the largest credited push toward the answer (direct logit
           attribution, exact), one more at a time; record the metric, the answer's probability, the top tokens
           and a greedy continuation after each step (measured: the model is run again)
  random   the same number of parts drawn at random (3 seeded draws): the baseline the ranked curve must beat
  single   each of the K parts switched off alone: measured effect next to its credited share
A part is switched off by zeroing its output (a head's slice before the out-projection; an MLP layer's whole output).
Run: python3 scripts/build_knockout.py [sweep ...]   (CPU; models load with trust_remote_code=False, from the local cache)
"""
import json
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prism import edit as E  # noqa: E402
from prism import methods as M  # noqa: E402
from prism.backend import WhiteBoxModel  # noqa: E402

K, DRAWS, GEN = 12, 3, 8
OUT = ROOT / "web/bundles/knockout.json"


def spec(part: str) -> str:
    return f"act:head:{part[1:]}*0" if part[0] == "a" else f"act:mlp:{part[1:]}*0"


def measure(m, task, parts, gen=0):
    hk = E.hooks(m, [E.parse(spec(p)) for p in parts])
    with torch.no_grad():
        logits = m.forward(task.ids, hooks=hk).logits
    p = logits[0, -1].float().softmax(-1)
    top = p.topk(5)
    out = dict(metric=M.r(float(task.metric(logits))), target_prob=M.r(float(p[task.target])),
               top=[dict(token=m.tok.decode([int(i)]), prob=M.r(float(v))) for v, i in zip(top.values, top.indices)])
    if gen:
        out["continuation"] = E._greedy(m, task.ids, hk, gen)
    return out


def one(sid: str, m=None):
    b = json.loads((ROOT / "web/bundles" / f"{sid}.json").read_text())
    name, req = b["model"]["name"], b["request"]
    m = m if m is not None and m.name == name else WhiteBoxModel.load(name, device="cpu", trust_remote_code=False)
    task = M.make_task(m, b["prompt"], req.get("target"), req.get("contrast"))
    L, H = len(b["dla"]["heads"]), len(b["dla"]["heads"][0])
    types = b["model"].get("layer_types")
    att = [l for l in range(L) if not types or types[l] == "attention"]
    credit = {f"a{l}.{h}": b["dla"]["heads"][l][h] for l in att for h in range(H) if b["dla"]["heads"][l][h] is not None}
    credit.update({f"m{l}": b["dla"]["mlp"][l] for l in range(L)})
    ranked = [p for p, v in sorted(credit.items(), key=lambda kv: -kv[1]) if v > 0][:K]
    t0 = time.time()
    base = measure(m, task, [], GEN)
    steps = [dict(k=0, parts=[], **base)] + [dict(k=k, parts=ranked[:k], **measure(m, task, ranked[:k], GEN)) for k in range(1, len(ranked) + 1)]
    rng, pool = random.Random(f"{sid}-knockout"), sorted(credit)
    draws = []
    for _ in range(DRAWS):
        order = rng.sample(pool, len(ranked))
        draws.append(dict(order=order, metric=[base["metric"]] + [measure(m, task, order[:k])["metric"] for k in range(1, len(order) + 1)]))
    single = [dict(part=p, credited=M.r(credit[p]), metric=measure(m, task, [p])["metric"]) for p in ranked]
    stored = b["predictions"]["metric"]
    print(f"{sid}: {name} base {base['metric']} (stored {stored}); top-{len(ranked)} off -> {steps[-1]['metric']}; random -> "
          f"{[d['metric'][-1] for d in draws]}; {time.time() - t0:.0f}s", flush=True)
    return m, dict(sweep=sid, model=name, prompt=b["prompt"], target=m.tok.decode([task.target]),
                   contrast=None if task.contrast is None else m.tok.decode([task.contrast]), metric_stored=stored,
                   ranked=steps, random=draws, single=single, how="zero ablation of each part's output, all positions")


def main():
    ix = json.loads((ROOT / "web/bundles/index.json").read_text())
    want = sys.argv[1:] or [x["id"] for x in ix if x["kind"] == "sweep"]
    have = json.loads(OUT.read_text())["maps"] if OUT.exists() else {}
    m = None
    for sid in want:
        try:
            m, have[sid] = one(sid, m)
        except Exception as e:  # one model failing must not lose the others
            print(f"{sid}: failed: {type(e).__name__}: {e}", flush=True)
        OUT.write_text(json.dumps(dict(kind="knockout", about=__doc__.strip().splitlines()[0], k=K, draws=DRAWS, maps=have), allow_nan=False))
    print("wrote", OUT.relative_to(ROOT), len(have), "maps")


if __name__ == "__main__":
    main()
