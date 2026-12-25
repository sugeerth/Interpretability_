"""Train a tuned lens per model and grade it against the logit lens; store one bundle.

Held-out text (WikiText-2, disjoint halves for training and grading) and every stored sweep example of the model,
whose measured activation-patching curve at the last position is the reference.
python scripts/bundles/build_tuned_lens.py [model names...]
"""
import gc
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from prism import tunedlens as T  # noqa: E402
from prism.backend import WhiteBoxModel  # noqa: E402
from prism.icalens import corpus  # noqa: E402
from prism.methods import make_task  # noqa: E402

torch.set_num_threads(4)
OUT = ROOT / "web" / "bundles"
path = OUT / "tuned_lens.json"
index = json.loads((OUT / "index.json").read_text())
by_model = {}
for x in index:
    if x["kind"] == "sweep":
        b = json.loads((OUT / f"{x['id']}.json").read_text())
        by_model.setdefault(b["model"]["name"], dict(params=b["model"]["n_params"], items=[]))["items"].append((x, b))
names = sys.argv[1:] or sorted(by_model, key=lambda n: by_model[n]["params"])
old = {x["model"]: x for x in json.loads(path.read_text())["models"]} if path.exists() else {}
texts = corpus(200000)
half = len(texts) // 2
STEPS, TRAIN_TOKENS, TEST_TOKENS = 200, 4096, 1024
for name in names:
    t0 = time.time()
    try:
        m = WhiteBoxModel.load(name)
        H, Hf = T.collect(m, texts[:half], TRAIN_TOKENS)
        Ht, Hft = T.collect(m, texts[half:], TEST_TOKENS)
        lens = T.train(m, H, Hf, steps=STEPS)
        g = T.grade_text(m, lens, Ht, Hft)
        ex = []
        for x, b in by_model[name]["items"]:
            q = b["request"]
            t = make_task(m, q["prompt"], q.get("target"), q.get("contrast"))
            pl = [row[-1] for row in b["patching"]["resid"]]
            ex.append(dict(id=x["id"], title=x["title"], patching_last=pl, **T.grade_example(m, lens, t, pl)))
    except Exception as e:
        print(name, "FAILED", type(e).__name__, str(e)[:200], flush=True)
        continue
    old[name] = dict(model=name, params=by_model[name]["params"], layers=m.n_layers, steps=STEPS, train_tokens=int(H.shape[1]),
                     text=g, examples=ex, seconds=round(time.time() - t0))
    better = sum(a < b for a, b in zip(g["kl_tuned"], g["kl_logit"]))
    print(name, old[name]["seconds"], "s | KL lower at", better, "of", m.n_layers, "layers | last-layer top1", g["top1_logit"][-1], "->", g["top1_tuned"][-1],
          "| tracks patching", [(e["id"], e["logit"]["tracks_patching"], e["tuned"]["tracks_patching"]) for e in ex], flush=True)
    path.write_text(json.dumps(dict(version=1, kind="tuned_lens", corpus="WikiText-2 test split, disjoint halves",
                                    models=sorted(old.values(), key=lambda v: v["params"])), indent=1))
    del m, H, Hf, Ht, Hft, lens
    gc.collect()
