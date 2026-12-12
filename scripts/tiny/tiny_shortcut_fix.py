"""Fixing a shortcut the X-ray found, and checking the fix by measurement.

The word-deletion study (web/bundles/tiny_word_deletion.json) found the tiny agent routing emails to `forward` on the
word "this" more than on "forward": every forwarding template says "forward this", "send this", "pass this on", and no
other template says "this". So the generator gets a phrasing switch (prism.tiny.world.PHRASES): "mix" adds calendar and
finance requests that say "this" and forwarding requests that do not. Two models are trained with the same recipe and
seed, one on the original phrasings and one on the mix; only the wording of the training emails differs:

    imitation of the true answers, 12,000 training emails (seed 7), 4,000 steps, batch 48, the deployed model's settings

Then both, and the deployed after-RL model as a reference, are measured on:
  test        600 test emails in the original phrasing (seed 1001): episode and lead-routing accuracy
  trap        the same 600 emails with only the new phrasings (forward without "this", "this" elsewhere); the mixed
              model trained on these phrasings, so this shows what the fix costs, not that it generalises
  held        the same 600 emails with phrasings no model was trained on ("Kindly route the email to ...",
              "Settle this ... bill"): whether a model learned the request or the template
  deletion    every original-phrasing test email containing the word: delete it from the lead prompt; how often the
              routing (the set of subagents called) changes. "this" against "forward", "meet", "invoice", "pay"
    python scripts/tiny/tiny_shortcut_fix.py train old   |  train mix  |  eval     -> web/bundles/tiny_shortcut_fix.json
"""
import json
import re
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts" / "tiny"))
from prism.tiny import train as T, world as W  # noqa: E402
from prism.tiny.model import TinyGPT  # noqa: E402

CK = ROOT / ".prism/shortcut"; CK.mkdir(parents=True, exist_ok=True)
OUT = ROOT / "web/bundles/tiny_shortcut_fix.json"
STEPS = 4000
torch.set_num_threads(4)
WORDS = ["this", "forward", "meet", "invoice", "pay"]


def train(mode):
    if (CK / f"{mode}.pt").exists():
        print("exists", mode); return
    W.PHRASES = mode
    torch.manual_seed(0)
    m = TinyGPT()
    data = T.pairs(W.dataset(12000, 7, "train"), "truth")
    W.PHRASES = "old"
    t0 = time.time()
    curve = T.supervised(m, data, steps=STEPS, log=lambda r: print(json.dumps(r), flush=True), every=500, lm=0.1)
    torch.save(m.state_dict(), CK / f"{mode}.pt")
    (CK / f"{mode}.json").write_text(json.dumps(dict(curve=curve, pairs=len(data), steps=STEPS, minutes=round((time.time() - t0) / 60, 1))))


def load_export(name):
    from build_neuron_atlas import load
    return load(name)


def deletion(m, emails):
    out = {}
    base = [r["lead"] for r in T.evaluate(m, emails, detail=True)["rows"]]
    for w in WORDS:
        idx, edited = [], []
        for i, e in enumerate(emails):
            if re.search(rf"\b{w}\b", e["text"], flags=re.I):
                idx.append(i); edited.append(dict(e, text=re.sub(rf"\b{w}\b ?", "", e["text"], count=1, flags=re.I)))
        if not idx:
            continue
        leads = [r["lead"] for r in T.evaluate(m, edited, detail=True)["rows"]]
        out[w] = dict(emails=len(idx), rerouted=sum(a != base[i] for a, i in zip(leads, idx)))
        out[w]["rate"] = round(out[w]["rerouted"] / len(idx), 3)
    return out


def evaluate_all():
    W.PHRASES = "old"; test = W.dataset(600, 1001, "test")
    W.PHRASES = "new"; trap = W.dataset(600, 1001, "test")
    W.PHRASES = "held"; held = W.dataset(600, 1001, "test")
    W.PHRASES = "old"
    models = {}
    for mode in ("old", "mix"):
        m = TinyGPT(); m.load_state_dict(torch.load(CK / f"{mode}.pt")); m.eval(); models[f"trained_{mode}"] = m
    models["deployed_rl"] = load_export("rl").eval()
    res = {}
    for name, m in models.items():
        t, p, h = T.evaluate(m, test), T.evaluate(m, trap), T.evaluate(m, held)
        res[name] = dict(test=dict(episode=t["episode"], lead=t["lead"], by_kind=t["by_kind"]),
                         trap=dict(episode=p["episode"], lead=p["lead"], by_kind=p["by_kind"]),
                         held=dict(episode=h["episode"], lead=h["lead"], by_kind=h["by_kind"]), deletion=deletion(m, test))
        print(name, json.dumps(res[name]), flush=True)
    train_info = {mode: json.loads((CK / f"{mode}.json").read_text()) for mode in ("old", "mix")}
    out = dict(kind="tiny_shortcut_fix", method=__doc__.split("\n\n")[1].strip(), models=res,
               training={k: dict(minutes=v["minutes"], pairs=v["pairs"], steps=v["steps"]) for k, v in train_info.items()},
               trap_examples=[e["text"] for e in trap[:6]], held_examples=[e["text"] for e in held[:6]])
    OUT.write_text(json.dumps(out, separators=(",", ":")))
    print("wrote", OUT)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(sys.argv[2])
    else:
        evaluate_all()
