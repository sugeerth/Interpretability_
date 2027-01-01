"""Newest models, Dec 2026: what does a training-free depth loop do inside LFM3?

vaultpls/LFM3-1.7B-Looped runs layers 8-11 of LiquidAI/LFM3-1.7B-Base twice, each pass a half residual step.
We check Prism's exactness on both, then ask: does the second pass add something new, or repeat the first?
    python scripts/newest/newest_looped.py   -> web/bundles/newest_looped.json
"""
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from prism.backend import WhiteBoxModel  # noqa: E402
from prism.compat import check_model  # noqa: E402
from prism.moe_deep import ROUTING_TEXTS  # noqa: E402

FACTS = [("The capital of France is", " Paris"), ("The capital of Japan is", " Tokyo"), ("The capital of Italy is", " Rome"),
         ("The capital of Germany is", " Berlin"), ("The capital of Spain is", " Madrid"), ("The capital of Egypt is", " Cairo"),
         ("The capital of Canada is", " Ottawa"), ("The capital of Russia is", " Moscow"), ("The capital of Kenya is", " Nairobi"),
         ("The capital of Peru is", " Lima"), ("Water is made of hydrogen and", " oxygen"), ("The opposite of hot is", " cold"),
         ("Monday, Tuesday,", " Wednesday"), ("One, two, three, four,", " five"), ("The Eiffel Tower is in", " Paris"),
         ("The sun rises in the", " east"), ("A baby cat is called a", " kitten"), ("The chemical symbol for gold is", " Au"),
         ("Shakespeare wrote Romeo and", " Juliet"), ("The largest planet in the solar system is", " Jupiter"),
         ("The color of the sky on a clear day is", " blue"), ("Ice is frozen", " water"), ("The first letter of the alphabet is", " A"),
         ("The author of Harry Potter is J.K.", " Rowling"), ("Two plus two equals", " four"), ("The Great Wall is in", " China"),
         ("The currency of Japan is the", " yen"), ("Bees make", " honey"), ("The freezing point of water is zero degrees", " Celsius"),
         ("The tallest mountain on Earth is Mount", " Everest")]
LOOP, BASE = "vaultpls/LFM3-1.7B-Looped", "LiquidAI/LFM3-1.7B-Base"


def skip(m, layers):
    """Forward hooks that make the given decoder layers return their input unchanged (the layer is skipped)."""
    hs = []
    for i in layers:
        def f(mod, args, kwargs, out, i=i):
            x = args[0] if args else kwargs["hidden_states"]
            return (x,) + tuple(out[1:]) if isinstance(out, tuple) else x
        hs.append(m.blocks[i].register_forward_hook(f, with_kwargs=True))
    return hs


def score(m, hooks_layers=()):
    hs = skip(m, hooks_layers)
    try:
        loss, n = 0.0, 0
        for t in ROUTING_TEXTS:
            ids = m.encode(t)
            with torch.no_grad():
                lg = m.forward(ids).logits[0, :-1].float()
            loss += float(torch.nn.functional.cross_entropy(lg, ids[0, 1:], reduction="sum")); n += ids.shape[1] - 1
        right, pa = 0, 0.0
        for p, a in FACTS:
            ids = m.encode(p)
            with torch.no_grad():
                pr = m.forward(ids).logits[0, -1].float().softmax(-1)
            tid = m.token_id(a)
            right += int(pr.argmax() == tid); pa += float(pr[tid])
        return dict(loss=round(loss / n, 4), facts_right=right, mean_p=round(pa / len(FACTS), 4))
    finally:
        for h in hs:
            h.remove()


def lens_p(m, resid, tid):
    return float(m.lens(resid).float().softmax(-1)[tid])


out = dict(kind="newest_looped", date=time.strftime("%Y-%m-%d"), loop=LOOP, base=BASE, facts=len(FACTS), texts=len(ROUTING_TEXTS))
for name in (BASE, LOOP):
    m = WhiteBoxModel.load(name)
    chk = check_model(name, model=m)
    key = "loop_model" if name == LOOP else "base_model"
    out[key] = dict(name=name, layers=m.n_layers, check_ok=chk["ok"], checks=[{k: c.get(k) for k in ("name", "ok", "error") if k in c} for c in chk["checks"]], full=score(m))
    print(name, chk["ok"], out[key]["full"], flush=True)
    if name == BASE:
        out[key]["skip_8_11"] = score(m, range(8, 12))
        print(" base skip 8-11", out[key]["skip_8_11"], flush=True)
        lens_rows = []
        for p, a in FACTS:
            c = m.forward(m.encode(p), cache=["resid_pre"]); tid = m.token_id(a)
            lens_rows.append(dict(p8=lens_p(m, c.resid_pre[8][0, -1], tid), p12=lens_p(m, c.resid_pre[12][0, -1], tid), d=(c.resid_pre[12][0, -1] - c.resid_pre[8][0, -1]).float()))
        base_rows = lens_rows
    else:
        out[key]["skip_pass1"] = score(m, range(8, 12))
        out[key]["skip_pass2"] = score(m, range(12, 16))
        print(" loop skip pass1", out[key]["skip_pass1"], "skip pass2", out[key]["skip_pass2"], flush=True)
        rows = []
        for (p, a), br in zip(FACTS, base_rows):
            c = m.forward(m.encode(p), cache=["resid_pre"]); tid = m.token_id(a)
            h8, h12, h16 = (c.resid_pre[i][0, -1].float() for i in (8, 12, 16))
            d1, d2, db = h12 - h8, h16 - h12, br["d"]
            cs = lambda a_, b_: float(torch.nn.functional.cosine_similarity(a_, b_, dim=0))
            rows.append(dict(prompt=p, answer=a, cos_pass1_pass2=round(cs(d1, d2), 3), pass2_over_pass1=round(float(d2.norm() / d1.norm()), 3),
                             cos_sum_base=round(cs(d1 + d2, db), 3), sum_over_base=round(float((d1 + d2).norm() / db.norm()), 3),
                             cos_pass1_base=round(cs(d1, db), 3), cos_pass2_base=round(cs(d2, db), 3),
                             lens_before=round(lens_p(m, h8, tid), 4), lens_after_pass1=round(lens_p(m, h12, tid), 4), lens_after_pass2=round(lens_p(m, h16, tid), 4),
                             base_lens_before=round(br["p8"], 4), base_lens_after=round(br["p12"], 4)))
        out["per_prompt"] = rows
        mean = lambda k: round(sum(r[k] for r in rows) / len(rows), 4)
        out["summary"] = {k: mean(k) for k in rows[0] if k not in ("prompt", "answer")}
        print("summary", out["summary"], flush=True)
    del m
P = ROOT / "web" / "bundles" / "newest_looped.json"
P.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
print("done")
