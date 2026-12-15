"""A 72B model's circuit in two downloads: which blocks the answer needs, and how few of them bring it back.

Qwen2.5-72B is about 145 GB in bf16, ten times this machine's memory and disk. prism.batched streams each layer once
and runs every experiment as a row of the same batch, so one pass over the weights answers 162 questions.

Pass 1 (one download): clean, corrupted, and each of the 160 blocks (80 attention, 80 MLP) given its corrupted-prompt
output alone. A block is needed when that drop is large. The clean run's direct credit per block comes for free.
Pass 2 (one download): keep-only curves. A row keeps the k blocks first in some order and gives every other block its
corrupted output; restored = (score - none) / (clean - none). Orders: most needed (pass 1), most credited, and random.
The reward the small maps use (restored - 0.02 per part kept) then picks the best size along each curve.

Every number is measured by intervention except `credit`, which is read (direct logit attribution).

    python3 scripts/build_big_circuit.py                 # Qwen/Qwen2.5-72B, IOI prompt (as the ioi-qwen map)
    python3 scripts/build_big_circuit.py --repo Qwen/Qwen2.5-0.5B --out /tmp/small.json   # same code, small model
"""
import argparse
import json
import pathlib
import random
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from prism.batched import sweep  # noqa: E402
from prism.stream import StreamedModel  # noqa: E402

PROMPT = "When Mary and John went to the store, John gave a drink to"
CORRUPT = "When Mary and John went to the store, Mary gave a drink to"
TARGET, CONTRAST = " Mary", " John"
KS = [0, 1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160]
DRAWS, LAMBDA, SEED = 3, 0.02, 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="Qwen/Qwen2.5-72B")
    ap.add_argument("--out", default=str(ROOT / "web/bundles/circuit70b.json"))
    ap.add_argument("--state", default=None, help="where pass 1 is kept, so pass 2 can resume without redoing it")
    ap.add_argument("--refine", action="store_true", help="pass 3 on a written bundle: finer keep-only points, and each block dropped from the knee set")
    a = ap.parse_args()
    state = pathlib.Path(a.state or a.out + ".pass1.json")
    say = lambda *x: print(*x, flush=True)  # noqa: E731

    sm = StreamedModel(a.repo, say=lambda *x: None)
    if a.refine:
        return refine(sm, a.out, say)
    size = sm.src.total_parameters()
    tok = sm.tok
    clean, corrupt = sm.encode(PROMPT), sm.encode(CORRUPT)
    ta, tb = tok(TARGET)["input_ids"], tok(CONTRAST)["input_ids"]
    assert len(ta) == len(tb) == 1 and len(clean) == len(corrupt)
    ta, tb = ta[0], tb[0]
    L = sm.n_layers
    blocks = [f"{k}{l}" for l in range(L) for k in "AM"]
    say(f"{a.repo}: {size['parameters'] / 1e9:.1f}B parameters, {size['bytes'] / 1e9:.1f} GB, {L} layers, "
        f"{len(clean)} tokens, {len(blocks)} blocks")

    if state.exists():
        p1 = json.loads(state.read_text())
        say(f"pass 1 from {state}")
    else:
        say("pass 1: clean, corrupted, and each block noised alone")
        r = sweep(sm, clean, corrupt, [dict(noise=[b]) for b in blocks], ta, tb, say=say)
        p1 = dict(clean=r["score"][0], corrupted=r["score"][1], top=r["top"][:2], top_prob=r["top_prob"][:2],
                  noised={b: r["score"][2 + i] - r["score"][0] for i, b in enumerate(blocks)},
                  noised_top={b: r["top"][2 + i] for i, b in enumerate(blocks)},
                  credit=r["credit"], massive=r["massive"],
                  bytes=r["bytes"], seconds=r["seconds"], rows=r["rows"])
        state.write_text(json.dumps(p1))
        say(f"pass 1 done: {p1['bytes'] / 1e9:.1f} GB, {p1['seconds'] / 60:.0f} min, {p1['rows']} rows")

    clean_s, none_s = p1["clean"], p1["corrupted"]
    needed = sorted(blocks, key=lambda b: p1["noised"][b])                # most harmful when corrupted first
    credited = sorted(blocks, key=lambda b: -p1["credit"][b])
    rng = random.Random(SEED)
    rand = [rng.sample(blocks, len(blocks)) for _ in range(DRAWS)]
    orders = dict(needed=needed, credited=credited, **{f"random{i}": o for i, o in enumerate(rand)})
    rows, idx = [], []
    for name, o in orders.items():
        for k in KS:
            if 0 < k < len(blocks):
                rows.append(dict(noise=[b for b in blocks if b not in set(o[:k])]))
                idx.append((name, k))
    say(f"pass 2: {len(rows)} keep-only rows")
    r = sweep(sm, clean, corrupt, rows, ta, tb, say=say)
    p2 = dict(bytes=r["bytes"], seconds=r["seconds"], rows=r["rows"], clean=r["score"][0], corrupted=r["score"][1])
    gap = clean_s - none_s
    curves = {n: [dict(k=0, restored=0.0, score=round(none_s, 4))] for n in orders}
    for (n, k), s, t in zip(idx, r["score"][2:], r["top"][2:]):
        curves[n].append(dict(k=k, restored=round((s - none_s) / gap, 4), score=round(s, 4), top=tok.decode([t])))
    for n in orders:
        curves[n].append(dict(k=len(blocks), restored=1.0, score=round(clean_s, 4)))
    best = {}
    for n in ("needed", "credited"):
        c = max([p for p in curves[n] if p["k"] < len(blocks)], key=lambda p: p["restored"] - LAMBDA * p["k"])  # not the whole model
        best[n] = dict(k=c["k"], restored=c["restored"], reward=round(c["restored"] - LAMBDA * c["k"], 4),
                       blocks=orders[n][:c["k"]])
    dec = lambda t: tok.decode([t])  # noqa: E731
    out = dict(
        model=a.repo, parameters=size["parameters"], model_bytes=size["bytes"], layers=L, tokens=len(clean),
        prompt=PROMPT, corrupt_prompt=CORRUPT, target=TARGET, contrast=CONTRAST, lam=LAMBDA,
        clean=dict(score=round(clean_s, 4), top=dec(p1["top"][0]), top_prob=round(p1["top_prob"][0], 4)),
        corrupted=dict(score=round(none_s, 4), top=dec(p1["top"][1]), top_prob=round(p1["top_prob"][1], 4)),
        pass2_check=dict(clean=round(p2["clean"], 4), corrupted=round(p2["corrupted"], 4)),
        blocks={b: dict(noised=round(p1["noised"][b], 4), credit=round(p1["credit"][b], 4),
                        top=dec(p1["noised_top"][b])) for b in blocks},
        needed=needed, credited=credited, curves=curves, best=best,
        massive=p1["massive"],
        downloads=[dict(pass_=1, rows=p1["rows"], bytes=p1["bytes"], seconds=round(p1["seconds"])),
                   dict(pass_=2, rows=p2["rows"], bytes=p2["bytes"], seconds=round(p2["seconds"]))],
        naive_bytes=(p1["rows"] - 1 + p2["rows"] - 2) * size["bytes"],
        how=("Two passes over the streamed weights. Every row of a pass shares one download of each layer. "
             "noised: score change when only that block gets its corrupted-prompt output (measured). "
             "credit: the block's direct logit attribution on the clean run (read). curves: keep-only, every block "
             "not kept gets its corrupted output (measured). best: the size maximizing restored - lam * k."),
    )
    pathlib.Path(a.out).write_text(json.dumps(out, indent=1))
    say(f"needed top-8 {needed[:8]}; credited top-8 {credited[:8]}")
    for n in ("needed", "credited"):
        say(f"{n}: " + ", ".join(f"k={p['k']} {p['restored']:+.3f}" for p in curves[n]))
    say(f"best {best['needed']['k']} needed blocks restore {best['needed']['restored']}; "
        f"pass 2 clean {p2['clean']:.4f} vs pass 1 {clean_s:.4f}; total {(p1['bytes'] + p2['bytes']) / 1e9:.0f} GB "
        f"for {p1['rows'] + p2['rows']} runs (one at a time: {out['naive_bytes'] / 1e12:.1f} TB)")


def refine(sm, out, say):
    """Pass 3 (one more download): where between the last failing and the first working keep-only point the answer comes
    back, and which blocks of the working set are needed inside it (each dropped alone: one round of the reward's drop move)."""
    z = json.loads(pathlib.Path(out).read_text())
    blocks, tok = list(z["blocks"]), sm.tok
    clean, corrupt = sm.encode(z["prompt"]), sm.encode(z["corrupt_prompt"])
    ta, tb = tok(z["target"])["input_ids"][0], tok(z["contrast"])["input_ids"][0]
    c = z["curves"]["needed"]
    hi = next(p["k"] for p in c if p["restored"] >= 0.5)                 # first working point
    lo = max(p["k"] for p in c if p["k"] < hi)
    ks = list(range(lo + 4, hi, 4))
    rows, idx = [], []
    for n in ("needed", "credited"):
        for k in ks:
            rows.append(dict(noise=[b for b in blocks if b not in set(z[n][:k])])); idx.append((n, k))
    base = z["needed"][:hi]
    for b in base:
        keep = set(base) - {b}
        rows.append(dict(noise=[q for q in blocks if q not in keep])); idx.append(("drop", b))
    say(f"pass 3: {len(rows)} rows (keep-only k={ks}, and each of the {hi} kept blocks dropped alone)")
    r = sweep(sm, clean, corrupt, rows, ta, tb, say=say)
    none_s, gap = z["corrupted"]["score"], z["clean"]["score"] - z["corrupted"]["score"]
    res = lambda s: round((s - none_s) / gap, 4)  # noqa: E731
    drop = {}
    for (n, k), s, t in zip(idx, r["score"][2:], r["top"][2:]):
        if n == "drop":
            drop[k] = dict(restored=res(s), top=tok.decode([t]))
        else:
            z["curves"][n].append(dict(k=k, restored=res(s), score=round(s, 4), top=tok.decode([t])))
    for n in ("needed", "credited"):
        z["curves"][n].sort(key=lambda p: p["k"])
    z["refine"] = dict(base_k=hi, base_restored=next(p["restored"] for p in c if p["k"] == hi), ks=ks, drop=drop,
                       clean_check=round(r["score"][0], 4))
    z["downloads"].append(dict(pass_=3, rows=r["rows"], bytes=r["bytes"], seconds=round(r["seconds"])))
    z["naive_bytes"] = sum(d["rows"] - (1 if d["pass_"] == 1 else 2) for d in z["downloads"]) * z["model_bytes"]
    pathlib.Path(out).write_text(json.dumps(z, indent=1))
    worst = sorted(drop.items(), key=lambda x: x[1]["restored"])[:10]
    say("needed: " + ", ".join(f"k={p['k']} {p['restored']:+.3f}" for p in z["curves"]["needed"] if p["k"] >= lo))
    say("credited: " + ", ".join(f"k={p['k']} {p['restored']:+.3f}" for p in z["curves"]["credited"] if p["k"] >= lo))
    say(f"dropped alone from the {hi}: " + ", ".join(f"{b} {v['restored']:+.3f}" for b, v in worst))
    say(f"pass 3 clean {r['score'][0]:.4f}; {r['bytes'] / 1e9:.0f} GB, {r['seconds'] / 60:.0f} min")


if __name__ == "__main__":
    main()
