"""Is the credited circuit enough on its own, and what does each part do when it is switched off? Writes web/bundles/circuitlab.json.

For every stored sweep (the maps in the Prism app), with its clean prompt and its corrupted prompt (same length, one
fact changed):
  needed   each part corrupted alone (only that part gets its corrupted-prompt output): the change in score. Kept in
           that order (most harmful first) as a second keep curve: what the model needs, against what the map credits.
  keep     sufficiency. Run the clean prompt, but replace the output of every head and MLP layer *outside* a kept set
           with its output on the corrupted prompt. Keep the k most-credited parts (direct logit attribution), k = 0..K,
           and 3 random sets of the same size. "Restored" = (score_k - score_0) / (score_clean - score_0): 1 means the
           kept parts alone carry the clean answer, 0 means they carry none of it. score_0 keeps no part (every head and
           MLP corrupted; only the clean token embeddings remain).
  single   necessity, for every head and MLP layer: the change in score when that one part is switched off (its output
           zeroed at every position), next to its credit. Measured: the model is run again for every part.
Run: python3 scripts/build_circuit_lab.py [sweep ...]   (CPU; trust_remote_code=False, from the local cache)
"""
import json
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prism import methods as M  # noqa: E402
from prism.backend import Hook, WhiteBoxModel  # noqa: E402

K, DRAWS = 24, 3
OUT = ROOT / "web/bundles/circuitlab.json"


def spearman(a, b):
    ra = {i: r for r, i in enumerate(sorted(range(len(a)), key=lambda i: a[i]))}
    rb = {i: r for r, i in enumerate(sorted(range(len(b)), key=lambda i: b[i]))}
    n = len(a)
    return 1 - 6 * sum((ra[i] - rb[i]) ** 2 for i in range(n)) / (n * (n * n - 1))


def one(sid: str):
    b = json.loads((ROOT / "web/bundles" / f"{sid}.json").read_text())
    name, req = b["model"]["name"], b["request"]
    m = WhiteBoxModel.load(name, device="cpu", trust_remote_code=False)
    task = M.make_task(m, b["prompt"], req.get("target"), req.get("contrast"))
    cids = m.encode(b["corrupt_prompt"])
    assert cids.shape == task.ids.shape, f"{sid}: corrupted prompt has {cids.shape[-1]} tokens, clean {task.ids.shape[-1]}"
    L, H = len(b["dla"]["heads"]), len(b["dla"]["heads"][0])
    types = b["model"].get("layer_types")
    att = [l for l in range(L) if not types or types[l] == "attention"]
    credit = {f"a{l}.{h}": b["dla"]["heads"][l][h] for l in att for h in range(H) if b["dla"]["heads"][l][h] is not None}
    credit.update({f"m{l}": b["dla"]["mlp"][l] for l in range(L)})
    pool = sorted(credit)
    dh = m.d_z // m.n_heads
    with torch.no_grad():
        cc = m.forward(cids, cache=["z", "mlp_out"])
    corrupt_score = float(task.metric(cc.logits))

    def run(hooks):
        with torch.no_grad():
            lg = m.forward(task.ids, hooks=hooks).logits
        p = lg[0, -1].float().softmax(-1)
        top = p.topk(3)
        return dict(metric=M.r(float(task.metric(lg))), target_prob=M.r(float(p[task.target])),
                    top=[dict(token=m.tok.decode([int(i)]), prob=M.r(float(v))) for v, i in zip(top.values, top.indices)])

    def keep_hooks(kept):
        kept, hk = set(kept), []
        for l in att:
            heads = [h for h in range(H) if f"a{l}.{h}" in credit and f"a{l}.{h}" not in kept]
            if heads:
                def f(t, l=l, heads=heads):
                    t = t.clone()
                    for h in heads:
                        t[..., h * dh:(h + 1) * dh] = cc.z[l][..., h * dh:(h + 1) * dh]
                    return t
                hk.append(Hook("z", l, f))
        for l in range(L):
            if f"m{l}" not in kept:
                hk.append(Hook("mlp_out", l, lambda t, l=l: cc.mlp_out[l].to(t.dtype)))
        return hk

    def off_hooks(part):
        if part[0] == "m":
            return [Hook("mlp_out", int(part[1:]), lambda t: t * 0)]
        l, h = map(int, part[1:].split("."))
        def g(t):
            t = t.clone()
            t[..., h * dh:(h + 1) * dh] = 0
            return t
        return [Hook("z", l, g)]

    t0 = time.time()
    clean = run([])
    none_kept = run(keep_hooks([]))
    gap = clean["metric"] - none_kept["metric"]
    restored = lambda v: M.r((v - none_kept["metric"]) / gap) if abs(gap) > 1e-6 else None
    ranked = [p for p, v in sorted(credit.items(), key=lambda kv: -kv[1]) if v > 0][:K]
    steps = [dict(k=0, parts=[], restored=0.0, **none_kept)]
    for k in range(1, len(ranked) + 1):
        r = run(keep_hooks(ranked[:k]))
        steps.append(dict(k=k, parts=ranked[:k], restored=restored(r["metric"]), **r))
    # what the model needs: each part corrupted alone (only it gets its corrupted-prompt output); most harmful first
    noise = {}
    for p in pool:
        noise[p] = M.r(run(keep_hooks([q for q in pool if q != p]))["metric"] - clean["metric"])
    needed = sorted(pool, key=lambda p: noise[p])[:K]
    nsteps = [dict(k=0, parts=[], restored=0.0, **none_kept)]
    for k in range(1, len(needed) + 1):
        r = run(keep_hooks(needed[:k]))
        nsteps.append(dict(k=k, parts=needed[:k], restored=restored(r["metric"]), **r))
    rng, draws = random.Random(f"{sid}-keep"), []
    for _ in range(DRAWS):
        order = rng.sample(pool, len(ranked))
        draws.append(dict(order=order, restored=[0.0] + [restored(run(keep_hooks(order[:k]))["metric"]) for k in range(1, len(order) + 1)]))
    single = {}
    for p in pool:
        single[p] = M.r(run(off_hooks(p))["metric"] - clean["metric"])
    parts = sorted(pool, key=lambda p: single[p])           # most harmful to switch off first
    cr, ms = [credit[p] for p in pool], [-single[p] for p in pool]
    top10_c = set(sorted(pool, key=lambda p: -credit[p])[:10])
    top10_m = set(parts[:10])
    print(f"{sid}: {name} clean {clean['metric']} (stored {b['predictions']['metric']}), nothing kept {none_kept['metric']}, "
          f"corrupted run {M.r(corrupt_score)}; top-{len(ranked)} kept restores {steps[-1]['restored']}, random "
          f"{[d['restored'][-1] for d in draws]}; top-{len(needed)} needed kept restores {nsteps[-1]['restored']}; credit vs measured spearman {spearman(cr, ms):.2f}, top-10 overlap "
          f"{len(top10_c & top10_m)}; {len(pool)} parts; {time.time() - t0:.0f}s", flush=True)
    return dict(sweep=sid, model=name, prompt=b["prompt"], corrupt_prompt=b["corrupt_prompt"],
                target=m.tok.decode([task.target]), contrast=None if task.contrast is None else m.tok.decode([task.contrast]),
                metric_stored=b["predictions"]["metric"], clean=clean, none_kept=none_kept, corrupted_run=M.r(corrupt_score),
                keep=steps, keep_needed=nsteps, random=draws, parts=len(pool),
                single={p: dict(delta=single[p], noised=noise[p], credit=M.r(credit[p])) for p in pool},
                agreement=dict(spearman=M.r(spearman(cr, ms)), top10_overlap=len(top10_c & top10_m),
                               top10_measured=parts[:10], top10_credited=sorted(top10_c, key=lambda p: -credit[p])),
                how=dict(keep="every head and MLP outside the kept set gets its corrupted-prompt output, all positions",
                         single="that one part's output zeroed at every position"))


def main():
    ix = json.loads((ROOT / "web/bundles/index.json").read_text())
    want = sys.argv[1:] or [x["id"] for x in ix if x["kind"] == "sweep"]
    have = json.loads(OUT.read_text())["maps"] if OUT.exists() else {}
    for sid in want:
        try:
            have[sid] = one(sid)
        except Exception as e:  # one model failing must not lose the others
            print(f"{sid}: failed: {type(e).__name__}: {e}", flush=True)
        OUT.write_text(json.dumps(dict(kind="circuitlab", about=__doc__.strip().splitlines()[0], k=K, draws=DRAWS, maps=have), allow_nan=False))
    print("wrote", OUT.relative_to(ROOT), len(have), "maps")


if __name__ == "__main__":
    main()
