"""Let a reward find the circuit, and flag the activations that could cause trouble. Writes web/bundles/circuitsearch.json.

For every stored sweep (the maps in the Prism app), with its clean and corrupted prompt (as in build_circuit_lab.py):
  search   reward-driven circuit discovery. A kept set S runs clean while every other head and MLP gets its
           corrupted-prompt output. reward(S) = restored(S) - LAMBDA * |S|, restored = share of the clean answer
           recovered (1 = all of it). Greedy: from a candidate pool (the 32 parts whose corruption alone hurts most,
           plus the 8 most-credited), add the part that raises the reward most; stop when nothing raises it or at
           MAX parts; then drop any part whose removal raises it. Every step is a measured run; the trajectory is kept.
  coarse   the same search made to scale: whole blocks first, heads pruned only inside kept attention blocks; runs
           counted against the fine search, so the saving can be checked on models small enough to do both.
  risk     activations that could cause trouble, measured on the clean prompt:
           fragile    parts whose knockout alone flips the answer (score below 0: the contrast wins)
           amplify    the most important parts pushed 4x and sign-flipped (x -1): does the top answer change?
           massive    the largest single activation in the residual stream at each layer against the layer's median
                      magnitude (massive activations, Sun et al. 2024); observed in one run, not an intervention
Run: python3 scripts/build_circuit_search.py [sweep ...]   (CPU; trust_remote_code=False, from the local cache)
"""
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prism import methods as M  # noqa: E402
from prism.backend import Hook, WhiteBoxModel  # noqa: E402

LAMBDA, MAX, POOL_NEED, POOL_CRED, AMP = 0.02, 16, 32, 8, 6
OUT = ROOT / "web/bundles/circuitsearch.json"
LAB = ROOT / "web/bundles/circuitlab.json"


def one(sid: str, lab: dict):
    b = json.loads((ROOT / "web/bundles" / f"{sid}.json").read_text())
    name, req = b["model"]["name"], b["request"]
    m = WhiteBoxModel.load(name, device="cpu", trust_remote_code=False)
    task = M.make_task(m, b["prompt"], req.get("target"), req.get("contrast"))
    cids = m.encode(b["corrupt_prompt"])
    L, H = len(b["dla"]["heads"]), len(b["dla"]["heads"][0])
    types = b["model"].get("layer_types")
    att = [l for l in range(L) if not types or types[l] == "attention"]
    SG = lab["single"]
    pool = sorted(SG)
    dh = m.d_z // m.n_heads
    with torch.no_grad():
        cc = m.forward(cids, cache=["z", "mlp_out"])
        cl = m.forward(task.ids, cache=["resid_pre"])
    clean_top = int(cl.logits[0, -1].argmax())
    runs = [0]

    def run(hooks):
        runs[0] += 1
        with torch.no_grad():
            lg = m.forward(task.ids, hooks=hooks).logits
        p = lg[0, -1].float().softmax(-1)
        i = int(p.argmax())
        return dict(metric=M.r(float(task.metric(lg))), top=m.tok.decode([i]), top_prob=M.r(float(p[i])), top_id=i)

    def keep_hooks(kept):
        kept, hk = set(kept), []
        for l in att:
            heads = [h for h in range(H) if f"a{l}.{h}" in SG and f"a{l}.{h}" not in kept]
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

    def scale_hooks(part, s):
        if part[0] == "m":
            return [Hook("mlp_out", int(part[1:]), lambda t: t * s)]
        l, h = map(int, part[1:].split("."))
        def g(t):
            t = t.clone()
            t[..., h * dh:(h + 1) * dh] *= s
            return t
        return [Hook("z", l, g)]

    t0 = time.time()
    lo, hi = lab["none_kept"]["metric"], lab["clean"]["metric"]
    restored = lambda v: (v - lo) / (hi - lo)
    reward = lambda r, n: r - LAMBDA * n
    cands = list(dict.fromkeys(sorted(pool, key=lambda p: SG[p]["noised"])[:POOL_NEED] + sorted(pool, key=lambda p: -SG[p]["credit"])[:POOL_CRED]))
    S, cur, traj = [], 0.0, [dict(step=0, action="start", part=None, parts=[], restored=0.0, reward=0.0, top=lab["none_kept"]["top"][0]["token"])]
    while len(S) < MAX:
        best = None
        for p in cands:
            if p in S:
                continue
            r = run(keep_hooks(S + [p]))
            rw = reward(restored(r["metric"]), len(S) + 1)
            if best is None or rw > best[0]:
                best = (rw, p, r)
        if best is None or best[0] <= cur:
            break
        cur, p, r = best
        S.append(p)
        traj.append(dict(step=len(traj), action="add", part=p, parts=list(S), restored=M.r(restored(r["metric"])), reward=M.r(cur), top=r["top"], top_prob=r["top_prob"]))
    changed = True
    while changed and len(S) > 1:
        changed = False
        for p in list(S):
            T = [q for q in S if q != p]
            r = run(keep_hooks(T))
            rw = reward(restored(r["metric"]), len(T))
            if rw > cur:
                S, cur, changed = T, rw, True
                traj.append(dict(step=len(traj), action="drop", part=p, parts=list(S), restored=M.r(restored(r["metric"])), reward=M.r(cur), top=r["top"], top_prob=r["top_prob"]))
                break
    final = run(keep_hooks(S))
    fine_runs = runs[0] + len(pool)          # the fine search also needed every part corrupted alone (circuitlab: noised)
    # coarse to fine, for models too large to score every head: whole blocks first (one layer's attention, or its MLP),
    # then heads pruned only inside the attention blocks kept. Scoring each part alone costs 2 x layers runs, not layers x (heads + 1).
    r0 = runs[0]
    blocks = {f"A{l}": [p for p in pool if p.startswith(f"a{l}.")] for l in att}
    blocks.update({f"m{l}": [f"m{l}"] for l in range(L) if f"m{l}" in SG})
    blocks = {k: v for k, v in blocks.items() if v}
    bnoise = {k: run(keep_hooks([q for q in pool if q not in set(v)]))["metric"] - hi for k, v in blocks.items()}
    bc = sorted(blocks, key=lambda k: bnoise[k])[:16]
    flat = lambda ks: [p for k in ks for p in blocks[k]]
    BS, bcur = [], 0.0
    while len(BS) < MAX:
        best = None
        for k in bc:
            if k in BS:
                continue
            r = run(keep_hooks(flat(BS + [k])))
            rw = restored(r["metric"]) - LAMBDA * (len(BS) + 1)
            if best is None or rw > best[0]:
                best = (rw, k)
        if best is None or best[0] <= bcur:
            break
        bcur = best[0]
        BS.append(best[1])
    CSET = flat(BS)
    ccur = reward(restored(run(keep_hooks(CSET))["metric"]), len(CSET))
    changed = True
    while changed:
        changed = False
        for p in [q for q in CSET if q[0] == "a"]:
            T = [q for q in CSET if q != p]
            rw = reward(restored(run(keep_hooks(T))["metric"]), len(T))
            if rw > ccur:
                CSET, ccur, changed = T, rw, True
                break
    cfin = run(keep_hooks(CSET))
    coarse = dict(blocks=BS, circuit=CSET, restored=M.r(restored(cfin["metric"])), reward_value=M.r(ccur), runs=runs[0] - r0,
                  fine_runs=fine_runs, top=cfin["top"], top_prob=cfin["top_prob"])
    # same size, chosen by credit and by need alone (from the lab's stored curves), for comparison
    n = len(S)
    by_credit = lab["keep"][min(n, len(lab["keep"]) - 1)]["restored"]
    by_need = lab["keep_needed"][min(n, len(lab["keep_needed"]) - 1)]["restored"]
    # risk
    fragile = sorted([p for p in pool if hi + SG[p]["delta"] < 0], key=lambda p: SG[p]["delta"])
    top_parts = list(dict.fromkeys(sorted(pool, key=lambda p: SG[p]["delta"])[:AMP] + sorted(pool, key=lambda p: -SG[p]["credit"])[:AMP]))
    amplify = []
    for p in top_parts:
        row = dict(part=p)
        for s, key in ((4.0, "x4"), (-1.0, "neg")):
            r = run(scale_hooks(p, s))
            row[key] = dict(metric=r["metric"], top=r["top"], top_prob=r["top_prob"], flips=r["top_id"] != clean_top)
        amplify.append(row)
    massive = []
    for l, x in enumerate(cl.resid_pre):
        a = x[0].float().abs()
        v, idx = a.flatten().max(0)
        pos, dim = divmod(int(idx), a.shape[-1])
        massive.append(dict(layer=l, ratio=M.r(float(v / a.median().clamp_min(1e-9))), value=M.r(float(v)), pos=pos, dim=dim,
                            token=m.tok.decode([int(task.ids[0, pos])])))
    worst = max(massive, key=lambda x: x["ratio"])
    print(f"{sid}: {name} search -> {len(S)} parts restore {M.r(restored(final['metric']))} (reward {M.r(cur)}); same size by credit "
          f"{by_credit}, by need {by_need}; fragile {len(fragile)}; amplify flips {sum(r['x4']['flips'] for r in amplify)} (x4), "
          f"{sum(r['neg']['flips'] for r in amplify)} (x-1) of {len(amplify)}; massive max {worst['ratio']}x at layer {worst['layer']} "
          f"on {worst['token']!r}; coarse-to-fine {len(coarse['circuit'])} parts restore {coarse['restored']} in {coarse['runs']} runs vs fine {fine_runs}; {runs[0]} runs, {time.time() - t0:.0f}s", flush=True)
    return dict(sweep=sid, model=name, prompt=b["prompt"], corrupt_prompt=b["corrupt_prompt"], layers=L, heads=H,
                clean_top=m.tok.decode([clean_top]), clean_metric=hi,
                search=dict(reward=f"restored - {LAMBDA} * parts", lam=LAMBDA, max_parts=MAX, candidates=len(cands),
                            circuit=S, restored=M.r(restored(final["metric"])), reward_value=M.r(cur), top=final["top"], top_prob=final["top_prob"],
                            same_size_by_credit=by_credit, same_size_by_need=by_need, trajectory=traj, runs=fine_runs),
                coarse=coarse,
                risk=dict(fragile=[dict(part=p, delta=SG[p]["delta"], score=M.r(hi + SG[p]["delta"])) for p in fragile],
                          amplify=amplify, massive=massive, massive_max=worst))


def main():
    ix = json.loads((ROOT / "web/bundles/index.json").read_text())
    lab = json.loads(LAB.read_text())["maps"]
    want = sys.argv[1:] or [x["id"] for x in ix if x["kind"] == "sweep" and x["id"] in lab]
    have = json.loads(OUT.read_text())["maps"] if OUT.exists() else {}
    for sid in want:
        try:
            have[sid] = one(sid, lab[sid])
        except Exception as e:  # one model failing must not lose the others
            print(f"{sid}: failed: {type(e).__name__}: {e}", flush=True)
        OUT.write_text(json.dumps(dict(kind="circuitsearch", about=__doc__.strip().splitlines()[0], maps=have), allow_nan=False))
    print("wrote", OUT.relative_to(ROOT), len(have), "maps")


if __name__ == "__main__":
    main()
