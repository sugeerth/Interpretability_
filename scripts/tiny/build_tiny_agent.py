"""Build the tiny inbox agent end to end and store every number in web/bundles/tiny_agent.json.

    python scripts/tiny/build_tiny_agent.py sft oracle rl retrain final heads export

    sft_pure supervised training on the rule-based teacher's demonstrations only (wrong on every trap email)
    rl_pure  RL from sft_pure: shows it is stuck (no sample is ever right on a trap, so no group has signal)
    sft      the same, with 200 trap emails relabelled by hand (a cold-start set, 1.7% of the emails)
    oracle   the same training on the true answers: the ceiling imitation could reach with perfect labels
    rl       GRPO from the sft model against the world's grader, no labels
    retrain  add a travel subagent: naive fine-tune vs fine-tune with self-replay, then RL on the new world
    final    evaluate every checkpoint on fresh emails and on emails with names and companies never seen in training
    heads    switch each attention head off and measure what breaks (by intervention)
    export   int8 weights for the in-browser demo
Checkpoints go to .prism/tiny/ (not committed).
"""
import base64
import json
import os
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from prism.tiny import train as T, world as W          # noqa: E402
from prism.tiny.model import CHARS, PL, TinyGPT        # noqa: E402

V2 = bool(os.environ.get("TINY_V2"))     # world v2: generated names and companies in training (see world.RICH)
W.RICH = V2
CK = ROOT / (".prism/tiny2" if V2 else ".prism/tiny"); CK.mkdir(parents=True, exist_ok=True)
OUT = Path(os.environ.get("TINY_OUT", ROOT / "web/bundles/tiny_agent.json"))
OUT.parent.mkdir(parents=True, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(4)
TEST = W.dataset(600, 1001, "test")
HELD = W.dataset(300, 1002, "held")
TRAVEL = [W.make_email(random.Random(2000 + i), "test", version=2, force="travel") for i in range(300)]
QUICK = TEST[:200]
SMOKE = bool(os.environ.get("TINY_SMOKE"))          # caps every stage at a few steps on a few emails, to test a job end to end
if SMOKE:
    TEST, HELD, TRAVEL, QUICK = TEST[:30], HELD[:20], TRAVEL[:20], TEST[:20]


def save(key, val):
    d = json.loads(OUT.read_text()) if OUT.exists() else {}
    d[key] = val
    OUT.write_text(json.dumps(d, separators=(",", ":")))


def log(row):
    print(json.dumps(row), flush=True)


def quick(m):
    r = T.evaluate(m, QUICK)
    hard = [v for k, v in r["by_kind"].items() if k != "plain"]
    return dict(episode=r["episode"], plain=r["by_kind"].get("plain"), hard=round(sum(hard) / len(hard), 4), lead=r["lead"])


def _watch_items():
    """10 trap emails of each kind: the prompt for the part that must change, with the right and the teacher's answers."""
    items = []
    for kind, sub in [("correction", "calendar"), ("discount", "finance"), ("redirect", "forward"), ("negation", None)]:
        for e in [e for e in TEST if e["hard"] == kind][:10]:
            if sub is None:
                items.append(dict(kind=kind, prompt=W.lead_prompt(e), right=W.lead_answer(e["subs"]), teacher=W.lead_answer(e["teacher_subs"])))
            else:
                items.append(dict(kind=kind, prompt=W.sub_prompt(e, sub), right=W.sub_answer(e["truth"][sub]), teacher=W.sub_answer(e["teacher"][sub])))
    return items


WATCH = _watch_items()


def watch(m):
    """Where the probability sits on trap emails: on the right answer, on the teacher's wrong one, or elsewhere."""
    pr = T.answer_prob(m, [(w["prompt"], w["right"]) for w in WATCH]); pt = T.answer_prob(m, [(w["prompt"], w["teacher"]) for w in WATCH])
    out = {}
    for kind in ["correction", "discount", "redirect", "negation"]:
        idx = [i for i, w in enumerate(WATCH) if w["kind"] == kind]
        out[kind] = [round(sum(pr[i] for i in idx) / len(idx), 4), round(sum(pt[i] for i in idx) / len(idx), 4)]
    return out


def quick_rl(m):
    return dict(quick(m), p=watch(m))


def load(name):
    sd = torch.load(CK / f"{name}.pt", map_location=DEV)
    cfg = json.loads((CK / f"{name}.cfg.json").read_text()) if (CK / f"{name}.cfg.json").exists() else {}
    m = TinyGPT(**cfg).to(DEV); m.load_state_dict(sd); m.eval()
    return m


def store(m, name):
    torch.save(m.state_dict(), CK / f"{name}.pt"); (CK / f"{name}.cfg.json").write_text(json.dumps(m.cfg))


def stage_sft(labels, name, steps=6000, lm=0.1, cold=0, abstain=False, size=None, key=None):
    """cold: how many trap emails get hand-checked (true) labels instead of the teacher's (a cold-start set).
    abstain: the teacher skips emails where its rule sees two candidates or a negation (it can tell; it cannot resolve)."""
    steps = 60 if SMOKE else steps
    torch.manual_seed(0)
    m = TinyGPT(**(size or {})).to(DEV)
    emails = W.dataset(12000, 7, "train")
    fixed = [e for e in emails if e["hard"]][:cold]
    for e in fixed:
        e["teacher_subs"], e["teacher"] = list(e["subs"]), dict(e["truth"])
    if abstain:
        keep = {id(e) for e in fixed}
        emails = [e for e in emails if not e["hard"] or id(e) in keep]
    data = T.pairs(emails, labels)
    t0 = time.time()
    curve = T.supervised(m, data, steps=steps, log=log, every=500, evalfn=quick, lm=lm)
    store(m, name)
    row = dict(curve=curve, pairs=len(data), emails=len(emails), steps=steps, batch=48, lm_weight=lm, cold=cold, abstain=abstain, minutes=round((time.time() - t0) / 60, 1),
                    params=m.n_params(), cfg=m.cfg, device=DEV)
    if key is not False:
        save(key or name, row)
    return row


def stage_rl(src="sft", name="rl", iters=400, version=1, eval_every=25, evalfn=quick_rl, G=8, beta=0.02, exact=False, B=24, seed=0, key=None):
    iters, eval_every = (2, 1) if SMOKE else (iters, eval_every)
    torch.manual_seed(seed)
    m = load(src)
    mk = lambda rng, B: [W.make_email(rng, "train", version=version) for _ in range(B)]
    t0 = time.time()
    start = evalfn(m)
    curve = T.reinforce(m, mk, iters=iters, B=B, G=G, lr=3e-4, beta=beta, log=log, every=eval_every, evalfn=evalfn, exact=exact, seed=seed)
    curve.insert(0, dict(iter=0, **start))
    store(m, name)
    row = dict(curve=curve, iters=iters, B=B, G=G, lr=3e-4, beta=beta, exact=exact, seed=seed, minutes=round((time.time() - t0) / 60, 1), src=src, device=DEV)
    if key is not False:
        save(key or name, row)
    return row


ABLATIONS = dict(rl_g4=dict(G=4), rl_g16=dict(G=16), rl_beta0=dict(beta=0.0), rl_beta02=dict(beta=0.2), rl_exact=dict(exact=True))


def stage_ablations(iters=150):
    """The same RL from the same start with one setting changed, 150 steps each; the main run is the reference."""
    for name, kw in ABLATIONS.items():
        stage_rl("sft", name, iters=iters, eval_every=25, **kw)


SEEDS = (0, 1, 2)
SETTINGS = dict(g4=dict(G=4), g8=dict(G=8), g16=dict(G=16), beta0=dict(beta=0.0), beta02=dict(beta=0.2), exact=dict(exact=True))


def _summ(row):
    ev = [r for r in row["curve"] if r.get("hard") is not None]
    sig = [r["useful_groups"] for r in row["curve"] if "useful_groups" in r]
    return dict(seed=row["seed"], start=dict(episode=ev[0]["episode"], hard=ev[0]["hard"]), end=dict(episode=ev[-1]["episode"], hard=ev[-1]["hard"]),
                hard_curve=[[r["iter"], r["hard"]] for r in ev], signal=round(sum(sig) / max(1, len(sig)), 4), minutes=row["minutes"])


def stage_seeds(iters=200):
    """Every RL setting from the same start, three seeds each: how much of each difference is noise."""
    out = {}
    for k, kw in SETTINGS.items():
        out[k] = [_summ(stage_rl("sft", f"seed_{k}_{s}", iters=iters, eval_every=25, evalfn=quick, seed=s, key=False, **kw)) for s in SEEDS]
        log({k: [r["end"] for r in out[k]]})
        save("seeds", dict(settings=out, iters=iters, seeds=list(SEEDS)))
    zero = [_summ(stage_rl("sft_abstain", f"zero_{s}", iters=400, eval_every=25, evalfn=quick, seed=s, G=16, key=False)) for s in SEEDS]
    save("seeds", dict(settings=out, iters=iters, seeds=list(SEEDS), zero=zero))


SIZES = dict(xs=dict(n_layer=2, n_head=2, d=64), s=dict(n_layer=4, n_head=4, d=128), m=dict(n_layer=6, n_head=8, d=256), l=dict(n_layer=8, n_head=8, d=384))


def stage_sizes(sft_steps=4000, rl_iters=300):
    """The same recipe at four sizes: imitation (abstaining teacher + 200 hand-checked), then RL with groups of 16."""
    out = {}
    for tag, cfg in SIZES.items():
        sft = stage_sft("teacher", f"size_{tag}", steps=sft_steps, cold=200, abstain=True, size=cfg, key=False)
        a = load(f"size_{tag}"); ea = dict(test=T.evaluate(a, TEST), held=T.evaluate(a, HELD))
        rl = stage_rl(f"size_{tag}", f"size_{tag}_rl", iters=rl_iters, eval_every=50, evalfn=quick, G=16, key=False)
        b = load(f"size_{tag}_rl"); eb = dict(test=T.evaluate(b, TEST), held=T.evaluate(b, HELD))
        out[tag] = dict(cfg=cfg, params=sft["params"], sft_minutes=sft["minutes"], rl_minutes=rl["minutes"], sft_curve=sft["curve"],
                        rl_hard=[[r["iter"], r["hard"]] for r in rl["curve"] if r.get("hard") is not None],
                        before={k: dict(episode=v["episode"], by_kind=v["by_kind"], actions=v["actions"]) for k, v in ea.items()},
                        after={k: dict(episode=v["episode"], by_kind=v["by_kind"], actions=v["actions"]) for k, v in eb.items()})
        log({tag: dict(params=sft["params"], before=ea["test"]["episode"], after=eb["test"]["episode"], held=eb["held"]["episode"])})
        save("sizes", out)


def both(m):
    a = T.evaluate(m, QUICK)["episode"]; b = T.evaluate(m, TRAVEL[:150])["episode"]
    return dict(old=a, travel=b)


def stage_retrain():
    """Teach the trained agent a fourth subagent (travel) and measure what it forgets."""
    rng = random.Random(11)
    new = [W.make_email(rng, "train", version=2, force="travel") for _ in range(60 if SMOKE else 3000)]
    new_pairs = T.pairs(new, "teacher")
    out = {"before": both(load("rl"))}
    # (a) naive: train on the new emails only
    torch.manual_seed(0); m = load("rl")
    out["naive_curve"] = T.supervised(m, new_pairs, steps=(60 if SMOKE else 400), lr=5e-4, log=log, every=50, evalfn=both)
    torch.save(m.state_dict(), CK / "retrain_naive.pt")
    # (b) with replay: half the batch is old emails answered by the RL model itself (its own outputs, not the teacher's)
    torch.manual_seed(0); src = load("rl")
    old = W.dataset(60 if SMOKE else 3000, 12, "train")
    _, called, acts = T.run_agent(src, old)
    replay = []
    for e, c, a in zip(old, called, acts):
        replay.append((W.lead_prompt(e), W.lead_answer(c)))
        replay += [(W.sub_prompt(e, s), W.sub_answer(a[s])) for s in c if a.get(s)]
    m = load("rl")
    mix = new_pairs + random.Random(0).sample(replay, min(len(replay), len(new_pairs)))
    out["replay_curve"] = T.supervised(m, mix, steps=(60 if SMOKE else 400), lr=5e-4, log=log, every=50, evalfn=both)
    torch.save(m.state_dict(), CK / "retrain_replay.pt")
    out["replay_pairs"] = len(mix); out["new_pairs"] = len(new_pairs)
    save("retrain", out)
    # (c) RL on the new world, from the replay model
    stage_rl("retrain_replay", "retrain_rl", iters=120, version=2, eval_every=20, evalfn=both)


def stage_probe(names=("sft_pure", "sft_mixed", "sft_abstain", "sft"), n=30, G=16, temperature=1.0):
    """Can RL learn from this model at all? For 30 trap emails of each kind, sample 16 answers from the part that has to
    change (the lead for "no need to meet", the subagent otherwise) and count groups with at least one right answer."""
    es = W.dataset(1200, 555, "test")
    out = {}
    for name in names:
        if not (CK / f"{name}.pt").exists():
            continue
        m = load(name); row = {}
        for kind, sub in [("correction", "calendar"), ("discount", "finance"), ("redirect", "forward"), ("negation", None)]:
            sel = [e for e in es if e["hard"] == kind][:n]
            prompts = [W.lead_prompt(e) if sub is None else W.sub_prompt(e, sub) for e in sel for _ in range(G)]
            outs = m.generate(prompts, T.MAX_NEW, temperature)
            r = [W.grade_lead(W.parse_lead(o), sel[i // G]) if sub is None else float(W.grade_action(sub, o.strip(), sel[i // G]["truth"][sub]) == 1)
                 for i, o in enumerate(outs)]
            groups = [r[i:i + G] for i in range(0, len(r), G)]
            row[kind] = dict(groups_with_right=round(sum(any(g) for g in groups) / len(groups), 4), share_right=round(sum(r) / len(r), 4))
        out[name] = dict(sampling=row, p=watch(m))
        log({name: out[name]})
    save("probe", dict(models=out, n=n, G=G, temperature=temperature))


def stage_final():
    res = {}
    for name in ["sft_pure", "rl_pure", "sft_mixed", "sft_abstain", "rl_zero", "sft", "oracle", "rl", "retrain_naive", "retrain_replay", "retrain_rl"]:
        if not (CK / f"{name}.pt").exists():
            continue
        m = load(name)
        res[name] = dict(test=T.evaluate(m, TEST), held=T.evaluate(m, HELD), travel=T.evaluate(m, TRAVEL))
        log({name: {k: v["episode"] for k, v in res[name].items()}})
    # the teacher itself, graded by the world
    def teacher(es):
        ep = [W.grade_episode(e, e["teacher_subs"], {k: v for k, v in e["teacher"].items() if v}) for e in es]
        kinds = {}
        for e, r in zip(es, ep):
            kinds.setdefault(e["hard"] or "plain", []).append(r)
        return dict(episode=round(sum(ep) / len(ep), 4), by_kind={k: round(sum(v) / len(v), 4) for k, v in sorted(kinds.items())})
    res["teacher"] = dict(test=teacher(TEST), held=teacher(HELD))
    # examples: the same emails answered by sft and rl
    ex = []
    s, r = load("sft"), load("rl")
    picks = [e for e in TEST if e["hard"]][:40] + [e for e in TEST if not e["hard"]][:8]
    a = T.evaluate(s, picks, detail=True)["rows"]; b = T.evaluate(r, picks, detail=True)["rows"]
    for e, x, y in zip(picks, a, b):
        ex.append(dict(text=e["text"], hard=e["hard"], truth=e["truth"], subs=e["subs"], teacher=dict(subs=e["teacher_subs"], actions=e["teacher"]),
                       sft=x, rl=y))
    res["examples"] = ex
    save("final", res)
    save("date", time.strftime("%Y-%m-%d")); save("world_version", 2 if V2 else 1)


def stage_heads():
    """Zero one attention head at a time (its output, all positions) and re-run the agent on 200 test emails."""
    out = {}
    for name in ["sft", "rl"]:
        m = load(name); L, H = m.cfg["n_layer"], m.cfg["n_head"]
        base = T.evaluate(m, QUICK)
        rows = []
        for l in range(L):
            for h in range(H):
                mask = torch.ones(L, H); mask[l, h] = 0
                r = T.evaluate(m, QUICK, head_mask=mask)
                rows.append(dict(layer=l, head=h, episode=r["episode"], lead=r["lead"], actions=r["actions"]))
                log(dict(model=name, layer=l, head=h, episode=r["episode"]))
        out[name] = dict(base=dict(episode=base["episode"], lead=base["lead"], actions=base["actions"]), heads=rows)
    save("heads", out)


def quantise(m):
    """Per-row int8 weights (one scale per output row); vectors stay float."""
    blobs, meta, qsd, off = [], {}, {}, 0
    for k, v in ((k, v.float().cpu()) for k, v in m.state_dict().items()):
        if v.dim() == 2:
            sc = v.abs().amax(1, keepdim=True).clamp(min=1e-8) / 127
            iv = (v / sc).round().clamp(-127, 127).to(torch.int8)
            meta[k] = dict(shape=list(v.shape), off=off, scale=[float("%.6g" % x) for x in sc[:, 0]])
            qsd[k] = iv.float() * torch.tensor(meta[k]["scale"])[:, None]      # exactly what the page computes with
            blobs.append(iv.numpy().tobytes()); off += v.numel()
        else:
            meta[k] = dict(shape=list(v.shape), f32=[float("%.6g" % x) for x in v.flatten()])
            qsd[k] = torch.tensor(meta[k]["f32"]).view(meta[k]["shape"])
    q = TinyGPT(**m.cfg).to(DEV); q.load_state_dict({k: v.to(DEV) for k, v in qsd.items()}); q.eval()
    return q, meta, b"".join(blobs)


def stage_export():
    """int8 copies of the imitation model and the RL model for the page, checked against the originals."""
    models, check = {}, {}
    for name in ["sft", "rl"]:
        m = load(name)
        q, meta, raw = quantise(m)
        a, b = T.evaluate(m, TEST), T.evaluate(q, TEST)
        models[name] = dict(meta=meta, int8=base64.b64encode(raw).decode(), check=dict(original=a["episode"], int8=b["episode"], n=len(TEST)))
        log(dict(model=name, export_kb=len(raw) // 1024, original=a["episode"], int8=b["episode"]))
        prompts = [W.lead_prompt(e) for e in TEST[:20]] + [W.sub_prompt(e, s) for e in TEST[:20] for s in e["subs"]]
        check[name] = [dict(prompt=p, answer=o) for p, o in zip(prompts, q.generate(prompts, T.MAX_NEW))]
    save("export", dict(cfg=m.cfg, chars=CHARS, pl=PL, max_new=T.MAX_NEW, models=models))
    save("engine_check", check)                                  # node scripts/checks/check_tiny_engine.js compares the page's engine with these


if __name__ == "__main__":
    for st in sys.argv[1:]:
        print("==", st, flush=True)
        dict(sft_pure=lambda: stage_sft("teacher", "sft_pure"), sft_mixed=lambda: stage_sft("teacher", "sft_mixed", steps=4000, cold=200),
             sft_abstain=lambda: stage_sft("teacher", "sft_abstain", steps=4000, abstain=True),
             sft=lambda: stage_sft("teacher", "sft", steps=4000, cold=200, abstain=True),
             oracle=lambda: stage_sft("truth", "oracle", steps=4000), rl=stage_rl,
             rl_pure=lambda: stage_rl("sft_pure", "rl_pure", iters=40, eval_every=10), probe=stage_probe, ablations=stage_ablations,
             rl_zero=lambda: stage_rl("sft_abstain", "rl_zero", iters=400), seeds=stage_seeds, sizes=stage_sizes,
             rl_big=lambda: stage_rl("sft", "rl", iters=800, G=16),
             retrain=stage_retrain, final=stage_final, heads=stage_heads, export=stage_export)[st]()
