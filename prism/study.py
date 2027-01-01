"""A study of the heads that write the answer: what they do with what they read.

One task (indirect object: "When A and B went to the store, B gave a drink to" -> A), many prompts, several models.
For every prompt the six heads with the largest direct effect are opened with ``internals.head_internals`` and each
is given a **role** from two measured facts: which word most of its effect comes from (the answer name, the
competitor name, or something else) and what it does with that word (raises it, lowers it, or neither):

    copies the answer        reads the answer name and raises it          (the "name mover" of Wang et al. 2022)
    suppresses the answer    reads the answer name and lowers it          (the "negative name mover")
    copies the competitor    reads the other name and raises it
    suppresses the competitor reads the other name and lowers it
    other                    anything else

Questions, each answered with a measurement and a control:

1. *Stability.* Is a head's role a property of the head? For heads seen on several prompts: how often does a head
   keep its most common role, against the same statistic with roles shuffled among observations.
2. *Do credits hold?* Each head is switched off at the last position; the measured change is compared with its
   credit, by role.
3. *Copy suppression.* If suppressors exist to cancel copiers (McDougall et al. 2023), then switching off the
   strongest copier should shrink what the suppressors write. Control: switch off a same-layer head that is not
   among the strong ones.
4. *Where.* Relative depth of each role.

Confidence intervals are bootstrap intervals over prompts.
"""
from __future__ import annotations

import random

import torch

from . import methods as M
from .backend import WhiteBoxModel
from .corpus import NAMES, OBJECTS, PLACES, TEMPLATES
from .internals import head_internals
from .methods import Task, r

ROLES = ["copies the answer", "suppresses the answer", "copies the competitor", "suppresses the competitor", "other"]


def prompts_for(m: WhiteBoxModel, n: int = 40, seed: int = 0) -> list:
    """Indirect-object prompts whose two names are single tokens for this tokenizer."""
    ok = [x for x in NAMES if len(m.tok(" " + x, add_special_tokens=False).input_ids) == 1]
    if len(ok) < 2:                               # a tokenizer with no single-token names: score first tokens instead
        ok = list(NAMES)
    rng, out = random.Random(seed), []
    for i in range(n * 3):
        if len(out) >= n or len(ok) < 2:
            break
        a, b = rng.sample(ok, 2)
        t = TEMPLATES[i % len(TEMPLATES)]
        out.append(dict(prompt=t.format(A=a, B=b, place=rng.choice(PLACES), obj=rng.choice(OBJECTS)), target=" " + a, contrast=" " + b, answer=a, competitor=b))
    return out


def _head_dla(m: WhiteBoxModel, task: Task, hooks=()) -> torch.Tensor:
    """[L, H] direct effect of every head on the metric, optionally with interventions in place."""
    c = m.forward(task.ids, hooks=hooks, cache=["resid_pre", "attn_out", "z"])
    d, _ = m.unembed_dir(c.resid_final[0, -1], task.readout_weights(c.logits[0, -1]))
    H = m.n_heads
    rows = []
    for l in range(m.n_layers):
        dl = d if c.attn_scale[l] is None else d * c.attn_scale[l][0, -1]
        rows.append((c.z[l][0, -1] * (m.attn_proj_matrix(l) @ dl)).view(H, -1).sum(-1))
    return torch.stack(rows).float(), float(task.metric(c.logits))


def _role(rec: dict, item: dict) -> str:
    if not rec.get("available") or not rec["sources"]:
        return "other"
    s = rec["sources"][0]
    word = s["token"].strip()
    who = "answer" if word == item["answer"] else "competitor" if word == item["competitor"] else None
    if who is None:
        return "other"
    if s["copies"]:
        return f"copies the {who}"
    if s["suppresses"]:
        return f"suppresses the {who}"
    return "other"


def _boot(values: list, stat=lambda v: sum(v) / len(v), n: int = 1000, seed: int = 0) -> list:
    if not values:
        return [None, None]
    rng = random.Random(seed)
    xs = sorted(stat([values[rng.randrange(len(values))] for _ in values]) for _ in range(n))
    return [round(xs[int(0.025 * n)], 3), round(xs[int(0.975 * n)], 3)]


def motif_study(m: WhiteBoxModel, n_prompts: int = 40, n_heads: int = 6, seed: int = 0, progress=None) -> dict:
    items = prompts_for(m, n_prompts, seed)
    L, H, last = m.n_layers, m.n_heads, -1
    obs, per_prompt, right = [], [], 0
    rng = random.Random(seed + 7)
    for k, it in enumerate(items):
        task = M.make_task(m, it["prompt"], it["target"], it["contrast"])
        T = task.ids.shape[1]
        dla, base = _head_dla(m, task)
        right += base > 0
        top = sorted(((abs(float(dla[l, h])), l, h) for l in range(L) for h in range(H)), reverse=True)[:n_heads]
        recs = head_internals(m, task, [(l, h) for _, l, h in top])
        rows = []
        for rec in recs:
            l, h = rec["layer"], rec["head"]
            credit = float(dla[l, h])
            after = float(task.metric(m.forward(task.ids, hooks=[M.head_hook(m, l, h, 0.0, pos=T - 1)]).logits))
            row = dict(prompt=k, layer=l, head=h, role=_role(rec, it), credit=credit, measured=base - after,       # what the head contributed, as measured by removing it
                       top_share=rec.get("top_source_share"), exact=bool(rec.get("exact")), depth=l / max(1, L - 1))
            rows.append(row); obs.append(row)
        # copy suppression: remove the strongest copier of the answer, watch what the suppressors of the answer write
        cop = [x for x in rows if x["role"] == "copies the answer" and x["credit"] > 0]
        sup = [x for x in rows if x["role"] == "suppresses the answer" and x["credit"] < 0]
        pp = dict(prompt=k, metric=base, n_copy=len(cop), n_suppress=len(sup), copy_total=sum(x["credit"] for x in cop), suppress_total=sum(x["credit"] for x in sup))
        if cop and sup:
            c0 = max(cop, key=lambda x: x["credit"])
            later = [x for x in sup if x["layer"] > c0["layer"]]                 # only heads downstream of the copier can react to it
            if later:
                strong = {(x["layer"], x["head"]) for x in rows}
                ctl = [h for h in range(H) if (c0["layer"], h) not in strong]
                d1, _ = _head_dla(m, task, hooks=[M.head_hook(m, c0["layer"], c0["head"], 0.0, pos=T - 1)])
                before = sum(x["credit"] for x in later)
                after = sum(float(d1[x["layer"], x["head"]]) for x in later)
                # self-repair: the copier is credited with c0.credit but removing it costs only c0.measured; how much of that
                # shortfall is the downstream suppressors writing less against the answer once the copier is gone?
                pp.update(tested=True, suppress_before=before, suppress_after=after, copier=f"{c0['layer']}.{c0['head']}",
                          copier_credit=c0["credit"], copier_measured=c0["measured"], shortfall=c0["credit"] - c0["measured"], suppressor_backoff=after - before)
                if ctl:
                    hc = rng.choice(ctl)
                    d2, _ = _head_dla(m, task, hooks=[M.head_hook(m, c0["layer"], hc, 0.0, pos=T - 1)])
                    pp["suppress_after_control"] = sum(float(d2[x["layer"], x["head"]]) for x in later)
        per_prompt.append(pp)
        if progress and k % 5 == 0:
            progress(k, len(items))

    # ---------------------------------------------------------------- aggregate
    N = len(items)
    by_role = {}
    for role in ROLES:
        xs = [o for o in obs if o["role"] == role]
        if not xs:
            by_role[role] = dict(n=0)
            continue
        ok = [o for o in xs if abs(o["credit"]) > 1e-6]
        if not ok:
            by_role[role] = dict(n=len(xs), share=r(len(xs) / len(obs), 3))
            continue
        conf = [float(o["credit"] * o["measured"] > 0 and abs(o["measured"]) >= 0.5 * abs(o["credit"])) for o in ok]
        refu = [float(o["credit"] * o["measured"] <= 0) for o in ok]
        ratio = sorted(max(-2.0, min(2.0, o["measured"] / o["credit"])) for o in ok)
        by_role[role] = dict(n=len(xs), share=r(len(xs) / len(obs), 3), mean_credit=r(sum(o["credit"] for o in xs) / len(xs), 3),
                             confirmed=r(sum(conf) / len(conf), 3), confirmed_ci=_boot(conf), refuted=r(sum(refu) / len(refu), 3),
                             median_measured_over_credited=r(ratio[len(ratio) // 2], 3), mean_depth=r(sum(o["depth"] for o in xs) / len(xs), 3),
                             median_top_share=r(sorted(o["top_share"] or 0 for o in xs)[len(xs) // 2], 3))
    # stability of a head's role across prompts, against shuffled roles
    heads = {}
    for o in obs:
        heads.setdefault((o["layer"], o["head"]), []).append(o["role"])
    seen = {k: v for k, v in heads.items() if len(v) >= max(3, N // 5)}

    def consistency(groups):
        vals = [max(v.count(x) for x in set(v)) / len(v) for v in groups]
        return sum(vals) / len(vals) if vals else None
    observed = consistency(list(seen.values()))
    shuffled = None
    if seen:
        pool, sizes, rs, sims = [x for v in seen.values() for x in v], [len(v) for v in seen.values()], random.Random(seed), []
        for _ in range(300):
            rs.shuffle(pool)
            it2, groups = iter(pool), []
            for sz in sizes:
                groups.append([next(it2) for _ in range(sz)])
            sims.append(consistency(groups))
        shuffled = sum(sims) / len(sims)
    table = sorted((dict(layer=k[0], head=k[1], seen=len(v), role=max(set(v), key=v.count), consistency=r(max(v.count(x) for x in set(v)) / len(v), 2),
                         mean_credit=r(sum(o["credit"] for o in obs if (o["layer"], o["head"]) == k) / len(v), 3)) for k, v in seen.items()), key=lambda x: -abs(x["mean_credit"]))[:12]
    # copy suppression
    tested = [p for p in per_prompt if p.get("tested")]
    rec_frac = [(p["suppress_after"] - p["suppress_before"]) / abs(p["suppress_before"]) for p in tested if abs(p["suppress_before"]) > 1e-6]
    ctl_frac = [(p["suppress_after_control"] - p["suppress_before"]) / abs(p["suppress_before"]) for p in tested if "suppress_after_control" in p and abs(p["suppress_before"]) > 1e-6]
    sf = [p for p in tested if p["shortfall"] > 0.05]
    explained = sorted(max(-1.0, min(2.0, p["suppressor_backoff"] / p["shortfall"])) for p in sf)
    motif = [float(p["n_copy"] >= 1 and p["n_suppress"] >= 1) for p in per_prompt]
    cs = [(p["copy_total"], p["suppress_total"]) for p in per_prompt if p["n_copy"] and p["n_suppress"]]
    corr = None
    if len(cs) >= 5:
        a, b = torch.tensor([x for x, _ in cs]), torch.tensor([y for _, y in cs])
        if float(a.std()) > 0 and float(b.std()) > 0:
            corr = float(torch.corrcoef(torch.stack([a, b]))[0, 1])
    mean = lambda v: r(sum(v) / len(v), 3) if v else None
    return dict(model=m.info(), n_prompts=N, n_observations=len(obs), model_right=r(right / N, 3), exact_share=r(sum(o["exact"] for o in obs) / len(obs), 3),
                roles=by_role, motif_present=mean(motif), motif_ci=_boot(motif),
                stability=dict(heads=len(seen), observed=r(observed, 3) if observed is not None else None, shuffled=r(shuffled, 3) if shuffled is not None else None, table=table),
                copy_suppression=dict(prompts_tested=len(tested), suppressors_weaken=mean([float(x > 0) for x in rec_frac]), mean_change=mean(rec_frac), change_ci=_boot(rec_frac),
                                      control_mean_change=mean(ctl_frac), control_ci=_boot(ctl_frac), copy_vs_suppress_correlation=r(corr, 3) if corr is not None else None,
                                      shortfall_explained_median=r(explained[len(explained) // 2], 3) if explained else None,
                                      shortfall_explained_pooled=r(sum(p["suppressor_backoff"] for p in sf) / sum(p["shortfall"] for p in sf), 3) if sf else None,
                                      shortfall_ci=_boot([p["suppressor_backoff"] / p["shortfall"] for p in sf]) if sf else [None, None],
                                      cases=[dict(copier=p["copier"], credit=r(p["copier_credit"], 3), measured=r(p["copier_measured"], 3), backoff=r(p["suppressor_backoff"], 3)) for p in tested][:40]),
                observations=[dict(p=o["prompt"], l=o["layer"], h=o["head"], role=ROLES.index(o["role"]), c=r(o["credit"], 3), m=r(o["measured"], 3)) for o in obs],
                example=items[0]["prompt"])
