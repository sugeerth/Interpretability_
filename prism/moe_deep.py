"""Mixture-of-experts, one level deeper: who routes a word to an expert, and what routing changes.

Four measurements, each exact or tested against a control:

``router_attribution`` - an expert is chosen because its router score beats the others. The router reads the
residual stream through a normalisation; freezing that normalisation's scale (as direct logit attribution does for
the final norm) makes the score a sum over every part upstream: the embedding, each head up to and including this
layer, and each earlier feed-forward layer. The sum is checked against the router's own score. The same split is
given for the *margin* that decides selection: this expert's score minus the best expert that was not chosen.

``reaction_split`` - when a part upstream is removed and an expert writes less, is that because the expert was
given less weight by the router (routing) or because it computed something different (computation)? With w the
routing weight and f the expert's unweighted output: w·f changes by Δw·f_before + w_after·Δf, exactly.

``routing_consistency`` - is the expert chosen for the answer-writing word a property of the task? Over many
prompts, the overlap (Jaccard) of the chosen experts at the last word, against the overlap at another position in
the same prompts and against chance for k of E.

``checkpoint_diff`` - between two checkpoints of one MoE model (base and instruct), how much each expert and each
router moved, read tensor by tensor from the files so neither model needs loading.
"""
from __future__ import annotations

import random

import torch

from .backend import WhiteBoxModel, _first
from .methods import Task, r


def _router_input_norm(m: WhiteBoxModel, layer: int):
    return _first(m.blocks[layer], ["post_attention_layernorm", "ln_2", "post_attn_norm", "ffn_norm"])


def router_attribution(m: WhiteBoxModel, task: Task, layer: int, expert: int, pos: int = -1, hooks=(), top: int = 8) -> dict:
    c = m.forward(task.ids, hooks=hooks, cache=["resid_pre", "attn_out", "mlp_out", "z", "moe"])
    L = m.n_layers
    comps, names = [c.resid_pre[0][0, pos]], ["embedding"]
    for l in range(layer + 1):
        ho = m.head_outputs(c, l)[0, pos]                            # [H, d]
        for h in range(m.n_heads):
            comps.append(ho[h]); names.append(f"head {l}.{h}")
        bias = c.attn_out[l][0, pos] - ho.sum(0)                     # an output bias, if the layer has one
        if float(bias.abs().max()) > 1e-6:
            comps.append(bias); names.append(f"attention bias {l}")
        if l < layer:
            comps.append(c.mlp_out[l][0, pos]); names.append(f"{'experts' if m.is_moe else 'feed-forward'} {l}")
    X = torch.stack(comps).float()                                   # [N, d], in the scaled residual space
    resid = X.sum(0)
    x = resid
    norm = _router_input_norm(m, layer)
    y = norm(x[None].to(next(norm.parameters()).dtype))[0].float() if norm is not None else x
    scale = torch.where(x.abs() > 1e-9, y / x, torch.zeros_like(y))   # frozen normalisation: y = x * scale, elementwise
    Wr = m._router(m.blocks[layer]).weight.float()                   # [E, d]
    logits_true = c.moe[layer]["logits"][0, pos].float()
    per = (X * scale) @ Wr.T                                         # [N, E]
    logits = per.sum(0)
    chosen = c.moe[layer]["index"][0, pos].tolist()
    weights = c.moe[layer]["weights"][0, pos].tolist()
    others = [e for e in range(m.n_experts) if e not in chosen]
    rival = max(others, key=lambda e: float(logits_true[e])) if others else None
    margin = per[:, expert] - (per[:, rival] if rival is not None else 0)
    order = margin.abs().argsort(descending=True)[:top].tolist()
    err = float((logits - logits_true).abs().max() / (logits_true.abs().max() + 1e-9))
    return dict(layer=layer, expert=expert, chosen=expert in chosen, routing_weight=r(weights[chosen.index(expert)], 4) if expert in chosen else 0.0,
                score=r(float(logits_true[expert]), 3), rival=rival, rival_score=r(float(logits_true[rival]), 3) if rival is not None else None,
                margin=r(float(logits_true[expert] - (logits_true[rival] if rival is not None else 0)), 3), exact=err < 1e-2, error=r(err, 5),
                parts=[dict(name=names[i], score=r(float(per[i, expert]), 3), margin=r(float(margin[i]), 3)) for i in order],
                by_layer=r([float(sum(margin[i] for i, n in enumerate(names) if (n.startswith(f"head {l}.") or n == f"attention bias {l}" or n == f"{'experts' if m.is_moe else 'feed-forward'} {l}"))) for l in range(layer + 1)], 3),
                embedding=r(float(margin[0]), 3))


def _expert_write(m: WhiteBoxModel, task: Task, layer: int, expert: int, d: torch.Tensor, hooks=()) -> tuple:
    """(routing weight, unweighted output projected on d) of one expert at the last position."""
    c = m.forward(task.ids, hooks=hooks, cache=["neurons", "moe", "resid_pre"])
    idx, w = c.moe[layer]["index"][0, -1].tolist(), c.moe[layer]["weights"][0, -1].tolist()
    de = m.d_expert
    n = c.neurons[layer][0, -1, expert * de:(expert + 1) * de].float()
    P = m.mlp_proj_matrix(layer)[expert * de:(expert + 1) * de].float()
    sc = c.mlp_scale[layer][0, -1].float() if c.mlp_scale and c.mlp_scale[layer] is not None else 1.0
    weighted = float(((n @ P) * sc * m.resid_mult) @ d)
    if expert not in idx:
        return 0.0, 0.0, weighted
    g = w[idx.index(expert)]
    return g, weighted / g if g > 1e-9 else 0.0, weighted


def reaction_split(m: WhiteBoxModel, task: Task, layer: int, expert: int, hooks: list) -> dict:
    """How an expert's write onto the answer changes when ``hooks`` are applied, split into routing and computation."""
    c = m.forward(task.ids, cache=["resid_pre"])
    d, _ = m.unembed_dir(c.resid_final[0, -1], task.readout_weights(c.logits[0, -1]))
    d = d.float()
    g0, f0, w0 = _expert_write(m, task, layer, expert, d)
    g1, f1, w1 = _expert_write(m, task, layer, expert, d, hooks)
    if g0 == 0:
        return dict(available=False)
    routing = (g1 - g0) * f0
    computation = g1 * (f1 - f0)
    return dict(available=True, write_before=r(w0, 3), write_after=r(w1, 3), change=r(w1 - w0, 3), routing_part=r(routing, 3), computation_part=r(computation, 3),
                weight_before=r(g0, 4), weight_after=r(g1, 4), still_chosen=g1 > 0, exact=abs(routing + computation - (w1 - w0)) < 1e-3 * max(1.0, abs(w1 - w0)))


def routing_consistency(m: WhiteBoxModel, tasks: list) -> dict:
    sets_last, sets_other = [[] for _ in range(m.n_layers)], [[] for _ in range(m.n_layers)]
    for t in tasks:
        c = m.forward(t.ids, cache=["moe"])
        for l in range(m.n_layers):
            sets_last[l].append(set(c.moe[l]["index"][0, -1].tolist()))
            sets_other[l].append(set(c.moe[l]["index"][0, t.ids.shape[1] // 2].tolist()))

    def jacc(ss):
        v = [len(a & b) / len(a | b) for i, a in enumerate(ss) for b in ss[i + 1:]]
        return sum(v) / len(v) if v else None
    k, E = m.top_k, m.n_experts
    # expected Jaccard of two random k-subsets of E (approximation via expected overlap)
    exp_overlap = k * k / E
    chance = exp_overlap / (2 * k - exp_overlap)
    last, other = [jacc(s) for s in sets_last], [jacc(s) for s in sets_other]
    n = len(tasks)
    steady = []
    for l in range(m.n_layers):
        cnt = {}
        for s in sets_last[l]:
            for e in s:
                cnt[e] = cnt.get(e, 0) + 1
        steady.append([dict(expert=e, share=r(v / n, 2)) for e, v in sorted(cnt.items(), key=lambda x: -x[1]) if v / n >= 0.8])
    return dict(n_prompts=n, chance=r(chance, 3), last=r(last, 3), other=r(other, 3), steady=steady,
                mean_last=r(sum(last) / len(last), 3), mean_other=r(sum(other) / len(other), 3))


def checkpoint_diff(repo_a: str, repo_b: str) -> dict:
    """Relative change of every router and every expert between two checkpoints with the same tensor names."""
    import glob
    import os
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    files = {}
    for repo in (repo_a, repo_b):
        root = snapshot_download(repo, allow_patterns=["*.safetensors", "*.json"])
        files[repo] = sorted(glob.glob(os.path.join(root, "*.safetensors")))
    where = {}
    for f in files[repo_b]:
        with safe_open(f, "pt") as h:
            for k in h.keys():
                where[k] = f
    routers, experts, attn = {}, {}, {}
    for fa in files[repo_a]:
        with safe_open(fa, "pt") as ha:
            for k in ha.keys():
                if k not in where:
                    continue
                parts = k.split(".")
                layer = next((int(p) for p in parts if p.isdigit()), None)
                if layer is None:
                    continue
                kind = "router" if "router" in k else "expert" if ("input_linear" in k or "output_linear" in k or "experts" in k) else "attention" if ("attn" in k or "attention" in k) else None
                if kind is None:
                    continue
                a = ha.get_tensor(k).float()
                with safe_open(where[k], "pt") as hb:
                    b = hb.get_tensor(k).float()
                if kind == "router":
                    routers[layer] = float((b - a).norm() / (a.norm() + 1e-12))
                elif kind == "attention":
                    attn.setdefault(layer, [0.0, 0.0])
                    attn[layer][0] += float((b - a).pow(2).sum()); attn[layer][1] += float(a.pow(2).sum())
                elif a.dim() == 3:                                        # [E, ., .]: one slice per expert
                    num = (b - a).pow(2).flatten(1).sum(1)
                    den = a.pow(2).flatten(1).sum(1)
                    cur = experts.setdefault(layer, [torch.zeros_like(num), torch.zeros_like(den)])
                    cur[0] += num; cur[1] += den
    L = max(list(routers) + list(experts) + [0]) + 1
    exp = {l: (v[0] / v[1].clamp_min(1e-12)).sqrt() for l, v in experts.items()}
    return dict(a=repo_a, b=repo_b, layers=L,
                router=[r(routers.get(l), 4) for l in range(L)],
                attention=[r((attn[l][0] / max(attn[l][1], 1e-12)) ** 0.5, 4) if l in attn else None for l in range(L)],
                expert_mean=[r(float(exp[l].mean()), 4) if l in exp else None for l in range(L)],
                expert_max=[r(float(exp[l].max()), 4) if l in exp else None for l in range(L)],
                expert_grid=[r(exp[l], 4) if l in exp else None for l in range(L)])


# ------------------------------------------------------------- what the router keys on (measures from the literature)
ROUTING_TEXTS = [
    "The cat sat on the mat and the dog slept by the door.", "In 1969, the first astronauts walked on the Moon.", "def area(r):\n    return 3.14 * r * r",
    "She opened the box, and inside was a small silver key.", "Prices rose by 4.2 percent in March, the highest in a decade.", "for i in range(10):\n    print(i * 2)",
    "Paris is the capital of France, and Rome is the capital of Italy.", "He said the meeting would start at 9 and end by noon.", "The function returns the sum of the list.",
    "If the temperature drops below zero, the water will freeze.", "Mary gave John the book, and John thanked her.", "SELECT id, name FROM users WHERE age > 30;",
    "The river flows north through the valley to the sea.", "We need 3 eggs, 2 cups of flour and a pinch of salt.", "import numpy as np\nx = np.zeros(5)",
    "The old house on the hill was empty for years.", "Why did the stock fall after the report was released?", "The theorem holds for every prime number greater than 2.",
    "Anna and Tom walked to the park, and Tom bought ice cream.", "The patient was given 5 mg of the drug twice a day.", "class Point:\n    def __init__(self, x, y):\n        self.x = x",
    "In the morning the birds sing, and in the evening they rest.", "The court ruled that the contract was not valid.", "The 3 largest cities are Tokyo, Delhi and Shanghai.",
    "Turn left at the station, then walk two blocks to the bank.", "The model was trained on 2 trillion tokens of text.", "Water boils at 100 degrees at sea level.",
    "The king and the queen sat on the throne in the great hall.", "x = [1, 2, 3]\ny = [a * a for a in x]", "The story ends when the hero returns home.",
]


def _kind(tok: str) -> str:
    t = tok.strip()
    if not t:
        return "space"
    if any(ch.isdigit() for ch in t):
        return "number"
    if not any(ch.isalnum() for ch in t):
        return "punctuation"
    if t[0].isupper():
        return "capitalised"
    return "word" if tok[:1] in (" ", "Ġ", "▁") else "word piece"


def routing_stats(m: WhiteBoxModel, texts: list = ROUTING_TEXTS, top_tokens: int = 8) -> dict:
    """Router behaviour over a mixed corpus, as measured in OpenMoE, the Mixtral report, OLMoE and the 2024 part-of-speech
    study, plus an expert logit lens: per layer, how much of an expert choice the token alone fixes, how often
    neighbouring words share their top expert, which experts fire together, whether the kind of word can be read from
    the choice, and how concentrated routing mass is."""
    L, E, k = m.n_layers, m.n_experts, m.top_k
    toks, ids, sets, top1, mass = [], [], [[] for _ in range(L)], [[] for _ in range(L)], [torch.zeros(E) for _ in range(L)]
    out_sum, out_n = [torch.zeros(E, m.d_model) for _ in range(L)], [torch.zeros(E) for _ in range(L)]
    de = m.d_expert
    for t in texts:
        x = m.encode(t)
        c = m.forward(x, cache=["moe", "neurons"])
        st = m.str_tokens(x)
        for p in range(x.shape[1]):
            toks.append(st[p]); ids.append(int(x[0, p]))
        for l in range(L):
            idx, w = c.moe[l]["index"][0], c.moe[l]["weights"][0]
            P = m.mlp_proj_matrix(l).float().view(E, de, -1)
            for p in range(x.shape[1]):
                s = idx[p].tolist(); sets[l].append(set(s)); top1[l].append(s[int(w[p].argmax())])
                mass[l][idx[p]] += w[p].float()
                n = c.neurons[l][0, p].float().view(E, de)
                for j, e in enumerate(s):
                    out_sum[l][e] += (n[e] @ P[e]) / max(float(w[p, j]), 1e-9); out_n[l][e] += 1
    N = len(toks)
    jac = lambda a, b: len(a & b) / len(a | b)
    exp_overlap = k * k / E
    chance = exp_overlap / (2 * k - exp_overlap)
    pos_of = {}
    for i, t in enumerate(ids):
        pos_of.setdefault(t, []).append(i)
    repeated = {t: v for t, v in pos_of.items() if len(v) >= 3}
    rng = random.Random(0)
    kinds = [_kind(t) for t in toks]
    classes = sorted(set(kinds))
    out = dict(n_tokens=N, n_texts=len(texts), n_repeated_tokens=len(repeated), chance=r(chance, 3), layers=[])
    for l in range(L):
        S = sets[l]
        same = [jac(S[a], S[b]) for v in repeated.values() for i, a in enumerate(v) for b in v[i + 1:]]
        diff = [jac(S[a], S[b]) for a, b in ((rng.randrange(N), rng.randrange(N)) for _ in range(2000)) if ids[a] != ids[b]]
        rep = sum(top1[l][i] == top1[l][i + 1] for i in range(N - 1)) / (N - 1)
        u = torch.bincount(torch.tensor(top1[l]), minlength=E).float() / N
        rep_chance = float((u * u).sum())
        M_ = torch.zeros(N, E)
        for i, s in enumerate(S):
            M_[i, list(s)] = 1
        co = M_.T @ M_ / N
        p = M_.mean(0)
        lift = co / (p[:, None] * p[None, :]).clamp_min(1e-9)
        off = lift[~torch.eye(E, dtype=torch.bool)]
        # part of speech from the expert set: nearest class centroid, leave-one-out
        lab = torch.tensor([classes.index(x) for x in kinds])
        cent = torch.stack([M_[lab == c].sum(0) for c in range(len(classes))])
        cnt = torch.bincount(lab, minlength=len(classes)).float()
        loo = (cent[lab] - M_) / (cnt[lab] - 1).clamp_min(1)[:, None]
        cent_all = cent / cnt.clamp_min(1)[:, None]
        scores = M_ @ cent_all.T
        scores[torch.arange(N), lab] = (M_ * loo).sum(1)
        pos_acc = float((scores.argmax(1) == lab).float().mean())
        massn = mass[l] / mass[l].sum()
        mean_out = out_sum[l] / out_n[l].clamp_min(1)[:, None]
        lens = m.lens(mean_out[None].to(next(m.model.parameters()).dtype))[0].float()
        busiest = massn.argsort(descending=True)[:3].tolist()
        out["layers"].append(dict(layer=l, same_token=r(sum(same) / len(same), 3) if same else None, different_tokens=r(sum(diff) / len(diff), 3),
                                  consecutive=r(rep, 3), consecutive_chance=r(rep_chance, 3), pos_accuracy=r(pos_acc, 3),
                                  pos_majority=r(float(cnt.max() / cnt.sum()), 3), coactivation_max=r(float(off.max()), 2), coactivation_low=r(float((off < 0.5).float().mean()), 3),
                                  top3_mass=r(float(massn.sort(descending=True).values[:3].sum()), 3), mass_entropy=r(float(-(massn * massn.clamp_min(1e-12).log()).sum() / torch.log(torch.tensor(float(E)))), 3),
                                  busiest=[dict(expert=e, mass=r(float(massn[e]), 3), promotes=[m.tok.decode([int(t)]) for t in lens[e].topk(top_tokens).indices]) for e in busiest],
                                  coactivation=r(lift, 2) if l in (0, L // 2, L - 2, L - 1) else None))
    out["classes"] = classes
    out["class_share"] = {c: r(kinds.count(c) / N, 3) for c in classes}
    return out


# --------------------------------------------------------------------------------- causal tests (the 2026 audits)
def _spearman(a: list, b: list):
    if len(a) < 3:
        return None
    ra = torch.tensor(a).argsort().argsort().float(); rb = torch.tensor(b).argsort().argsort().float()
    if float(ra.std()) == 0 or float(rb.std()) == 0:
        return None
    return float(torch.corrcoef(torch.stack([ra, rb]))[0, 1])


def causal_audit(m: WhiteBoxModel, tasks: list, layers: list, usage: dict | None = None) -> dict:
    """Do observational expert statistics predict what removing the expert does? For every expert chosen at the last
    word in ``layers``: its routing weight, its direct write onto the answer, how often it is used on ordinary text
    (``usage[layer][expert]``) and the size of its output; against the measured change in the answer score when the
    expert is removed at that layer. Reports rank correlation and top-10 overlap per metric, pooled over prompts."""
    from .moe import expert_hook
    rows = []
    for ti, t in enumerate(tasks):
        c = m.forward(t.ids, cache=["moe", "neurons", "resid_pre"])
        base = float(t.metric(c.logits))
        d, _ = m.unembed_dir(c.resid_final[0, -1], t.readout_weights(c.logits[0, -1]))
        de = m.d_expert
        for l in layers:
            idx, w = c.moe[l]["index"][0, -1].tolist(), c.moe[l]["weights"][0, -1].tolist()
            P = m.mlp_proj_matrix(l).float().view(m.n_experts, de, -1)
            n = c.neurons[l][0, -1].float().view(m.n_experts, de)
            sc = c.mlp_scale[l][0, -1].float() if c.mlp_scale and c.mlp_scale[l] is not None else 1.0
            for e, g in zip(idx, w):
                outv = (n[e] @ P[e]) * sc * m.resid_mult
                after = float(t.metric(m.forward(t.ids, hooks=[expert_hook(l, e)]).logits))
                rows.append(dict(t=ti, layer=l, expert=e, weight=g, direct=float(outv @ d.float()), norm=float(outv.norm()),
                                 usage=(usage or {}).get(l, {}).get(e), effect=base - after))
    metrics = ["weight", "direct", "norm"] + (["usage"] if usage else [])
    eff = [abs(x["effect"]) for x in rows]
    out = dict(n=len(rows), prompts=len(tasks), layers=layers, metrics={})
    top_c = set(sorted(range(len(rows)), key=lambda i: -eff[i])[:max(10, len(rows) // 20)])
    for mt in metrics:
        vals = [abs(x[mt]) if mt == "direct" else (x[mt] if x[mt] is not None else 0.0) for x in rows]
        top_m = set(sorted(range(len(rows)), key=lambda i: -vals[i])[:len(top_c)])
        out["metrics"][mt] = dict(spearman=r(_spearman(vals, eff), 3), top_overlap=r(len(top_m & top_c) / len(top_c), 3))
    sgn = [x for x in rows if abs(x["direct"]) > 1e-6 and abs(x["effect"]) > 1e-6]
    out["direct_sign_agreement"] = r(sum((x["direct"] > 0) == (x["effect"] > 0) for x in sgn) / max(1, len(sgn)), 3)
    out["share_negligible"] = r(sum(abs(x["effect"]) < 0.05 for x in rows) / len(rows), 3)
    out["points"] = [dict(l=x["layer"], e=x["expert"], w=r(x["weight"], 3), d=r(x["direct"], 3), f=r(x["effect"], 3)) for x in rows]
    return out


def force_expert(layer: int, expert: int, pos: int = -1):
    """Hook that routes the word at ``pos`` to ``expert`` at ``layer``, replacing its weakest chosen expert and giving it
    that expert's weight (steering in the style of SteerMoE). Returns a function to register on the router module."""
    def f(mod, args, res):
        logits, w, idx = res
        row = pos if pos >= 0 else idx.shape[0] + pos
        if (idx[row] == expert).any():
            return res
        idx = idx.clone(); j = int(w[row].argmin()); idx[row, j] = expert
        return logits, w, idx
    return f


def steering(m: WhiteBoxModel, tasks: list, layer: int, expert: int) -> dict:
    """Remove the expert, or force it in where it was not chosen, and measure the answer's probability."""
    from .moe import expert_hook
    router = m._router(m.blocks[layer])
    res = dict(layer=layer, expert=expert, removed=[], forced=[])
    for t in tasks:
        p = lambda lg: float(lg[0, -1].softmax(-1)[list(t.targets)].sum())
        base = m.forward(t.ids).logits
        chosen = expert in m.forward(t.ids, cache=["moe"]).moe[layer]["index"][0, -1].tolist()
        if chosen:
            res["removed"].append((p(base), p(m.forward(t.ids, hooks=[expert_hook(layer, expert)]).logits)))
        else:
            h = router.register_forward_hook(force_expert(layer, expert))
            try:
                res["forced"].append((p(base), p(m.forward(t.ids).logits)))
            finally:
                h.remove()
    for k in ("removed", "forced"):
        v = res[k]
        res[k] = dict(n=len(v), p_before=r(sum(a for a, _ in v) / len(v), 3) if v else None, p_after=r(sum(b for _, b in v) / len(v), 3) if v else None)
    return res
