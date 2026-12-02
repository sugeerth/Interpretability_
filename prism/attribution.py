"""Attribution, checked: several ways of crediting the input tokens, each scored against measurements.

Attribution methods disagree, and none is right by construction. ``attribution_suite`` runs them
side by side on one prompt and grades every one of them twice:

* **agreement** with the exact per-token effect (each token swapped for neutral words, model re-run);
* a **deletion test**: remove the tokens a method ranks highest, one more at a time, and measure how
  fast the answer collapses, against random orderings.

It also returns the **relevance flow**: how much of the answer is carried by each position at each
layer, computed with the relevance-propagation gradient rules (see ``WhiteBoxModel.relevance_rules``)
and with plain gradients. Under the rules the per-layer totals should stay equal to the model's
output ("conservation"); how far each variant drifts is reported per layer.
"""
from __future__ import annotations

import torch

from .backend import WhiteBoxModel
from .methods import NEUTRAL, Task, input_attribution, r

EXACT = "token swap (exact)"


def _rank(x: torch.Tensor) -> torch.Tensor:
    return x.argsort().argsort().float()


def _corr(a: torch.Tensor, b: torch.Tensor):
    if a.numel() < 3 or float(a.std()) == 0 or float(b.std()) == 0:
        return None
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def relevance_flow(m: WhiteBoxModel, task: Task, rules: bool = True) -> dict:
    """[layer][position] share of the metric carried by the residual stream there: activation · gradient."""
    c = m.forward(task.ids, cache=["resid_pre"], grad=True, rules=rules)
    val = task.metric(c.logits).sum()
    states = c.resid_pre + [c.resid_final]
    grads = torch.autograd.grad(val, states + [c.embeds])
    rows = torch.stack([(s * g).sum(-1)[0] for s, g in zip(states, grads[:-1])]).detach()          # [L+1,T]
    full = float(val.detach())
    return dict(grid=rows, totals=rows.sum(1), metric=full, input=(c.embeds * grads[-1]).sum(-1)[0].detach(),
                grad_norm=grads[-1].norm(dim=-1)[0].detach())


def attribution_suite(m: WhiteBoxModel, task: Task, ia: dict | None = None, max_delete: int = 5, n_random: int = 8, seed: int = 0) -> dict:
    ia = ia or input_attribution(m, task)
    ids, T = task.ids, task.ids.shape[1]
    bos = getattr(m.tok, "bos_token_id", None)
    live = [i for i in range(T) if int(ids[0, i]) != bos]
    flow_r, flow_g = relevance_flow(m, task, True), relevance_flow(m, task, False)
    full = flow_g["metric"]
    exact = torch.tensor([x or 0.0 for x in ia["replacement"]])
    methods = {
        EXACT: exact,
        "relevance propagation": flow_r["input"].cpu(),
        "integrated gradients": torch.tensor([x or 0.0 for x in ia["integrated_gradients"]]),
        "gradient × input": torch.tensor([x or 0.0 for x in ia["grad_x_input"]]),
        "gradient size (unsigned)": flow_g["grad_norm"].cpu(),
    }
    about = {
        EXACT: "Swap the token for neutral words and re-run the model. Slow but a direct measurement; the reference for the others.",
        "relevance propagation": "One backward pass in which normalisation, attention patterns and activation slopes are held fixed, so credit is passed down layer by layer without leaking.",
        "integrated gradients": "Average the gradient along a path from an uninformative input to the real one. Fails its own check on some models: see its completeness error.",
        "gradient × input": "One plain backward pass. Cheap, and noisy in deep models.",
        "gradient size (unsigned)": "How sensitive the answer is to each token, without direction. A common saliency map.",
    }
    neutral = m.token_id(NEUTRAL[0])
    K = max(1, min(max_delete, len(live) - 1))

    def deletion(order: list) -> list:
        batch = ids.repeat(K, 1)
        for k in range(K):
            for i in order[:k + 1]:
                batch[k, i] = neutral
        return [float(v) for v in task.metric(m.forward(batch).logits)]

    g = torch.Generator().manual_seed(seed)
    rand = torch.tensor([deletion([live[j] for j in torch.randperm(len(live), generator=g).tolist()]) for _ in range(n_random)])
    rand_curve = rand.mean(0)
    area = lambda curve: sum(full - v for v in curve) / (len(curve) * (abs(full) or 1.0))            # mean share of the answer removed
    rand_area = float(sum(area(c.tolist()) for c in rand) / n_random)
    strong = [i for i in live if abs(float(exact[i])) >= 0.1 * float(exact.abs().max() or 1.0)]
    idx = torch.tensor(live)
    board = []
    for name, s in methods.items():
        order = sorted(live, key=lambda i: -float(s[i]))                     # most supporting first
        curve = deletion(order)
        top = set(sorted(live, key=lambda i: -abs(float(s[i])))[:3])
        ref_top = set(sorted(live, key=lambda i: -abs(float(exact[i])))[:3])
        unsigned = name.endswith("(unsigned)")
        a, b = (s[idx].abs(), exact[idx].abs()) if unsigned else (s[idx], exact[idx])
        board.append(dict(
            method=name, about=about[name], scores=r(s), signed=not unsigned,
            rank_agreement=None if name == EXACT else r(_corr(_rank(a), _rank(b)), 3),
            correlation=None if name == EXACT else r(_corr(a, b), 3),
            top3_overlap=len(top & ref_top),
            sign_agreement=None if unsigned or name == EXACT or not strong else r(sum((float(s[i]) > 0) == (float(exact[i]) > 0) for i in strong) / len(strong), 2),
            deletion_curve=r(curve), deletion_score=r(area(curve), 3), deleted=[int(i) for i in order[:K]],
            passes=4 * len(live) if name == EXACT else {"relevance propagation": 1, "gradient × input": 1, "gradient size (unsigned)": 1}.get(name, ia.get("steps")),
        ))
    best = max((b for b in board if b["method"] != EXACT), key=lambda b: (b["deletion_score"], b["rank_agreement"] or -1))

    def flow(f):
        tot = f["totals"]
        ref = float(flow_r["totals"][-1])        # what the final residual state reads out to (the output, less any final-norm bias)
        drift = (tot - ref).abs() / (abs(ref) or 1.0)
        return dict(grid=r(f["grid"], 3), totals=r(tot, 3), reference=r(ref),
                    conservation_error=r(float(drift.max()), 3), mean_conservation_error=r(float(drift.mean()), 3))
    fr, fg = flow(flow_r), flow(flow_g)
    grid = flow_r["grid"]
    hand = next((l for l in range(grid.shape[0]) if int(grid[l].abs().argmax()) == T - 1), None)      # first layer where the last position holds the most
    return dict(metric=r(full), tokens=m.str_tokens(ids), methods=board, random_deletion_curve=r(rand_curve), random_deletion_score=r(rand_area, 3),
                deleted_per_step=K, neutral=m.tok.decode([neutral]), best=best["method"],
                ig_relative_error=ia.get("ig_relative_error"),
                flow=dict(relevance=fr, gradient=fg, handover_layer=hand,
                          peak=[dict(layer=l, pos=int(grid[l].abs().argmax()), token=m.tok.decode([int(ids[0, int(grid[l].abs().argmax())])]),
                                     share=r(float(grid[l].abs().max() / (grid[l].abs().sum() or 1.0)), 3)) for l in range(grid.shape[0])]))


def neuron_to_prediction(m: WhiteBoxModel, task: Task, neurons: list, top_tokens: int = 6) -> list:
    """Follow single neurons all the way to the prediction.

    For each ``{layer, index}``: its activation at the final position, the push its output weights give
    each of the model's leading candidate tokens (activation × weight, read through the final norm at its
    actual scale), and the *measured* change in each candidate's probability when the neuron alone is
    switched off. The first is the neuron's direct line to the output; the second also includes whatever
    later layers do with it, so the two can differ."""
    from .backend import Hook
    c = m.forward(task.ids, cache=["neurons", "resid_pre"])
    base = c.logits[0, -1]
    p0 = base.softmax(-1)
    cand = p0.topk(top_tokens).indices.tolist()
    for t in list(task.targets) + list(task.contrasts):
        if t not in cand:
            cand.append(t)
    out = []
    for n in neurons:
        l, i = n["layer"], n["index"]
        act = float(c.neurons[l][0, -1, i])
        w = m.mlp_proj_matrix(l)[i] * (c.mlp_scale[l][0, -1] if c.mlp_scale and c.mlp_scale[l] is not None else 1.0) * m.resid_mult
        direct = []
        for t in cand:
            d, _ = m.unembed_dir(c.resid_final[0, -1], {t: 1.0})
            direct.append(act * float(w @ d))
        mean_push = sum(direct) / len(direct)

        def off(x, i=i):
            x = x.clone(); x[:, -1, i] = 0; return x
        lg = m.forward(task.ids, hooks=[Hook("neurons", l, off)]).logits
        p1 = lg[0, -1].softmax(-1)
        metric0, metric1 = float(task.metric(c.logits)), float(task.metric(lg))
        out.append(dict(layer=l, index=i, activation=r(act), **({"expert": i // m.d_expert, "unit": i % m.d_expert} if m.is_moe else {}),
                        tokens=[dict(token=m.tok.decode([t]), is_target=t in task.targets, is_contrast=t in task.contrasts,
                                     direct_push=r(dp - mean_push, 3), p_before=r(float(p0[t]), 4), p_without=r(float(p1[t]), 4)) for t, dp in zip(cand, direct)],
                        metric_before=r(metric0), metric_without=r(metric1), measured_effect=r(metric0 - metric1),
                        direct_effect=n.get("dla"), top_before=m.tok.decode([int(p0.argmax())]), top_without=m.tok.decode([int(p1.argmax())])))
    return out

