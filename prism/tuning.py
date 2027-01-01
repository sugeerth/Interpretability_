"""Watch a model being tuned: LoRA fine-tuning and reinforcement learning on a tool-choice task, step by step.

Low-rank adapters (LoRA: W + (alpha/r) B A, only A and B trained) are attached to the attention query and value
projections and, on mixture-of-experts models, to the routers. The same adapters are then trained two ways from the
same start:

* **supervised**: cross-entropy toward the correct tool;
* **reinforcement**: the model samples a tool, gets reward 1 if it is the right one, and the sampled choice is made
  more or less likely by reward minus a running baseline (REINFORCE).

At every checkpoint the tracer records what an engineer would want to know afterwards:

* **behaviour** on held-out requests: accuracy, hit@1 and hit@2 (is the right tool among the top K), mean reciprocal
  rank, and per tool the precision, recall, false positives (called when another tool was right) and false negatives;
* **weights**: how large each adapter's update is relative to the weight it modifies, per layer and per kind
  (query, value, router), and its effective rank;
* **routing**: how many of the experts chosen at the deciding position changed;
* **where the repair sits**: for requests that started wrong, the per-layer push toward the right tool before and now;
* **which requests flipped**: fixed, broken, still wrong.
"""
from __future__ import annotations

import math
import random

import torch
from torch import nn
from torch.nn.utils import parametrize

from . import methods as M
from .backend import WhiteBoxModel
from .methods import Task, r
from .reader import NAMES, build_dataset
from .toolmap import _first_tokens, _with_history, render


class LoRA(nn.Module):
    def __init__(self, shape, rank: int = 4, alpha: float = 8.0, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.A = nn.Parameter(torch.randn(rank, shape[1], generator=g) / math.sqrt(shape[1]))
        self.B = nn.Parameter(torch.zeros(shape[0], rank))
        self.scale = alpha / rank

    def delta(self) -> torch.Tensor:
        return self.scale * self.B @ self.A

    def forward(self, W):
        return W + self.delta().to(W.dtype)


def attach_lora(m: WhiteBoxModel, rank: int = 4, alpha: float = 8.0, kinds=("q_proj", "v_proj"), routers: bool = True) -> list:
    """Returns [{layer, kind, module, adapter, base_norm}]. Base weights stay frozen."""
    out = []
    for l, b in enumerate(m.blocks):
        att = m._attn(b)
        mods = [(k, getattr(att, k)) for k in kinds if isinstance(getattr(att, k, None), nn.Linear)]
        if routers and m.is_moe:
            mods.append(("router", m._router(b)))
        for kind, mod in mods:
            ad = LoRA(mod.weight.shape, rank, alpha, seed=1000 * l + len(out))
            base = float(mod.weight.detach().norm())
            parametrize.register_parametrization(mod, "weight", ad, unsafe=True)
            mod.parametrizations.weight.original.requires_grad_(False)
            out.append(dict(layer=l, kind=kind, module=mod, adapter=ad, base_norm=base))
    return out


def detach_lora(adapters: list) -> None:
    for a in adapters:
        parametrize.remove_parametrizations(a["module"], "weight", leave_parametrized=False)


def _weights(adapters: list, L: int) -> dict:
    kinds = sorted({a["kind"] for a in adapters})
    grid = {k: [0.0] * L for k in kinds}
    ranks = {k: [0.0] * L for k in kinds}
    for a in adapters:
        d = a["adapter"].delta().detach()
        grid[a["kind"]][a["layer"]] = float(d.norm()) / a["base_norm"]
        sv = torch.linalg.svdvals(d)
        ranks[a["kind"]][a["layer"]] = float(sv.sum() ** 2 / (sv.pow(2).sum() + 1e-12)) if float(sv.sum()) > 0 else 0.0   # participation ratio
    return dict(relative_update={k: r(v, 5) for k, v in grid.items()}, effective_rank={k: r(v, 2) for k, v in ranks.items()},
                total={k: r(sum(v), 4) for k, v in grid.items()})


def _prep(m: WhiteBoxModel, data: list) -> list:
    return [render(m, _with_history(e["user"], e["done"]))[0] for e in data]


def evaluate(m: WhiteBoxModel, data: list, ids: list, first: list, routes: bool = True) -> dict:
    ti = {n: i for i, n in enumerate(NAMES)}
    scores, route, per_layer = [], [], []
    for e, x in zip(data, ids):
        c = m.forward(x, cache=["moe"] if (routes and m.is_moe) else [])
        scores.append(torch.stack([c.logits[0, -1, t] for t in first]).float())
        if routes and m.is_moe:
            route.append([sorted(c.moe[l]["index"][0, -1].tolist()) for l in range(m.n_layers)])
    S = torch.stack(scores)
    y = torch.tensor([ti[e["now"]] for e in data])
    pred = S.argmax(-1)
    rank = (S.argsort(-1, descending=True) == y[:, None]).float().argmax(-1)          # 0 = top
    tools = []
    for i, n in enumerate(NAMES):
        tp, fp, fn = int(((pred == i) & (y == i)).sum()), int(((pred == i) & (y != i)).sum()), int(((pred != i) & (y == i)).sum())
        tools.append(dict(tool=n, precision=r(tp / (tp + fp), 3) if tp + fp else None, recall=r(tp / (tp + fn), 3) if tp + fn else None,
                          false_positives=fp, false_negatives=fn, called=tp + fp, should=tp + fn))
    groups = {}
    for g in ("single", "step1", "step2"):
        ix = [i for i, e in enumerate(data) if e["kind"] == g]
        if ix:
            groups[g] = r(float((pred[ix] == y[ix]).float().mean()), 3)
    P = S.softmax(-1)
    conf, ok = P.max(-1).values, pred == y
    return dict(confidence_when_right=r(float(conf[ok].mean()), 3) if bool(ok.any()) else None, confidence_when_wrong=r(float(conf[~ok].mean()), 3) if bool((~ok).any()) else None,
                confident_errors=int(((~ok) & (conf > 0.9)).sum()),
                accuracy=r(float((pred == y).float().mean()), 3), hit_at_1=r(float((rank < 1).float().mean()), 3), hit_at_2=r(float((rank < 2).float().mean()), 3),
                mrr=r(float((1 / (rank + 1)).mean()), 3), tools=tools, groups=groups,
                confusion=[[int(((y == i) & (pred == j)).sum()) for j in range(len(NAMES))] for i in range(len(NAMES))],
                _pred=pred, _y=y, _routes=route, _scores=S)


def _repair_profile(m: WhiteBoxModel, ids: list, first: list, wrong: list, y, pred0) -> list:
    """Mean per-layer push toward the right tool (against the tool originally chosen), over requests that started wrong."""
    if not wrong:
        return []
    tot = torch.zeros(m.n_layers)
    for i in wrong:
        d = M.direct_logit_attribution(m, Task(ids[i], [first[int(y[i])]], [first[int(pred0[i])]]), top_neurons=1)
        tot += torch.tensor(d["attn"]) + torch.tensor(d["mlp"])
    return r(tot / len(wrong), 3)


def tune(m: WhiteBoxModel, method: str = "supervised", steps: int = 30, every: int = 10, batch: int = 4, lr: float = 2e-4, rank: int = 4,
         n_train: int = 64, n_eval: int = 40, seed: int = 0, say=None, keep: bool = False) -> dict:
    data = build_dataset(seed)
    words = sorted({e["wording"] for e in data})
    random.Random(seed).shuffle(words)
    held = set(words[: len(words) // 3])
    rng = random.Random(seed + 1)
    test = [e for e in data if e["wording"] in held]
    train = [e for e in data if e["wording"] not in held]
    rng.shuffle(test); rng.shuffle(train)
    test, train = test[:n_eval], train[:n_train]
    first = _first_tokens(m, NAMES)
    ti = {n: i for i, n in enumerate(NAMES)}
    ids_te, ids_tr = _prep(m, test), _prep(m, train)
    from .moe import CORPUS
    neutral = [m.encode(t) for t in CORPUS]

    def general_loss():                          # next-token loss on ordinary text: is general ability being damaged?
        tot, n = 0.0, 0
        for x in neutral:
            lp = m.forward(x).logits[0, :-1].float().log_softmax(-1)
            tot += float(-lp.gather(-1, x[0, 1:, None]).sum()); n += x.shape[1] - 1
        return tot / n

    def neutral_states():                        # mean residual stream per layer on ordinary text
        acc = None
        for x in neutral:
            c = m.forward(x, cache=["resid_pre"])
            st = torch.cat([torch.stack(c.resid_pre, 0)[:, 0].mean(1), c.resid_final[0].mean(0, keepdim=True)], 0).float()
            acc = st if acc is None else acc + st
        return acc / len(neutral)
    base_states, base_loss = neutral_states(), general_loss()
    adapters = attach_lora(m, rank=rank)
    params = [p for a in adapters for p in (a["adapter"].A, a["adapter"].B)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    torch.manual_seed(seed)
    baseline, checkpoints, log = 0.25, [], []
    ev0 = None

    def checkpoint(step):
        nonlocal ev0
        ev = evaluate(m, test, ids_te, first)
        if ev0 is None:
            ev0 = ev
        wrong0 = [i for i in range(len(test)) if ev0["_pred"][i] != ev0["_y"][i]]
        flips = [dict(user=test[i]["user"], kind=test[i]["kind"], correct=test[i]["now"], before=NAMES[ev0["_pred"][i]], now=NAMES[ev["_pred"][i]],
                      outcome="fixed" if ev["_pred"][i] == ev["_y"][i] else "still wrong") for i in wrong0]
        flips += [dict(user=test[i]["user"], kind=test[i]["kind"], correct=test[i]["now"], before=NAMES[ev0["_pred"][i]], now=NAMES[ev["_pred"][i]], outcome="broken")
                  for i in range(len(test)) if ev0["_pred"][i] == ev0["_y"][i] and ev["_pred"][i] != ev["_y"][i]]
        routing = None
        if ev["_routes"]:
            L = m.n_layers
            changed = [sum(len(set(a[l]) ^ set(b[l])) / 2 for a, b in zip(ev0["_routes"], ev["_routes"])) / (len(test) * m.top_k) for l in range(L)]
            routing = dict(share_of_experts_changed_by_layer=r(changed, 4), overall=r(sum(changed) / L, 4))
        gl = general_loss()
        out = dict(step=step, general_loss=r(gl, 4), general_loss_change=r(gl - base_loss, 4), **{k: v for k, v in ev.items() if not k.startswith("_")}, weights=_weights(adapters, m.n_layers), routing=routing,
                   repair_profile=_repair_profile(m, ids_te, first, wrong0[:8], ev0["_y"], ev0["_pred"]),
                   fixed=sum(f["outcome"] == "fixed" for f in flips), broken=sum(f["outcome"] == "broken" for f in flips),
                   still_wrong=sum(f["outcome"] == "still wrong" for f in flips), flips=flips[:14])
        checkpoints.append(out)
        if say:
            say(f"{method} step {step}: general loss {out['general_loss_change']:+.3f} conf wrong {out['confidence_when_wrong']} accuracy {out['accuracy']} hit@2 {out['hit_at_2']} fixed {out['fixed']} broken {out['broken']} update {out['weights']['total']} routing {routing and routing['overall']}")

    checkpoint(0)
    order = list(range(len(train)))
    for step in range(1, steps + 1):
        opt.zero_grad()
        tot, rew = 0.0, 0.0
        for k in rng.sample(order, batch):
            c = m.forward(ids_tr[k], grad=True)
            logp = torch.stack([c.logits[0, -1, t] for t in first]).float().log_softmax(-1)
            y = ti[train[k]["now"]]
            if method == "supervised":
                loss = -logp[y]
                rew += float(logp.argmax() == y)
            else:                                           # REINFORCE with a running-mean baseline
                a = int(torch.multinomial(logp.detach().exp(), 1))
                reward = float(a == y)
                loss = -(reward - baseline) * logp[a]
                baseline = 0.9 * baseline + 0.1 * reward
                rew += reward
            (loss / batch).backward()
            tot += float(loss)
        gn = float(torch.sqrt(sum(p.grad.pow(2).sum() for p in params if p.grad is not None)))
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        log.append(dict(step=step, loss=r(tot / batch, 4), reward=r(rew / batch, 3), grad_norm=r(gn, 4)))
        if step % every == 0:
            checkpoint(step)
    # What did the tuning leave behind? (after Minder et al., ICLR 2026: narrow fine-tuning leaves readable traces in the
    # difference of activations on unrelated text.) The mean shift of the residual stream on ordinary text is read out
    # through the unembedding: the tokens it promotes say what the model was tuned toward, without seeing the training data.
    diff = neutral_states() - base_states
    rel = diff.norm(dim=-1) / base_states.norm(dim=-1).clamp_min(1e-9)
    trace = []
    for l in sorted(set([m.n_layers // 2, (3 * m.n_layers) // 4, m.n_layers - 1, m.n_layers])):
        lg = m.lens(diff[l][None, None].to(next(m.model.parameters()).dtype))[0, 0].float() - m.lens(torch.zeros_like(diff[l])[None, None].to(next(m.model.parameters()).dtype))[0, 0].float()
        trace.append(dict(layer=l, relative_shift=r(float(rel[l]), 4), promoted=[m.tok.decode([int(t)]) for t in lg.topk(10).indices], suppressed=[m.tok.decode([int(t)]) for t in (-lg).topk(6).indices]))
    tool_words = {w for n in NAMES for w in n.split("_")} | {"tool", "call", "name", "arguments", "function"}
    hits = sum(any(w in t.lower() for w in tool_words) for x in trace for t in x["promoted"])
    left_behind = dict(layers=trace, relative_shift_by_layer=r(rel, 4), tool_related_tokens=hits, tokens_listed=sum(len(x["promoted"]) for x in trace))
    kinds = sorted({a["kind"] for a in adapters})
    extra = dict(_adapters=adapters, _eval=(test, ids_te, first)) if keep else {}    # caller tests the adapters, then detaches
    if not keep:
        detach_lora(adapters)
    return dict(**extra, method=method, steps=steps, batch=batch, lr=lr, rank=rank, n_train=len(train), n_eval=len(test), adapters=len(adapters), kinds=kinds,
                trainable_parameters=sum(p.numel() for p in params), checkpoints=checkpoints, log=log, left_behind=left_behind, base_general_loss=r(base_loss, 4))
