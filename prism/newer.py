"""Two newer methods, each graded against an exact counterpart Prism already has.

AtP* with GradDrop (Kramár et al. 2024, arXiv:2403.00745)
    Attribution patching (AtP) estimates every head's patching effect from one
    gradient. It misses heads whose effect reaches the output by several routes
    that cancel in the gradient. GradDrop reruns the backward pass once per
    layer with the gradient through that layer's attention and MLP outputs cut,
    and averages the absolute estimates, so cancelling routes no longer hide a
    head. The paper's other fix (QK fix) concerns patching queries and keys;
    Prism patches head outputs, after the attention pattern, so it does not apply.
    Graded here against exact head patching: rank agreement, how many true top
    heads each estimate puts in its own top k, and how many exact checks are
    needed, ranking by the estimate, before every head with a large measured
    effect has been checked.

Patchscope (Ghandeharioun et al. 2024, arXiv:2401.06102)
    A patchscope copies a hidden state into a few-shot "repeat the word" prompt
    at the same layer and lets the model itself say what the state holds. The
    identity prompt reads the word at the position (what the state is about), not
    the next word; the logit lens reads the next word. Reported side by side per
    layer: until which layer the current word can still be read back, and from
    which layer the answer can be read out.
"""
from __future__ import annotations

import torch

from .backend import Hook, WhiteBoxModel
from .methods import Task, r

IDENTITY = "cat -> cat\n1135 -> 1135\nhello -> hello\nwater -> water\nX ->"


def _rank(x: torch.Tensor) -> torch.Tensor:
    return x.argsort().argsort().float()


def _spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    ra, rb = _rank(a), _rank(b)
    return float(torch.corrcoef(torch.stack([ra, rb]))[0, 1])


def _head_atp(m: WhiteBoxModel, task: Task, clean_z: list, corrupt_ids: torch.Tensor, denom: float,
              drop: int | None = None) -> torch.Tensor:
    """AtP for every head's output; ``drop`` cuts the gradient through that layer's attention and MLP outputs."""
    hooks = [] if drop is None else [Hook("attn_out", drop, lambda t: t.detach()), Hook("mlp_out", drop, lambda t: t.detach())]
    cor = m.forward(corrupt_ids, cache=["z"], grad=True, hooks=hooks)
    L, H = m.n_layers, m.n_heads
    zs = [z for z in cor.z]
    need = [l for l in range(L) if zs[l].requires_grad]
    out = torch.zeros(L, H)
    if not need:
        return out
    grads = torch.autograd.grad(task.metric(cor.logits).sum(), [zs[l] for l in need], allow_unused=True)
    for l, g in zip(need, grads):
        if g is None:
            continue
        out[l] = ((clean_z[l] - zs[l].detach()) * g)[0].sum(0).view(H, -1).sum(-1).cpu() / denom
    return out


def atp_star(m: WhiteBoxModel, task: Task, corrupt_ids: torch.Tensor, exact: list | None = None, k: int = 10,
             large: float = 0.05) -> dict:
    """AtP and AtP* (GradDrop) for every head, graded against exact head patching.

    ``exact`` is the heads grid of ``methods.head_patching`` (computed here if absent).
    Units: share of the clean-vs-corrupted metric gap.
    """
    from .methods import head_patching
    if corrupt_ids.shape != task.ids.shape:
        raise ValueError("clean and corrupted prompts must tokenize to the same length")
    L, H = m.n_layers, m.n_heads
    clean = m.forward(task.ids, cache=["z"])
    m_clean = float(task.metric(clean.logits))
    m_cor = float(task.metric(m.forward(corrupt_ids).logits))
    denom = (m_clean - m_cor) or 1e-9
    cz = [z.detach() for z in clean.z]
    atp = _head_atp(m, task, cz, corrupt_ids, denom)
    drops = torch.stack([_head_atp(m, task, cz, corrupt_ids, denom, drop=l) for l in range(L)])  # [L,L,H]
    star = drops.abs().sum(0) / max(L - 1, 1)
    if exact is None:
        exact = head_patching(m, task, corrupt_ids)["heads"]
    ex = torch.tensor([[float(v) for v in row] for row in exact])

    def grade(est: torch.Tensor) -> dict:
        e, x = est.flatten().abs(), ex.flatten().abs()
        true_top = set(x.argsort(descending=True)[:k].tolist())
        own_top = set(e.argsort(descending=True)[:k].tolist())
        order = e.argsort(descending=True).tolist()
        big = [i for i in range(len(x)) if x[i] >= large]
        checks = max((order.index(i) + 1 for i in big), default=0)
        missed = [divmod(i, H) for i in true_top - own_top]
        return dict(spearman=r(_spearman(e, x), 3), top_k_found=len(true_top & own_top),
                    checks_to_find_all_large=checks, missed=[f"{l}.{h}" for l, h in sorted(missed)])

    flat = ex.flatten().abs()
    top = flat.argsort(descending=True)[:k].tolist()
    rows = [dict(head=f"{i // H}.{i % H}", exact=r(float(ex.flatten()[i]), 3), atp=r(float(atp.flatten()[i]), 3),
                 atp_star=r(float(star.flatten()[i]), 3)) for i in top]
    return dict(k=k, large=large, n_heads=L * H, n_large=int((flat >= large).sum()), clean_metric=r(m_clean),
                corrupt_metric=r(m_cor), atp=grade(atp), atp_star=grade(star), top=rows,
                passes=dict(atp=2, atp_star=2 + L, exact=L * H),
                grids=dict(exact=[[round(float(v), 6) for v in row] for row in ex], atp=r(atp, 6), atp_star=r(star, 6)))  # precise enough to regrade


def patchscope(m: WhiteBoxModel, task: Task, inspect: str = IDENTITY, pos: int = -1) -> dict:
    """Decode the hidden state at ``pos`` of every layer two ways: logit lens, and a token-identity patchscope.

    The patchscope copies the source state into the placeholder of ``inspect`` at the same layer and reads
    the model's next token at the end of ``inspect``. Rank 0 = the target is the top token.
    """
    src = m.forward(task.ids, cache=["resid_pre"])
    L = m.n_layers
    states = torch.stack(src.resid_pre, 0)[:, 0, pos]                             # [L,d]
    lens = m.lens(states.unsqueeze(1))[:, 0]                                       # [L,V]
    tgt = m.encode(inspect)
    place = len(m.encode(inspect[:inspect.rindex("X")])[0])                       # first token of the placeholder
    marks = [i for i in range(tgt.shape[1]) if m.tok.decode(tgt[0, i:i + 1]).strip() == "X"]
    place = marks[-1] if marks else min(place, tgt.shape[1] - 2)

    def mk(layer):
        def fn(t):
            t = t.clone()
            t[:, place] = states[layer]
            return t
        return fn
    scope = torch.stack([m.forward(tgt, hooks=[Hook("resid_pre", l, mk(l))]).logits[0, -1] for l in range(L)])  # [L,V]

    cur = int(task.ids[0, pos])

    def ranks(lg, tok=None):
        tok = task.target if tok is None else tok
        return [int((row > row[tok]).sum()) for row in lg]

    def first(rk, cut):
        return next((l for l, v in enumerate(rk) if v < cut), None)
    lr, sr, cr = ranks(lens), ranks(scope), ranks(scope, cur)
    held = [l for l, v in enumerate(cr) if v == 0]
    return dict(inspect=inspect, layers=L, target=m.tok.decode([task.target]), current=m.tok.decode([cur]),
                lens_rank=lr, scope_rank=sr, scope_current_rank=cr,
                current_readable=dict(n=len(held), last=held[-1] if held else None),
                lens_top=[m.tok.decode([int(i)]) for i in lens.argmax(-1)],
                scope_top=[m.tok.decode([int(i)]) for i in scope.argmax(-1)],
                first_top1=dict(lens=first(lr, 1), scope=first(sr, 1)),
                first_top10=dict(lens=first(lr, 10), scope=first(sr, 10)), placeholder=place)
