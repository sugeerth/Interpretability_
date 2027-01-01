"""Head dashboards and a head finder, after HeadVis (Luger, Kamath et al., Transformer Circuits 2026) as shown on
Neuronpedia (June 2026). Every attention head gets scores computed from its attention patterns (read), and the heads
a score ranks highest are then switched off to see whether the behaviour the score names really depends on them
(measured).

Scores, each a mean over query positions (and sequences):

* previous token: attention from position i to i-1, on ordinary text;
* induction: on a random token sequence repeated twice, attention from a token in the second copy to the token right
  after its earlier occurrence (i - n + 1);
* duplicate token: on the same sequences, attention to the earlier occurrence itself (i - n);
* first token: attention to position 0 (the usual "sink");
* self: attention to its own position;
* sharpness: the largest attention weight per query (1 = all on one token).

Top query/key pairs: on ordinary text, the (query token, key token) pairs that receive the head's largest weights.
Test: the top heads by induction score are zeroed; the loss on the repeated half (which induction makes easy) is
compared with zeroing the same number of random heads from the same layers' neighbourhood.
"""
from __future__ import annotations

import random

import torch

from .backend import Hook, WhiteBoxModel

TEXT = ["The old lighthouse keeper climbed the stairs every evening to light the lamp, and the ships passed safely through the narrow strait.",
        "In 1905 Einstein published four papers that changed physics: on light quanta, Brownian motion, special relativity and mass-energy.",
        "To make bread, mix flour, water, salt and yeast, knead the dough for ten minutes, let it rise, then bake it until golden.",
        "The committee met on Tuesday to review the budget, but the chair postponed the vote until the auditors had finished their report."]
r = lambda x, k=4: round(float(x), k)


def _repeat_batch(m: WhiteBoxModel, n: int = 24, batch: int = 8, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    V = min(int(m.W_U().shape[0]), 30000)
    half = torch.randint(1000 if V > 4000 else 1, V, (batch, n), generator=g)
    bos = getattr(m.tok, "bos_token_id", None)
    seq = torch.cat([half, half], 1)
    if bos is not None:
        seq = torch.cat([torch.full((batch, 1), bos), seq], 1)
    return seq


def scores(m: WhiteBoxModel, n: int = 24, batch: int = 8) -> dict:
    L, H = m.n_layers, m.n_heads
    seq = _repeat_batch(m, n, batch)
    off = seq.shape[1] - 2 * n                                   # 1 if a BOS token was prepended
    with torch.no_grad():
        A = m.forward(seq, cache=["attn"]).attn                  # L x [B,H,T,T]
    q = torch.arange(off + n, off + 2 * n)                      # queries in the second copy
    ind = torch.stack([a[:, :, q, q - n + 1].mean((0, 2)) for a in A]).float()
    dup = torch.stack([a[:, :, q, q - n].mean((0, 2)) for a in A]).float()
    prev, first, self_, sharp = (torch.zeros(L, H) for _ in range(4))
    pairs = [[[] for _ in range(H)] for _ in range(L)]
    for text in TEXT:
        ids = m.encode(text)
        with torch.no_grad():
            At = m.forward(ids, cache=["attn"]).attn
        T = ids.shape[1]; toks = [m.tok.decode([int(t)]) for t in ids[0]]
        i = torch.arange(1, T)
        for l, a in enumerate(At):
            a = a[0].float()                                    # [H,T,T]
            prev[l] += a[:, i, i - 1].mean(-1) / len(TEXT)
            first[l] += a[:, 1:, 0].mean(-1) / len(TEXT)
            self_[l] += a[:, i, i].mean(-1) / len(TEXT)
            sharp[l] += a[:, 1:].max(-1).values.mean(-1) / len(TEXT)
            b = a.clone(); b[:, :, 0] = 0                       # pairs other than the sink
            for h in range(H):
                v, ix = b[h].flatten().topk(3)
                pairs[l][h] += [(float(w), toks[int(k) // T], toks[int(k) % T]) for w, k in zip(v, ix)]
    heads = []
    for l in range(L):
        for h in range(H):
            top = sorted(pairs[l][h], reverse=True)[:4]
            heads.append(dict(layer=l, head=h, induction=r(ind[l, h]), duplicate=r(dup[l, h]), previous=r(prev[l, h]), first=r(first[l, h]),
                              self=r(self_[l, h]), sharpness=r(sharp[l, h]), pairs=[dict(query=qt, key=kt, weight=r(w, 3)) for w, qt, kt in top]))
    return dict(heads=heads, n=n, batch=batch, _seq=seq, _off=off)


def _zero(m: WhiteBoxModel, heads: list) -> list:
    dh = m.d_head if hasattr(m, "d_head") else m.d_model // m.n_heads
    by = {}
    for l, h in heads:
        by.setdefault(l, []).append(h)

    def mk(hs):
        def fn(t):
            t = t.clone()
            for h in hs:
                t[..., h * dh:(h + 1) * dh] = 0
            return t
        return fn
    return [Hook("z", l, mk(hs)) for l, hs in by.items()]


def repeat_loss(m: WhiteBoxModel, seq: torch.Tensor, off: int, n: int, hooks=()) -> float:
    with torch.no_grad():
        lg = m.forward(seq, hooks=hooks).logits.float()
    lp = lg[:, :-1].log_softmax(-1).gather(-1, seq[:, 1:, None])[..., 0]
    return float(-lp[:, off + n:].mean())                       # predicting tokens of the second copy


def head_finder(m: WhiteBoxModel, k: int = 4, controls: int = 5, seed: int = 0) -> dict:
    """Scores for every head, plus the induction test: zero the top-k heads vs k random heads."""
    s = scores(m)
    seq, off, n = s.pop("_seq"), s.pop("_off"), s["n"]
    top = sorted(s["heads"], key=lambda x: -x["induction"])[:k]
    base = repeat_loss(m, seq, off, n)
    cut = repeat_loss(m, seq, off, n, _zero(m, [(x["layer"], x["head"]) for x in top]))
    rng = random.Random(seed); allh = [(x["layer"], x["head"]) for x in s["heads"] if x not in top]
    ctrl = [repeat_loss(m, seq, off, n, _zero(m, rng.sample(allh, k))) for _ in range(controls)]
    with torch.no_grad():                                        # first copy: no repeat to exploit
        lg = m.forward(seq).logits.float()
    lp = lg[:, :-1].log_softmax(-1).gather(-1, seq[:, 1:, None])[..., 0]
    s["test"] = dict(heads=[f"L{x['layer']}H{x['head']}" for x in top], loss_second_copy=r(base), loss_first_copy=r(float(-lp[:, off:off + n - 1].mean())),
                     loss_without_top=r(cut), loss_without_random=r(sum(ctrl) / len(ctrl)), random_runs=[r(c) for c in ctrl])
    return s
