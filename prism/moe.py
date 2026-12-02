"""Mixture-of-experts analysis.

In an MoE model the feed-forward step is a routing decision followed by a few
expert MLPs. That adds questions a dense model does not have:

    routing    which experts does each token go to, layer by layer?
    credit     how much of the answer does each expert write?
    necessity  what happens to the answer if an expert is taken away and the
               token has to make do with its other choice(s)?

``moe_analysis`` answers all three for one prompt. Experts are read through
the flat neuron space the backend exposes, so expert credit is exact (experts
sum to the layer's MLP output) and each expert's strongest neurons can be
named with the usual weight read-outs.
"""
from __future__ import annotations

import torch

from . import methods as M
from .backend import Hook, WhiteBoxModel
from .methods import Task, r


def expert_hook(layer: int, expert: int) -> Hook:
    """Remove one expert at one layer: its routing weight is set to 0 wherever it was chosen
    (the token's other chosen experts keep their weights)."""
    return Hook("moe_weights", layer, lambda w, idx: w * (idx != expert))


def moe_analysis(m: WhiteBoxModel, task: Task, k_neurons: int = 3, verify: int = 4) -> dict:
    if not m.is_moe:
        raise ValueError(f"{m.name} is not a mixture-of-experts model")
    c = m.forward(task.ids, cache=["resid_pre", "mlp_out", "neurons", "moe"])
    d, _ = m.unembed_dir(c.resid_final[0, -1], task.readout_weights(c.logits[0, -1]))
    E, I, T = m.n_experts, m.d_expert, task.ids.shape[1]
    layers, effect, usage, recon = [], [], [], 0.0
    for l in range(m.n_layers):
        W = m.mlp_proj_matrix(l)                                           # [E*I, d]
        n = c.neurons[l][0]                                                # [T, E*I]
        sc = c.mlp_scale[l][0, -1] if c.mlp_scale and c.mlp_scale[l] is not None else None
        contrib_n = n[-1] * (W @ (d if sc is None else d * sc))            # per neuron at the final position
        eff = contrib_n.view(E, I).sum(-1)                                 # per expert
        recon = max(recon, float((n @ W * m.resid_mult - c.mlp_out[l][0]).abs().max()))
        mo = c.moe[l]
        idx, w = mo["index"][0], mo["weights"][0]                          # [T,k]
        use = torch.zeros(E)
        use.index_add_(0, idx.flatten().cpu(), torch.ones(idx.numel()))
        probs = mo["logits"][0].softmax(-1)
        experts = []
        for e in eff.abs().topk(min(3, E)).indices.tolist():
            if float(eff[e]) == 0:
                continue
            top = contrib_n[e * I:(e + 1) * I].abs().topk(k_neurons).indices
            neurons = []
            for j in top.tolist():
                prof = M.neuron_profile(m, l, e * I + j, k=5)
                neurons.append(dict(index=e * I + j, unit=j, dla=r(float(contrib_n[e * I + j])), promotes=prof["promotes"], suppresses=prof["suppresses"]))
            experts.append(dict(expert=e, effect=r(float(eff[e]), 3), weight=r(float((w[-1] * (idx[-1] == e)).sum()), 3),
                                tokens_routed=int(use[e]), neurons=neurons))
        layers.append(dict(layer=l, routing=[[dict(expert=int(i), weight=r(float(v), 3)) for i, v in zip(idx[t], w[t])] for t in range(T)],
                           entropy=r(float(-(probs * probs.clamp_min(1e-9).log()).sum(-1).mean()), 3), experts=experts))
        effect.append(r(eff, 3))
        usage.append(r(use / T, 3))
    # necessity: remove the expert with the largest credit in the layers where MoE matters most
    eff_t = torch.tensor(effect)
    checks = []
    base = float(task.metric(c.logits))
    for i in eff_t.abs().flatten().topk(verify).indices.tolist():
        l, e = divmod(i, E)
        new = float(task.metric(m.forward(task.ids, hooks=[expert_hook(l, e)]).logits))
        checks.append(dict(layer=l, expert=e, predicted=r(-float(eff_t[l, e]), 3), measured=r(new - base, 3)))
    return dict(n_experts=E, top_k=m.top_k, d_expert=I, layers=layers, effect=effect, usage=usage, verification=checks,
                reconstruction_error=r(recon, 5),
                load_balance=r(float((torch.tensor(usage).std(-1) / (torch.tensor(usage).mean(-1) + 1e-9)).mean()), 3))


CORPUS = [
    "The Eiffel Tower is located in the city of Paris, the capital of France.",
    "In 1969 Neil Armstrong walked on the Moon; the mission cost about 25 billion dollars.",
    "def add(a, b):\n    return a + b\n\nprint(add(2, 3))",
    "She said, \"I can't believe it!\" and then laughed quietly.",
    "Water boils at 100 degrees Celsius and freezes at 0 degrees.",
    "When Tom and John went to the store, John gave a drink to Tom.",
    "SELECT name, email FROM customers WHERE id = 4417;",
    "The quick brown fox jumps over the lazy dog near the river bank.",
    "Dr. Maria Lopez of Stanford University published the results on Monday, March 3rd.",
    "If x = 3 and y = 4, then x^2 + y^2 = 25, so the hypotenuse is 5.",
    "Berlin, Madrid, Rome and Lisbon are all capital cities in Europe.",
    "He was happy, she was sad; the weather was cold but the soup was hot.",
]


def _kind(tok: str) -> str:
    t = tok.strip()
    if not t:
        return "whitespace"
    if t.isdigit() or any(ch.isdigit() for ch in t):
        return "number"
    if not any(ch.isalnum() for ch in t):
        return "punctuation or symbol"
    if t[0].isupper():
        return "capitalised word"
    return "word start" if tok[:1] in (" ", "Ġ", "▁") else "word piece"


def expert_profiles(m: WhiteBoxModel, layers: list, texts: list = CORPUS, top_tokens: int = 8) -> dict:
    """What does each expert take? Route a small mixed corpus and summarise, for the given layers, the
    tokens each expert receives with the most weight and the kinds of token it is over-represented on."""
    seen = {l: {} for l in layers}                       # layer -> expert -> list of (weight, token, kind)
    base, n_tok = {}, 0
    for text in texts:
        ids = m.encode(text)
        c = m.forward(ids, cache=["moe"])
        toks = m.str_tokens(ids)
        for t, tok in enumerate(toks):
            k = _kind(tok)
            base[k] = base.get(k, 0) + 1
            n_tok += 1
            for l in layers:
                for e, w in zip(c.moe[l]["index"][0, t].tolist(), c.moe[l]["weights"][0, t].tolist()):
                    seen[l].setdefault(e, []).append((w, tok, k))
    out = []
    for l in layers:
        rows = []
        for e in range(m.n_experts):
            got = seen[l].get(e, [])
            if not got:
                rows.append(dict(expert=e, share=0.0, tokens=[], over=[]))
                continue
            mass = sum(w for w, _, _ in got)
            kinds = {}
            for w, _, k in got:
                kinds[k] = kinds.get(k, 0.0) + w
            over = sorted(((kinds[k] / mass) / (base[k] / n_tok), k, kinds[k] / mass) for k in kinds)[::-1]
            best = {}
            for w, tok, _ in sorted(got, reverse=True):
                best.setdefault(tok, w)
                if len(best) >= top_tokens:
                    break
            rows.append(dict(expert=e, share=r(len(got) / n_tok, 3), tokens=[dict(token=t, weight=r(w, 3)) for t, w in best.items()],
                             over=[dict(kind=k, lift=r(x, 2), share=r(s, 2)) for x, k, s in over[:2] if x > 1.2]))
        out.append(dict(layer=l, experts=rows))
    return dict(n_tokens=n_tok, n_texts=len(texts), top_k=m.top_k, layers=out, token_kinds={k: r(v / n_tok, 3) for k, v in base.items()})
