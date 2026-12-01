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
