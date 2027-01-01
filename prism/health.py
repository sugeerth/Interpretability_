"""A health probe for a whole model: one packet of text goes in, a telemetry record comes out per layer.

Borrowed from in-band network telemetry, where a packet collects a record at every router it passes.
Here the "routers" are the layers. A small mixed probe corpus is run through the model once, and at
every layer the probe records what it found there:

* how large the residual stream is and how much the layer's attention and feed-forward parts add to it;
* how far along the prediction is (does reading the stream out directly already give the final answer?);
* **dead** units (never active on any probe token) and **outlier** units (peaks far above the rest);
* attention heads that are **parked** (nearly all weight on the first token) or **diffuse**;
* for mixture-of-experts layers, experts that receive no tokens, and how even the load is;
* a **bypass test**: the layer is switched off and the probe re-run. A layer whose removal barely changes
  the loss is redundant here; one whose removal wrecks it is a single point of failure.

``health_scan`` returns the per-layer records, a list of flagged findings with what they mean and what can
be done about them, and the identities the rest of Prism relies on (from ``compat.check_model``).
Everything is measured on the probe corpus, so "dead" means "dead on these texts".
"""
from __future__ import annotations

import math

import torch

from .backend import Hook, WhiteBoxModel
from .compat import check_model
from .methods import r
from .moe import CORPUS


def _nll(m: WhiteBoxModel, batches: list, hooks=()) -> float:
    tot, n = 0.0, 0
    for ids in batches:
        lp = m.forward(ids, hooks=hooks).logits[0, :-1].log_softmax(-1)
        tot += float(-lp.gather(-1, ids[0, 1:, None]).sum())
        n += ids.shape[1] - 1
    return tot / n


def health_scan(m: WhiteBoxModel, texts: list = CORPUS, bypass: bool = True, self_check: bool = True) -> dict:
    L, H = m.n_layers, m.n_heads
    batches = [m.encode(t) for t in texts]
    n_tok = sum(b.shape[1] for b in batches)
    peak = [torch.zeros(m.d_mlp) for _ in range(L)]
    sums = dict(resid=torch.zeros(L), attn=torch.zeros(L), mlp=torch.zeros(L), agree=torch.zeros(L), ent=torch.zeros(L, H), first=torch.zeros(L, H))
    usage = torch.zeros(L, m.n_experts) if m.is_moe else None
    finite = True
    for ids in batches:
        c = m.forward(ids, cache=["resid_pre", "attn_out", "mlp_out", "neurons", "attn"] + (["moe"] if m.is_moe else []))
        finite = finite and bool(torch.isfinite(c.logits).all())
        final_top = c.logits[0].argmax(-1)
        T = ids.shape[1]
        lens = m.lens(torch.stack(c.resid_pre, 0)[:, 0])                                   # [L,T,V]
        for l in range(L):
            sums["resid"][l] += float(c.resid_pre[l][0].norm(dim=-1).sum())
            sums["attn"][l] += float(c.attn_out[l][0].norm(dim=-1).sum())
            sums["mlp"][l] += float(c.mlp_out[l][0].norm(dim=-1).sum())
            sums["agree"][l] += float((lens[l].argmax(-1) == final_top).sum())
            peak[l] = torch.maximum(peak[l], c.neurons[l][0].abs().max(0).values.cpu())
            if m.layer_types[l] == "attention":
                a = c.attn[l][0]                                                           # [H,T,T]
                sums["ent"][l] += (-(a * a.clamp_min(1e-9).log()).sum(-1) / math.log(max(T, 2))).sum(-1).cpu()
                sums["first"][l] += a[:, :, 0].sum(-1).cpu()
            if usage is not None:
                usage[l] += torch.bincount(c.moe[l]["index"][0].flatten().cpu(), minlength=m.n_experts).float()
    base = _nll(m, batches)
    hops, flags = [], []

    def flag(severity, layer, what, meaning, action):
        flags.append(dict(severity=severity, layer=layer, what=what, meaning=meaning, action=action))

    typical_peak = sorted(float(p.max()) for p in peak)[L // 2] or 1e-9
    for l in range(L):
        med = float(peak[l].median()) or 1e-9
        dead = int((peak[l] < 0.01 * med).sum())
        hot = int((peak[l] > 20 * med).sum())
        hop = dict(layer=l, kind=m.layer_types[l], resid_norm=r(float(sums["resid"][l] / n_tok), 2),
                   attn_write=r(float(sums["attn"][l] / sums["resid"][l]), 3), mlp_write=r(float(sums["mlp"][l] / sums["resid"][l]), 3),
                   readout_agreement=r(float(sums["agree"][l] / n_tok), 3),
                   dead_units=dead, dead_share=r(dead / m.d_mlp, 4), outlier_units=hot, peak_activation=r(float(peak[l].max()), 1))
        if m.layer_types[l] == "attention":
            ent, first = sums["ent"][l] / n_tok, sums["first"][l] / n_tok
            parked = [h for h in range(H) if float(first[h]) > 0.9]
            diffuse = [h for h in range(H) if float(ent[h]) > 0.9]
            hop.update(head_entropy=r(ent, 2), parked_heads=parked, diffuse_heads=diffuse)
            if len(parked) > H // 2:
                flag("note", l, f"{len(parked)} of {H} heads keep over 90% of their attention on the first token",
                     "On these texts those heads are idle: attending to the first token is how a head does nothing.", "Candidates for pruning; check on your own data first.")
        if usage is not None:
            u = usage[l] / usage[l].sum()
            unused = int((usage[l] == 0).sum())
            hop.update(experts_unused=unused, expert_load_entropy=r(float(-(u * u.clamp_min(1e-9).log()).sum() / math.log(m.n_experts)), 3), expert_max_share=r(float(u.max() * m.n_experts / m.top_k), 3))
            if unused:
                flag("note", l, f"{unused} of {m.n_experts} experts receive no probe token", "Either specialists for content the probe does not contain, or experts the router never learned to use.",
                     "Route a larger corpus before concluding they are unused.")
        if dead / m.d_mlp > 0.05:
            flag("warn", l, f"{dead} of {m.d_mlp} feed-forward units ({100 * dead / m.d_mlp:.0f}%) are never active on the probe",
                 "Capacity that does nothing on this kind of text.", "Confirm on your own data, then these units can be pruned without changing outputs on it.")
        if float(peak[l].max()) > 20 * typical_peak:      # only the layers whose largest activation dwarfs the model's usual one
            flag("note", l, f"the largest activation here ({float(peak[l].max()):.0f}) is more than 20 times the model's usual peak ({typical_peak:.0f})",
                 "A few very large activations dominate the layer's scale; they are the first to break under quantisation.", "Keep these units at full precision if the model is quantised.")
        hops.append(hop)
    if bypass:
        zero = lambda t: t * 0
        for l in range(L):
            d = _nll(m, batches, hooks=[Hook("attn_out", l, zero), Hook("mlp_out", l, zero)]) - base
            hops[l]["bypass_loss_increase"] = r(d, 3)
        ds = [h["bypass_loss_increase"] for h in hops]
        for l, d in enumerate(ds):
            if d > max(1.0, 5 * sorted(ds)[len(ds) // 2]):
                flag("warn", l, f"switching this layer off raises the loss by {d:.2f} (typical layer: {sorted(ds)[len(ds) // 2]:.2f})",
                     "A single point of failure: the model has no other route for what this layer does.", "Damage here (pruning, quantisation, edits) is the most costly; test changes to this layer first.")
            elif d < 0.02:
                flag("note", l, f"switching this layer off changes the loss by only {d:+.3f}", "On these texts the layer is nearly redundant.", "A candidate for layer dropping or early exit; verify on your own data.")
    if not finite:
        flag("fail", None, "non-finite outputs on the probe", "The model produces NaN or infinite logits.", "Check the checkpoint and the numeric precision it is loaded in.")
    checks = check_model(m.name, model=m) if self_check else None
    if checks and not checks["ok"]:
        for ch in checks["checks"]:
            if not ch["ok"]:
                flag("fail", None, f"identity failed: {ch['name']}", "Per-component results on this model do not add up, so attributions cannot be trusted.", "This layout needs support in prism/backend.py before other results are used.")
    settle = next((h["layer"] for h in hops if h["readout_agreement"] >= 0.5), None)
    order = dict(fail=0, warn=1, note=2)
    flags.sort(key=lambda f: (order[f["severity"]], f["layer"] if f["layer"] is not None else -1))
    return dict(kind="health", model=m.info(), probe=dict(texts=len(texts), tokens=n_tok), loss=r(base, 3), perplexity=r(math.exp(base), 1),
                hops=hops, flags=flags, counts={k: sum(f["severity"] == k for f in flags) for k in order},
                settle_layer=settle, dead_units=sum(h["dead_units"] for h in hops), total_units=L * m.d_mlp,
                self_check=None if checks is None else dict(ok=checks["ok"], checks=checks["checks"]))


def report(h: dict) -> str:
    i = h["model"]
    out = [f"{i['name']}: loss {h['loss']} (perplexity {h['perplexity']}) on {h['probe']['tokens']} probe tokens; "
           f"{h['dead_units']} of {h['total_units']} feed-forward units never active; {h['counts']['fail']} failures, {h['counts']['warn']} warnings, {h['counts']['note']} notes"]
    out += [f"  [{f['severity']}] " + (f"layer {f['layer']}: " if f["layer"] is not None else "") + f"{f['what']}. {f['meaning']} {f['action']}" for f in h["flags"]]
    return "\n".join(out)
