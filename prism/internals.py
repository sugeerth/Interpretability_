"""Inside the parts: what a head does with each word, and how the residual stream moves.

``head_internals`` opens the strongest attention heads one level further than "this head writes +2.1":

* the **full attention pattern** - every position looking at every earlier position, not only the last one;
* an **exact split of the head's effect by source word**. A head's output at the last position is a sum over the
  words it attends to: attention weight × that word's value vector, passed through the head's output weights. So
  its credit can be divided among the words exactly; the pieces are checked to add up to the head's own output;
* **what the head turns each word into**: the tokens whose scores rise most if that word's value, as written by
  this head, is added to the final state. A head that turns " Mary" into " Mary" is copying; one that turns it into
  something else is doing something more than moving information.

``residual_geometry`` describes the stream the parts write into: its size at each layer, how much each layer changes
it, and how early it already points where it will end up.

Value vectors are read from the model's value projection (``v_proj``, GPT-2's ``c_attn``, GPT-NeoX's
``query_key_value``). Layers without such a projection (gated delta nets, convolutions, low-rank attention) are
reported as not available rather than approximated.
"""
from __future__ import annotations

import torch

from . import methods as M
from .backend import WhiteBoxModel
from .methods import Task, r


def _values(m: WhiteBoxModel, ids: torch.Tensor, layers: list) -> dict:
    """Per-head value vectors [T, H, d_head] at the given layers, or None where the layout is not recognised."""
    H, dh = m.n_heads, m.d_z // m.n_heads
    got, handles = {}, []

    def grab(l, kind):
        def f(mod, args, out):
            got[l] = (kind, out[0].detach() if isinstance(out, tuple) else out.detach())
        return f
    for l in layers:
        att = m._attn(m.blocks[l])
        for name, kind in (("v_proj", "v"), ("c_attn", "qkv_cat"), ("query_key_value", "qkv_head")):
            mod = getattr(att, name, None)
            if mod is None:
                mod = getattr(getattr(att, "attention", None), name, None)
            if mod is not None and not m.coarse_attn:
                handles.append(mod.register_forward_hook(grab(l, kind)))
                break
    try:
        with torch.no_grad():
            m.model(input_ids=ids)
    finally:
        for h in handles:
            h.remove()
    out = {}
    for l in layers:
        if l not in got:
            out[l] = None
            continue
        kind, t = got[l]
        t = t[0].float()                                             # [T, ...]
        T = t.shape[0]
        if kind == "qkv_cat":                                        # GPT-2: [q | k | v] along the last axis
            v = t[:, -m.d_z:].view(T, H, dh)
        elif kind == "qkv_head":                                     # GPT-NeoX: per head [q | k | v]
            v = t.view(T, H, -1)[..., -dh:]
        else:
            n_kv = t.shape[-1] // dh
            if t.shape[-1] % dh or H % n_kv:
                out[l] = None
                continue
            v = t.view(T, n_kv, dh).repeat_interleave(H // n_kv, dim=1)     # grouped-query attention shares values
        out[l] = v
    return out


def head_internals(m: WhiteBoxModel, task: Task, heads: list, top_sources: int = 4, top_tokens: int = 3) -> list:
    """``heads``: [(layer, head), ...]. One record per head."""
    ids = task.ids
    T = ids.shape[1]
    toks = m.str_tokens(ids)
    c = m.forward(ids, cache=["resid_pre", "z", "attn", "attn_out"])
    d, _ = m.unembed_dir(c.resid_final[0, -1], task.readout_weights(c.logits[0, -1]))
    layers = sorted({l for l, _ in heads})
    vals = _values(m, ids, layers)
    dh = m.d_z // m.n_heads
    final = c.resid_final[0, -1]
    base_lens = m.lens(final[None, None])[0, 0].float()
    out = []
    for l, h in heads:
        rec = dict(layer=l, head=h, kind=m.layer_types[l])
        if m.layer_types[l] != "attention":
            out.append(dict(rec, available=False, why=f"layer {l} is a {m.layer_types[l]} layer: it mixes words without an attention pattern"))
            continue
        A = c.attn[l][0, h].float()                                  # [T, T]
        rec["attention"] = r(A, 2)
        v = vals.get(l)
        if v is None:
            out.append(dict(rec, available=False, why="this attention layout has no plain value projection to read"))
            continue
        W = m.attn_proj_matrix(l)[h * dh:(h + 1) * dh].float()       # [d_head, d]
        scale = c.attn_scale[l][0, -1].float() if c.attn_scale and c.attn_scale[l] is not None else None
        z_src = A[-1][:, None] * v[:, h]                             # [T, d_head]: each source word's share of the head's output
        z_true = c.z[l][0, -1, h * dh:(h + 1) * dh].float()
        err = float((z_src.sum(0) - z_true).abs().max() / (z_true.abs().max() + 1e-9))
        write = z_src @ W                                            # [T, d]
        if scale is not None:
            write = write * scale
        eff = write @ d.float() * m.resid_mult
        order = eff.abs().argsort(descending=True)[:top_sources].tolist()
        sources = []
        for j in order:
            unit = (v[j, h] @ W) * (scale if scale is not None else 1.0) * m.resid_mult      # what this word becomes, before the attention weight
            delta = m.lens((final + unit.to(final.dtype))[None, None])[0, 0].float() - base_lens
            top = delta.topk(top_tokens).indices.tolist()
            promoted = [m.tok.decode([t]) for t in top]
            pushed_down = [m.tok.decode([t]) for t in (-delta).topk(top_tokens).indices.tolist()]
            same = toks[j].strip().lower()
            sources.append(dict(pos=j, token=toks[j], weight=r(float(A[-1, j]), 3), effect=r(float(eff[j]), 3), turns_into=promoted, pushes_down=pushed_down,
                                copies=bool(same) and any(p.strip().lower() == same for p in promoted),
                                suppresses=bool(same) and any(p.strip().lower() == same for p in pushed_down)))
        total = float(eff.sum())
        rec.update(available=True, exact=err < 2e-2, split_error=r(err, 4), effect=r(total, 3),
                   effect_by_source=r(eff, 3), sources=sources,
                   top_source_share=r(abs(float(eff[order[0]])) / (float(eff.abs().sum()) or 1.0), 3),
                   behaviour="copies the word it reads" if sources and sources[0]["copies"] else "suppresses the word it reads" if sources and sources[0]["suppresses"] else "turns what it reads into something else")
        out.append(rec)
    return out


def residual_geometry(m: WhiteBoxModel, task: Task) -> dict:
    """The stream at the last position, layer by layer: size, how far each layer moves it, and its direction."""
    c = m.forward(task.ids, cache=["resid_pre", "attn_out", "mlp_out"])
    states = [x[0, -1].float() for x in c.resid_pre] + [c.resid_final[0, -1].float()]
    fin = states[-1]
    cos = lambda a, b: float(torch.nn.functional.cosine_similarity(a, b, dim=0))
    L = m.n_layers
    upd = [(c.attn_out[l][0, -1].float() + c.mlp_out[l][0, -1].float()) for l in range(L)]
    d, _ = m.unembed_dir(c.resid_final[0, -1], task.readout_weights(c.logits[0, -1]))
    dn = d.float() / (d.float().norm() + 1e-9)
    return dict(norm=r([float(s.norm()) for s in states], 2),
                toward_final=r([cos(s, fin) for s in states], 3),
                turn=r([cos(states[l], states[l + 1]) for l in range(L)], 3),
                update_ratio=r([float(upd[l].norm() / (states[l].norm() + 1e-9)) for l in range(L)], 3),
                attention_vs_feedforward=r([cos(c.attn_out[l][0, -1].float(), c.mlp_out[l][0, -1].float()) for l in range(L)], 3),
                along_answer=r([float(s @ dn) for s in states], 3),
                growth=r(float(states[-1].norm() / (states[0].norm() + 1e-9)), 1),
                settles_at=next((l for l in range(L + 1) if cos(states[l], fin) >= 0.5), L))


def internals(m: WhiteBoxModel, task: Task, dla: dict | None = None, n_heads: int = 6) -> dict:
    dla = dla or M.direct_logit_attribution(m, task)
    top = sorted(((abs(v), l, h) for l, row in enumerate(dla["heads"]) for h, v in enumerate(row)), reverse=True)[:n_heads]
    return dict(heads=head_internals(m, task, [(l, h) for _, l, h in top]), residual=residual_geometry(m, task))
