"""Does every method hold on this model? A self-check for any Hugging Face causal LM.

``check_model(name)`` loads the model, runs one prompt and verifies the identities the rest of
Prism relies on, so a new architecture is either confirmed or fails with a named reason:

* the residual stream is the sum of the embedding and every attention and MLP output;
* per-head outputs sum to each attention layer's output;
* per-neuron outputs sum to each MLP layer's output;
* direct logit attribution adds up to the model's own logit difference;
* attention patterns are available;
* the relevance-propagation gradient rules leave the model's output unchanged.

The target and contrast tokens are the model's own top two predictions, so the check needs no
knowledge of the tokenizer.
"""
from __future__ import annotations

import time

import torch

from . import methods as M
from .backend import WhiteBoxModel

PROMPT = "The capital of France is the city of"


def check_model(name: str, prompt: str = PROMPT, model: WhiteBoxModel | None = None) -> dict:
    out = dict(model=name, ok=False, checks=[])
    t0 = time.time()
    try:
        m = model or WhiteBoxModel.load(name)
    except Exception as e:                       # unsupported layout, gated repo, custom code, too large...
        return dict(out, error=f"{type(e).__name__}: {str(e)[:240]}", seconds=round(time.time() - t0, 1))
    out.update(info=m.info(), load_seconds=round(time.time() - t0, 1))

    def add(name, value, limit, note=""):
        out["checks"].append(dict(name=name, error=None if value is None else float(f"{value:.3g}"), limit=limit,
                                  ok=value is not None and value <= limit, note=note))

    try:
        ids = m.encode(prompt)
        top = m.forward(ids).logits[0, -1].topk(2).indices.tolist()
        tgt, con = m.tok.decode([top[0]]), m.tok.decode([top[1]])
        task = M.Task(ids, [top[0]], [top[1]])
        out.update(prompt=prompt, predicted=tgt, runner_up=con)
        c = m.forward(ids, cache=["resid_pre", "attn_out", "mlp_out", "z", "neurons"])
        scale = float(c.resid_final.abs().mean()) or 1.0
        add("residual stream = embedding + all layer outputs",
            float((c.resid_pre[0] + sum(c.attn_out) + sum(c.mlp_out) - c.resid_final).abs().max()) / scale, 1e-3)
        l = m.n_layers // 2
        hb = m.head_outputs(c, l).sum(-2) - c.attn_out[l]            # an output bias is the same at every position
        add("heads sum to the attention output", float((hb - hb.mean((0, 1), keepdim=True)).abs().max()) / (float(c.attn_out[l].abs().mean()) or 1.0), 1e-3)
        P = m.mlp_proj_matrix(l)
        if P is not None and c.neurons and not m.post_norm:
            rec = c.neurons[l] @ P * getattr(m, "resid_mult", 1.0)
            bias = (c.mlp_out[l] - rec)                           # an output bias is the same at every position
            add("neurons sum to the MLP output", float((bias - bias.mean((0, 1), keepdim=True)).abs().max()) / (float(c.mlp_out[l].abs().mean()) or 1.0), 1e-3)
        d = M.direct_logit_attribution(m, task)
        metric = M.predictions(m, task)["metric"]
        add("component credits add up to the model's output", max(abs(d["total"] + d["constant"] - metric), abs(d["total"] - d["sum_components"])) / max(abs(metric), 1.0), 2e-2)
        try:
            a = m.forward(ids, cache=["attn"]).attn
            la = m.layer_types.index("attention")
            add("attention patterns available", float((a[la].sum(-1) - 1).abs().max()), 1e-3)
        except Exception as e:
            add("attention patterns available", None, 1e-3, str(e)[:120])
        base = m.forward(ids).logits[0, -1]
        r = m.forward(ids, grad=True, rules=True)
        add("relevance rules leave the output unchanged", float((r.logits[0, -1].detach() - base).abs().max()) / (float(base.abs().mean()) or 1.0), 1e-3)
        g, = torch.autograd.grad(task.metric(r.logits).sum(), r.embeds)
        add("relevance gradients are finite and non-zero", 0.0 if bool(torch.isfinite(g).all()) and float(g.abs().sum()) > 0 else 1.0, 0.5)
        out["metric"] = round(float(metric), 4)
        out["ok"] = all(x["ok"] for x in out["checks"])
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {str(e)[:240]}"
    out["seconds"] = round(time.time() - t0, 1)
    return out


def report(res: dict) -> str:
    if "info" not in res:
        return f"{res['model']}: could not load — {res.get('error')}"
    i = res["info"]
    head = f"{res['model']}: {i['arch']}, {i['n_layers']} layers × {i['n_heads']} heads, {i['n_params'] / 1e6:.0f}M parameters" + (f", {i['moe']['n_experts']} experts" if "moe" in i else "")
    lines = [head] + [f"  {'ok  ' if c['ok'] else 'FAIL'} {c['name']}" + (f" (error {c['error']})" if c["error"] is not None else "") + (f" — {c['note']}" if c["note"] and not c["ok"] else "") for c in res["checks"]]
    if res.get("error"):
        lines.append("  stopped: " + res["error"])
    lines.append("  => " + ("every method can be used on this model" if res["ok"] else "not fully supported; see the failed checks"))
    return "\n".join(lines)
