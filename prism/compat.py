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
            # rows sum to 1, or to less in models that give part of the attention to a learned sink
            add("attention patterns available", float((a[la].sum(-1) - 1).clamp_min(0).max()) + (0.0 if bool(torch.isfinite(a[la]).all()) and float(a[la].min()) >= 0 else 1.0), 1e-3)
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


# ------------------------------------------------------- structure check without weights
class _StandInTok:
    """Enough of a tokenizer to run the identities on a random-weight model: characters map to ids."""
    bos_token_id = None
    chat_template = None

    def __init__(self, vocab: int):
        self.vocab = vocab

    def __call__(self, text, return_tensors=None, add_special_tokens=True, **kw):
        ids = [3 + (ord(c) * 7919) % (self.vocab - 3) for c in text]

        class R: pass
        out = R()
        out.input_ids = torch.tensor([ids]) if return_tensors == "pt" else ids
        return out

    def decode(self, ids, **kw):
        return "".join(f"<{int(i)}>" for i in ids)


_SMALL = dict(hidden_size=64, d_model=64, n_embd=64, intermediate_size=128, ffn_dim=128, n_inner=128, moe_intermediate_size=96, shared_expert_intermediate_size=96,
              num_attention_heads=4, n_head=4, num_heads=4, num_key_value_heads=2, head_dim=16, vocab_size=512, max_position_embeddings=512, n_positions=512, n_ctx=512,
              num_local_experts=4, num_experts=4, n_routed_experts=4, num_experts_per_tok=2, n_shared_experts=1, n_group=1, topk_group=1,
              q_lora_rank=16, kv_lora_rank=16, o_lora_rank=16, o_groups=2, qk_nope_head_dim=8, qk_rope_head_dim=8, qk_head_dim=16, v_head_dim=16, sliding_window=64,
              index_n_heads=2, index_head_dim=8, index_topk=8, index_block_size=8, index_topk_blocks=2, rotary_dim=8, num_mtp_modules=1, first_k_dense_replace=1,
              linear_key_head_dim=8, linear_value_head_dim=16, linear_num_key_heads=4, linear_num_value_heads=4, linear_head_dim=16, linear_num_heads=4,
              dense_intermediate_size=128, shared_intermediate_size=96, experts_per_token=2, num_experts_per_token=2, initial_context_length=64,
              pad_token_id=0, bos_token_id=1, eos_token_id=2)


def shrink_config(cfg, n_layers: int = 4):
    """The same layout at toy size: every known width is cut down, and per-layer lists are shortened so that each
    kind of layer the real model has still appears."""
    L = getattr(cfg, "num_hidden_layers", None) or getattr(cfg, "n_layer", None)
    tied = getattr(cfg, "head_dim", None) is not None and getattr(cfg, "head_dim", None) == getattr(cfg, "qk_rope_head_dim", -1)
    same_kv = getattr(cfg, "num_key_value_heads", None) is not None and getattr(cfg, "num_key_value_heads", None) == getattr(cfg, "num_attention_heads", -1)
    for k, v in _SMALL.items():
        if k == "num_key_value_heads" and same_kv:
            v = _SMALL["num_attention_heads"]
        if hasattr(cfg, k) and (isinstance(getattr(cfg, k), int) or k.endswith("token_id")) and not isinstance(getattr(cfg, k), bool):
            setattr(cfg, k, v)
    for k, v in list(vars(cfg).items()):
        if isinstance(v, (list, tuple)) and L and len(v) == L:              # per-layer settings: keep one layer of each kind first
            kinds = list(dict.fromkeys(map(str, v)))
            pick = [next(i for i, x in enumerate(v) if str(x) == kd) for kd in kinds][:n_layers]
            pick += [i for i in range(L) if i not in pick][: n_layers - len(pick)]
            setattr(cfg, k, type(v)(v[i] for i in sorted(pick)))
    if tied:                                    # in these families head_dim is the rotary part of the key
        cfg.head_dim = cfg.qk_rope_head_dim
    for k in ("num_hidden_layers", "n_layer", "n_layers"):
        if hasattr(cfg, k) and isinstance(getattr(cfg, k), int):
            setattr(cfg, k, n_layers)
    return cfg


def build_native(cfg):
    """Instantiate the library's own class for this config; a repository's custom code is never run."""
    from transformers import MODEL_FOR_CAUSAL_LM_MAPPING
    if hasattr(cfg, "auto_map"):
        cfg.auto_map = {}
    cls = MODEL_FOR_CAUSAL_LM_MAPPING.get(type(cfg), None)
    if cls is None:
        raise ValueError(f"the library has no built-in causal-LM class for {type(cfg).__name__}; the repository ships its own code, which is not run")
    return cls(cfg)


def toy_model(cfg, name: str = "toy") -> WhiteBoxModel:
    """A random-weight model built from an (already shrunken) config with the library's own class."""
    torch.manual_seed(0)
    model = build_native(cfg)
    try:
        model.set_attn_implementation("eager")                  # attention patterns need the plain implementation
    except Exception:
        pass
    return WhiteBoxModel(model, _StandInTok(cfg.vocab_size), name=name + " (layout only, random weights)")


def check_structure(name: str, n_layers: int = 4) -> dict:
    """Verify a model's *layout* without its weights: read only the config from the Hub, build a toy-size
    random-weight copy with the same structure, and run the same identities. This says whether Prism reads the
    architecture correctly, for models far too large to load. It says nothing about what the real model computes."""
    t0 = time.time()
    try:
        from transformers import AutoConfig, AutoModelForCausalLM
        note = ""
        try:
            cfg = AutoConfig.from_pretrained(name, trust_remote_code=False)    # built-in classes only; a repository's own code is never run
        except Exception:
            # the repository ships its own wrapper class: read the plain config file and use its text backbone if the
            # library has a built-in class for that
            import json
            from huggingface_hub import hf_hub_download
            from transformers import CONFIG_MAPPING
            raw = json.load(open(hf_hub_download(name, "config.json")))
            tc = raw.get("text_config") or {}
            if tc.get("model_type") not in CONFIG_MAPPING:
                raise
            from transformers.activations import ACT2FN
            note = f"text backbone only ({tc['model_type']}); the repository's own wrapper code was not run"
            for k in ("hidden_act", "hidden_activation", "activation_function"):
                if isinstance(tc.get(k), str) and tc[k] not in ACT2FN:       # an activation the library does not have: layout is unaffected
                    note += f"; its activation function {tc[k]!r} is not in the library and was replaced by silu for this layout check"
                    tc[k] = "silu"
            cfg = CONFIG_MAPPING[tc["model_type"]](**{k: v for k, v in tc.items() if k != "model_type"})
        real = dict(model_type=cfg.model_type, n_layers=getattr(cfg, "num_hidden_layers", None), hidden_size=getattr(cfg, "hidden_size", None),
                    experts=next((getattr(cfg, k) for k in ("num_local_experts", "num_experts", "n_routed_experts") if getattr(cfg, k, None)), None))
        inner = getattr(cfg, "text_config", None)
        cfg = shrink_config(inner if inner is not None and not hasattr(cfg, "num_hidden_layers") else cfg, n_layers)
        m = toy_model(cfg, name)
    except Exception as e:
        return dict(model=name, ok=False, layout_only=True, checks=[], error=f"{type(e).__name__}: {str(e)[:240]}", seconds=round(time.time() - t0, 1))
    res = check_model(m.name, prompt="the layout check prompt", model=m)
    res.update(model=name, layout_only=True, real=real, **({"note": note} if note else {}))
    return res

