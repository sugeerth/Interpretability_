"""White-box backend: any Hugging Face causal LM, instrumented through hooks.

The backend is architecture-agnostic. It locates the transformer blocks, the
attention / MLP output projections and the final norm by structure rather than
by model name, so GPT-2, Llama, Gemma, Qwen, Mistral, Phi, Pythia ... all go
through the same code path. Every method in ``prism.methods`` is written
against the small surface exposed here:

* ``forward``      one pass, returns a ``Cache`` of intermediate activations
* ``Hook``         an intervention at a named site (patch / ablate / steer)
* ``unembed_dir``  the frozen-norm linear read-out direction for a logit metric
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

import contextlib
import os
import re

import torch
import torch.nn.functional as F
from torch import nn

SITES = ("resid_pre", "attn_out", "mlp_out", "z", "neurons", "moe_weights")


@dataclass
class Hook:
    """Intervention: ``fn(tensor) -> tensor`` applied at ``site`` of ``layer``.

    Sites: resid_pre [B,T,d] · attn_out [B,T,d] · mlp_out [B,T,d] ·
    z [B,T,H*d_head] (per-head outputs before the attention out-projection) ·
    neurons [B,T,d_mlp] (post-nonlinearity MLP neurons).
    """
    site: str
    layer: int
    fn: Callable[[torch.Tensor], torch.Tensor]


@dataclass
class Cache:
    logits: torch.Tensor                      # [B,T,V]
    resid_pre: list = field(default_factory=list)   # L x [B,T,d]
    resid_final: Optional[torch.Tensor] = None      # [B,T,d] (input of final norm)
    attn_out: list = field(default_factory=list)
    mlp_out: list = field(default_factory=list)
    attn_scale: list = field(default_factory=list)  # L x [B,T,d] or None: elementwise scale a post-norm applied to the block output
    mlp_scale: list = field(default_factory=list)
    z: list = field(default_factory=list)
    neurons: list = field(default_factory=list)
    moe: list = field(default_factory=list)         # MoE models, cache=['moe']: L x {logits [B,T,E], weights [B,T,k], index [B,T,k]}
    embeds: Optional[torch.Tensor] = None
    attn: Optional[list] = None                     # L x [B,H,T,T] attention patterns (cache=['attn'])


def _first(obj, names):
    for n in names:
        cur = obj
        try:
            for part in n.split("."):
                cur = getattr(cur, part)
            if cur is not None:
                return cur
        except AttributeError:
            continue
    return None


def _in_out_matrix(mod) -> torch.Tensor:
    """Weight of a projection as [d_in, d_out] for nn.Linear and HF Conv1D."""
    w = mod.weight
    return w if type(mod).__name__ == "Conv1D" else w.T


class WhiteBoxModel:
    """An open-weights causal LM with named hook sites."""

    def __init__(self, model, tokenizer, name: str = "model", device: str = "cpu"):
        if device == "cpu":
            model = model.float()                # checkpoints stored in half precision do not run on CPU
        spread = getattr(model, "hf_device_map", None)       # loaded with device_map: already placed, possibly over several GPUs
        self.model, self.tok, self.name, self.device = (model if spread else model.to(device)).eval(), tokenizer, name, device
        for p in self.model.parameters():
            p.requires_grad_(False)
        base = _first(model, ["transformer", "model", "gpt_neox", "base_model"]) or model
        self.blocks = _first(base, ["h", "layers", "decoder.layers"])
        if self.blocks is None:
            raise ValueError(f"could not locate transformer blocks in {type(model).__name__}")
        self.final_norm = _first(base, ["ln_f", "norm", "final_layer_norm", "final_norm", "final_layernorm", "decoder.final_layer_norm", "embedding_norm"])
        self.unembed = model.get_output_embeddings()
        self.embed = model.get_input_embeddings()
        b0 = self.blocks[0]
        # The sequence mixer of a block. Newer models interleave attention with other mixers (Qwen3.5's gated
        # delta net "linear attention", LFM's short convolutions): each is read at the same sites as attention.
        self._attn = lambda b: _first(b, ["attn", "self_attn", "attention", "self_attention", "linear_attn", "conv", "sparse_attn", "indexed_attn", "attn_hc"])
        self._mlp = lambda b: _first(b, ["mlp", "feed_forward", "ffn", "block_sparse_moe", "moe"])
        self._attn_proj = lambda b: _first(self._attn(b), ["c_proj", "o_proj", "out_proj", "dense", "attention.out_proj"])
        self._mlp_proj = lambda b: _first(self._mlp(b), ["c_proj", "down_proj", "fc2", "dense_4h_to_h", "w2"])
        kinds = {"linear_attn": "linear attention", "conv": "convolution"}
        self.layer_types = [next((v for k, v in kinds.items() if getattr(b, k, None) is not None and self._attn(b) is getattr(b, k)), "attention")
                            for b in self.blocks]
        self.is_hybrid = any(t != "attention" for t in self.layer_types)
        # Gemma-style blocks normalise each sub-layer's output before adding it to the residual stream.
        # What enters the stream is then the post-norm output, so that is where attn_out / mlp_out are read.
        # (Llama-style blocks also have an attribute called post_attention_layernorm, but there it is the
        # MLP's *input* norm; only blocks that also have post_feedforward_layernorm use output norms.)
        real = lambda n: n if n is not None and not isinstance(n, nn.Identity) else None
        self.post_norm = real(_first(b0, ["post_feedforward_layernorm", "post_ffn_norm"])) is not None
        self._attn_post = lambda b: real(_first(b, ["post_attention_layernorm", "post_operator_norm"])) if self.post_norm else None
        self._mlp_post = lambda b: real(_first(b, ["post_feedforward_layernorm", "post_ffn_norm"])) if self.post_norm else None
        cfg = model.config
        self.n_layers = len(self.blocks)
        self.n_heads = getattr(cfg, "num_attention_heads", None) or getattr(cfg, "n_head")
        self.d_model = self.embed.weight.shape[1]
        # Mixture-of-experts feed-forward (Mixtral, Granite MoE, ...): a router sends each token to k of E expert
        # MLPs. The experts' hidden units are exposed as one flat neuron space [E * d_expert] in which a neuron of
        # an expert that was not chosen is 0 and a chosen one is scaled by its routing weight, so that
        # mlp_out == neurons @ mlp_proj_matrix holds exactly and every neuron-level method applies unchanged.
        self.resid_mult = float(getattr(cfg, "residual_multiplier", 1.0) or 1.0)     # block outputs are scaled by this before being added
        self.logit_scale = float(getattr(cfg, "logits_scaling", 1.0) or 1.0)         # logits are divided by this
        if any(self._attn(b) is None or self._mlp(b) is None for b in self.blocks):
            bad = next(b for b in self.blocks if self._attn(b) is None or self._mlp(b) is None)
            raise ValueError(f"block layout not recognised in {type(model).__name__}: children are {[n for n, _ in bad.named_children()]}")
        ex = getattr(self._mlp(b0), "experts", None)
        def known_moe(b):                       # the Granite / Mixtral expert layout: gate_up_proj [E, 2I, d], down_proj [E, d, I], no biases
            e = getattr(self._mlp(b), "experts", None)
            return (hasattr(e, "down_proj") and hasattr(e, "gate_up_proj") and e.gate_up_proj.dim() == 3 and e.gate_up_proj.shape[-1] == self.d_model
                    and e.down_proj.shape[1] == self.d_model and not any("bias" in n for n, _ in e.named_parameters())
                    and len(list(self._mlp(b).children())) == 2)          # router + experts only: no shared expert on the side
        self.is_moe = all(known_moe(b) for b in self.blocks) and len({tuple(self._mlp(b).experts.down_proj.shape) for b in self.blocks}) == 1
        dense = [self._mlp_proj(b) for b in self.blocks]
        uniform_dense = all(d is not None for d in dense) and len({_in_out_matrix(d).shape[0] for d in dense}) == 1 and not any(hasattr(self._mlp(b), "experts") for b in self.blocks)
        # Anything else (dense and expert layers mixed, expert layouts not known unit by unit): each feed-forward layer is
        # read through its *output coordinates* instead of its hidden units. Every sum stays exact; what is lost is the
        # per-hidden-unit view inside those layers.
        self.coarse_mlp = not self.is_moe and not uniform_dense
        self._router = lambda b: next(c for n, c in self._mlp(b).named_children() if n != "experts")
        if self.is_moe:
            self.n_experts, self.d_expert = ex.down_proj.shape[0], ex.down_proj.shape[2]
            self.top_k = getattr(cfg, "num_experts_per_tok", None)
            self.d_mlp = self.n_experts * self.d_expert
        elif self.coarse_mlp:
            self.d_mlp = self.d_model
        else:
            self.d_mlp = _in_out_matrix(self._mlp_proj(b0)).shape[0]
        projs = [self._attn_proj(b) for b in self.blocks]
        widths = {_in_out_matrix(p).shape[0] for p in projs if p is not None and getattr(p, "weight", None) is not None and p.weight.dim() == 2}
        # Same fallback for the sequence mixers: when a mixer has no single output projection (low-rank or grouped
        # outputs) or mixers differ in width, "heads" become equal groups of the mixer's output coordinates.
        self.coarse_attn = any(p is None or getattr(p, "weight", None) is None or p.weight.dim() != 2 for p in projs) or len(widths) != 1 \
            or next(iter(widths)) % self.n_heads != 0
        if self.coarse_attn and self.d_model % self.n_heads:
            raise ValueError(f"cannot split {self.d_model} output coordinates into {self.n_heads} groups")
        self.d_z = self.d_model if self.coarse_attn else next(iter(widths))

    # ------------------------------------------------------------------ load
    @classmethod
    def load(cls, name: str = "gpt2", device: Optional[str] = None, **kw) -> "WhiteBoxModel":
        from transformers import AutoModelForCausalLM, AutoTokenizer
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # Large models: PRISM_DTYPE=float16|bfloat16 halves memory on GPU; PRISM_DEVICE_MAP=auto spreads layers over
        # every visible GPU (needs the accelerate package). Both can also be passed as dtype= / device_map=.
        dt = kw.pop("dtype", None) or os.environ.get("PRISM_DTYPE")
        if dt and device != "cpu":
            kw["torch_dtype"] = getattr(torch, dt) if isinstance(dt, str) else dt
        dm = kw.pop("device_map", None) or os.environ.get("PRISM_DEVICE_MAP")
        if dm and device != "cpu":
            kw["device_map"] = dm
        try:                                   # eager attention exposes attention patterns
            model = AutoModelForCausalLM.from_pretrained(name, attn_implementation="eager", **kw)
        except (TypeError, ValueError):
            model = AutoModelForCausalLM.from_pretrained(name, **kw)
        return cls(model, AutoTokenizer.from_pretrained(name), name=name, device=device)

    def info(self) -> dict:
        return dict(name=self.name, n_layers=self.n_layers, n_heads=self.n_heads, d_model=self.d_model,
                    d_mlp=self.d_mlp, **(dict(moe=dict(n_experts=self.n_experts, top_k=self.top_k, d_expert=self.d_expert)) if self.is_moe else {}), n_params=sum(p.numel() for p in self.model.parameters()),
                    arch=type(self.model).__name__, access="open-weights",
                    **(dict(layer_types=self.layer_types) if self.is_hybrid else {}),
                    **(dict(mlp_units="output coordinates") if self.coarse_mlp else {}),
                    **(dict(head_units="groups of output coordinates") if self.coarse_attn else {}))

    # ---------------------------------------------------------------- tokens
    def encode(self, text: str) -> torch.Tensor:
        ids = self.tok(text, return_tensors="pt").input_ids
        bos = self.tok.bos_token_id
        if bos is not None and (ids.shape[1] == 0 or ids[0, 0] != bos) and type(self.model).__name__.startswith("GPT2"):
            ids = torch.cat([torch.tensor([[bos]]), ids], 1)   # GPT-2 behaves better with a BOS anchor
        return ids.to(self.device)

    def str_tokens(self, ids) -> list:
        return [self.tok.decode([int(i)]) for i in (ids[0] if ids.dim() == 2 else ids)]

    def token_id(self, s: str) -> int:
        ids = self.tok(s, add_special_tokens=False).input_ids
        if not ids:
            raise ValueError(f"empty token string {s!r}")
        return ids[0]

    # --------------------------------------------------------------- forward
    @contextlib.contextmanager
    def relevance_rules(self):
        """Run forward passes whose *values* are unchanged but whose gradients follow the
        layer-wise relevance propagation rules used by relevance patching (RelP, Rezaei Jafari
        et al. 2025): normalisation scales, attention patterns and expert routing are treated as
        constants, an activation ``f(x)`` back-propagates as the constant slope ``f(x)/x``, and
        a gated product splits its gradient in half between the two branches."""
        handles, real = [], (F.softmax, torch.softmax, torch.Tensor.softmax)

        def swap(out, lin):                      # value of out, gradient of lin
            return out.detach() + lin - lin.detach()

        def norm_hook(mod, args, out):
            x = args[0]
            if not (torch.is_tensor(out) and torch.is_tensor(x) and out.shape == x.shape and out.requires_grad):
                return None
            if isinstance(mod, nn.LayerNorm):
                c = x - x.mean(-1, keepdim=True)
                k = torch.rsqrt(c.pow(2).mean(-1, keepdim=True) + mod.eps).detach()
                return swap(out, c * k * (mod.weight if mod.weight is not None else 1.0))
            k = torch.where(x.abs() > 1e-6, out / x, torch.zeros_like(out)).detach()
            return swap(out, x * k)

        def act_hook(mod, args, out):
            x = args[0]
            if not (torch.is_tensor(out) and out.shape == x.shape and out.requires_grad):
                return None
            return swap(out, x * torch.where(x.abs() > 1e-6, out / x, torch.zeros_like(out)).detach())

        def half(mod, args):
            x = args[0]
            return (swap(x, 0.5 * x),) + tuple(args[1:]) if x.requires_grad else None

        for name, mod in self.model.named_modules():
            cn = type(mod).__name__
            if "Norm" in cn and not list(mod.children()):
                handles.append(mod.register_forward_hook(norm_hook))
            elif re.search(r"(GELU|SiLU|ReLU|Swish|Mish|Activation)", cn) and not list(mod.children()):
                handles.append(mod.register_forward_hook(act_hook))
            elif hasattr(mod, "gate_proj") and hasattr(mod, "up_proj") and hasattr(mod, "down_proj"):
                handles.append(mod.down_proj.register_forward_pre_hook(half))
        frozen = lambda fn: (lambda *a, **k: fn(*a, **k).detach())
        F.softmax, torch.softmax, torch.Tensor.softmax = frozen(real[0]), frozen(real[1]), frozen(real[2])
        try:
            yield self
        finally:
            F.softmax, torch.softmax, torch.Tensor.softmax = real
            for h in handles:
                h.remove()

    def forward(self, ids=None, embeds=None, hooks: Iterable[Hook] = (), cache: Iterable[str] = (),
                grad: bool = False, rules: bool = False) -> Cache:
        if rules:
            with self.relevance_rules():
                return self.forward(ids, embeds, hooks, cache, grad)
        """Run the model. ``cache`` selects which sites to record; with
        ``grad=True`` the recorded tensors stay in the autograd graph."""
        want, by = set(cache), {}
        for h in hooks:
            by.setdefault((h.site, h.layer), []).append(h)
        out = Cache(logits=None)
        handles = []

        def edit(site, layer, t):
            for h in by.get((site, layer), ()):
                t = h.fn(t)
            return t

        def keep(lst, t):
            lst.append(t if grad else t.detach())

        def pre_block(layer):
            def f(mod, args, kwargs):
                key = None if args else next(k for k in ("hidden_states", "x") if k in kwargs)
                t = edit("resid_pre", layer, args[0] if args else kwargs[key])
                if "resid_pre" in want:
                    keep(out.resid_pre, t)
                if args:
                    return (t,) + tuple(args[1:]), kwargs
                kwargs[key] = t
                return args, kwargs
            return f

        def pre_proj(site, layer, store):
            def f(mod, args):
                t = edit(site, layer, args[0])
                if site in want:
                    keep(store, t)
                return (t,) + tuple(args[1:])
            return f

        def post(site, layer, store, scales=None):
            rm = self.resid_mult

            def f(mod, args, res):
                is_tuple = isinstance(res, tuple)
                raw = res[0] if is_tuple else res
                # attn_out / mlp_out are what enters the residual stream: models that scale each block's output
                # by a constant (Granite's residual_multiplier) are read and edited in that scaled space
                t = edit(site, layer, raw * rm if rm != 1 else raw)
                if site in want:
                    keep(store, t)
                if scales is not None:
                    scales.append(None if rm == 1 else torch.full_like(raw, rm).detach())
                t = t / rm if rm != 1 else t
                return (t,) + tuple(res[1:]) if is_tuple else t
            return f

        def post_normed(site, layer, store, scales):
            def f(mod, args, res):
                raw = args[0]
                # RMS-type norms act as an elementwise scale that is constant per position: y = x * (g / rms(x)).
                # Freezing that scale makes each head's and neuron's contribution to the stream linear again.
                scales.append(torch.where(raw.abs() > 1e-9, res / raw, torch.zeros_like(res)).detach())
                t = edit(site, layer, res)
                if site in want:
                    keep(store, t)
                return t
            return f

        def moe_router(layer, block, stash):
            ex = self._mlp(block).experts

            def f(mod, args, res):
                logits, w, idx = res
                for h in by.get(("moe_weights", layer), ()):                 # fn(weights [N,k], index [N,k]) -> weights
                    w = h.fn(w, idx)
                x = stash["x"]
                B, T, Hd = x.shape
                if "moe" in want:
                    out.moe.append(dict(logits=logits.detach().view(B, T, -1), weights=w.detach().view(B, T, -1), index=idx.view(B, T, -1)))
                if "neurons" in want or ("neurons", layer) in by:
                    flat, I = x.reshape(-1, Hd), self.d_expert
                    cols = []
                    for e in range(self.n_experts):                           # each expert's hidden units, 0 where it was not chosen
                        chosen = (idx == e)
                        rows = chosen.any(-1)
                        col = flat.new_zeros(flat.shape[0], I)
                        if rows.any():
                            gate, up = (flat[rows] @ ex.gate_up_proj[e].T).chunk(2, dim=-1)
                            col = col.index_add(0, rows.nonzero()[:, 0], ex.act_fn(gate) * up * (w * chosen)[rows].sum(-1, keepdim=True))
                        cols.append(col)
                    neurons = torch.cat(cols, -1).view(B, T, -1)
                    stash["neurons"] = neurons
                    if "neurons" in want:
                        keep(out.neurons, neurons)
                return logits, w, idx
            return f

        def moe_rebuild(layer, stash):
            def f(mod, args, res):                                            # neuron edits: rebuild the layer output from edited neurons
                return edit("neurons", layer, stash["neurons"]) @ self.mlp_proj_matrix(layer)
            return f

        def pre_final(mod, args):
            if "resid_final" in want or "resid_pre" in want:
                out.resid_final = args[0] if grad else args[0].detach()

        sites_used = want | {s for s, _ in by}
        for l, b in enumerate(self.blocks):
            if "resid_pre" in sites_used:
                handles.append(b.register_forward_pre_hook(pre_block(l), with_kwargs=True))
            if "z" in sites_used and self.coarse_attn:
                def coarse_z(mod, args, res, l=l):
                    is_tuple = isinstance(res, tuple)
                    t = edit("z", l, res[0] if is_tuple else res)
                    if "z" in want:
                        keep(out.z, t)
                    return (t,) + tuple(res[1:]) if is_tuple else t
                handles.append(self._attn(b).register_forward_hook(coarse_z))
            elif "z" in sites_used:
                handles.append(self._attn_proj(b).register_forward_pre_hook(pre_proj("z", l, out.z)))
            if self.is_moe and sites_used & {"neurons", "moe", "moe_weights"}:
                stash = {}
                handles.append(self._mlp(b).register_forward_pre_hook(lambda mod, args, stash=stash: stash.__setitem__("x", args[0])))
                handles.append(self._router(b).register_forward_hook(moe_router(l, b, stash)))
                if ("neurons", l) in by:
                    handles.append(self._mlp(b).register_forward_hook(moe_rebuild(l, stash)))
            elif self.coarse_mlp and "neurons" in sites_used:
                def coarse(mod, args, res, l=l):
                    is_tuple = isinstance(res, tuple)
                    t = edit("neurons", l, res[0] if is_tuple else res)
                    if "neurons" in want:
                        keep(out.neurons, t)
                    return (t,) + tuple(res[1:]) if is_tuple else t
                handles.append(self._mlp(b).register_forward_hook(coarse))
            elif "neurons" in sites_used:
                handles.append(self._mlp_proj(b).register_forward_pre_hook(pre_proj("neurons", l, out.neurons)))
            for site, mod, pn, store, scales in (("attn_out", self._attn(b), self._attn_post(b), out.attn_out, out.attn_scale),
                                                 ("mlp_out", self._mlp(b), self._mlp_post(b), out.mlp_out, out.mlp_scale)):
                if site not in sites_used:
                    continue
                if pn is None:
                    handles.append(mod.register_forward_hook(post(site, l, store, scales)))
                else:
                    handles.append(pn.register_forward_hook(post_normed(site, l, store, scales)))
        if self.final_norm is not None:
            handles.append(self.final_norm.register_forward_pre_hook(pre_final))
        try:
            with torch.set_grad_enabled(grad):
                if embeds is None:
                    embeds = self.embed(ids)
                    if grad:                      # parameters are frozen; the graph starts at the embeddings
                        embeds = embeds.detach().requires_grad_(True)
                out.embeds = embeds
                res = self.model(inputs_embeds=embeds, output_attentions="attn" in want)
                out.logits = res.logits
                if "attn" in want:
                    if not res.attentions or res.attentions[0] is None:
                        raise RuntimeError("this model does not return attention patterns; load it with attn_implementation='eager'")
                    got = [a if grad or a is None else a.detach() for a in res.attentions]
                    if len(got) != self.n_layers:        # hybrids return patterns for their attention layers only
                        it = iter([a for a in got if a is not None])
                        got = [next(it, None) if t == "attention" else None for t in self.layer_types]
                    ref = next((a for a in got if a is not None), None)
                    if ref is None:
                        raise RuntimeError("this model does not return attention patterns; load it with attn_implementation='eager'")
                    # layers that mix tokens without attention have no pattern: an all-zero one marks them (see layer_types)
                    out.attn = [a if a is not None else torch.zeros_like(ref) for a in got]
        finally:
            for h in handles:
                h.remove()
        if not grad:
            out.logits = out.logits.detach()
        return out

    # --------------------------------------------------------------- readout
    def W_U(self) -> torch.Tensor:
        return self.unembed.weight                      # [V,d]

    def lens(self, resid: torch.Tensor) -> torch.Tensor:
        """Logit lens: final norm + unembed applied to any residual state."""
        with torch.no_grad():
            return self.unembed(self.final_norm(resid) if self.final_norm is not None else resid) / self.logit_scale

    def unembed_dir(self, resid_final: torch.Tensor, weights: dict):
        """Direction ``d`` with ``metric ≈ Σ_components (component · d)``.

        ``weights`` maps token id -> coefficient of that token's logit in the
        metric (``{target: 1, contrast: -1}`` for a logit difference). The
        final norm is linearised by freezing its scale at the value it takes
        on the real residual stream (the standard direct-logit-attribution
        convention). Returns (d, exact) where ``exact`` is False if the norm
        type was not recognised and no frozen-scale map could be verified
        against the true output.
        """
        u = sum(w * self.W_U()[t] for t, w in weights.items()) / self.logit_scale
        n, x = self.final_norm, resid_final.detach()
        if n is None:
            return u, True
        y = n(x)
        if isinstance(n, nn.LayerNorm):
            g = n.weight if n.weight is not None else torch.ones_like(x)
            v = g * u
            sigma = (x.var(-1, unbiased=False) + n.eps).sqrt()
            return (v - v.mean()) / sigma, True
        w = getattr(n, "weight", None)
        rms = x.pow(2).mean(-1).sqrt()
        for g in ([w, 1 + w] if w is not None else [torch.ones_like(x)]):   # RMSNorm, Gemma-style RMSNorm
            if torch.allclose(x / rms * g, y, rtol=2e-2, atol=2e-2):
                return g * u / rms, True
        return u * (y.norm() / x.norm()), False

    def head_outputs(self, c: Cache, layer: int) -> torch.Tensor:
        """Each head's contribution to the residual stream, [B,T,H,d] (needs 'z' and 'attn_out' cached).
        With a post-norm the frozen scale of that run is applied, so the heads sum to attn_out."""
        W, dh = self.attn_proj_matrix(layer), self.d_z // self.n_heads
        z = c.z[layer]
        out = torch.stack([z[..., h * dh:(h + 1) * dh] @ W[h * dh:(h + 1) * dh] for h in range(self.n_heads)], -2)
        sc = c.attn_scale[layer] if c.attn_scale else None
        return out if sc is None else out * sc.unsqueeze(-2)

    def attn_proj_matrix(self, layer: int) -> torch.Tensor:
        if self.coarse_attn:
            return torch.eye(self.d_model, device=self.device, dtype=next(self.model.parameters()).dtype)
        return _in_out_matrix(self._attn_proj(self.blocks[layer]))    # [H*d_head, d]

    def mlp_in_matrix(self, layer: int) -> Optional[torch.Tensor]:
        """Input weights of the MLP neurons as [d, d_mlp], or None if the layout is not recognised
        (gated MLPs have two input projections; the ungated one is returned)."""
        if self.is_moe or self.coarse_mlp:
            return None
        mod = _first(self._mlp(self.blocks[layer]), ["c_fc", "up_proj", "fc1", "dense_h_to_4h", "fc_in"])
        return None if mod is None else _in_out_matrix(mod)

    def mlp_proj_matrix(self, layer: int) -> torch.Tensor:
        if self.is_moe:                                               # experts' output weights stacked: [E * d_expert, d]
            dp = self._mlp(self.blocks[layer]).experts.down_proj      # [E, d, d_expert]
            return dp.permute(0, 2, 1).reshape(-1, dp.shape[1])
        if self.coarse_mlp:                                           # units are the layer's output coordinates
            return torch.eye(self.d_model, device=self.device, dtype=next(self.model.parameters()).dtype)
        return _in_out_matrix(self._mlp_proj(self.blocks[layer]))     # [d_mlp, d]
