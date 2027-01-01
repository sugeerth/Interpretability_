"""Run a model far larger than memory by streaming its weights, and switch its parts off while it runs.

The model is built from its configuration with the library's own classes (``trust_remote_code=False``), on the
``meta`` device, so it holds no weights. Each decoder layer fetches its tensors just before it runs (HTTP range reads
from the Hub, or reads from a local folder) and drops them after. Of a mixture-of-experts layer only the experts the
router actually picks for the prompt's tokens are fetched. The embedding contributes only the prompt's rows. So a
120B-parameter model whose active path is a few billion parameters runs on a 4-CPU, 15 GB machine, using the
library's own code for attention, routing and experts.

The prompt runs in two passes: every token but the last, with a key-value cache, then the last token on that cache.
Interventions act at the last position (the one that predicts the answer), so testing one re-runs only the last token
through the layers after it, on weights already in memory:

    switch off one expert at one layer          ``("expert", layer, expert)``   its routing weight is set to zero
    switch off a layer's attention output       ``("attn", layer)``
    switch off a layer's whole feed-forward     ``("mlp", layer)``

``credit`` splits the logit gap between two tokens exactly over the embedding, each layer's attention, each layer's
feed-forward and, inside it, each routed expert (final norm scale held at its value on this run). These shares are
credited, not measured; the investigator tests them by switching the parts off.
"""
from __future__ import annotations

import copy
import json
import os
import re
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import urllib.request
from collections import OrderedDict
from pathlib import Path
from typing import Optional

import torch
from torch import nn

DT = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "U8": torch.uint8, "I8": torch.int8,
      "I32": torch.int32, "I64": torch.int64, "F8_E4M3": torch.float8_e4m3fn}
BYTES = {"BF16": 2, "F16": 2, "F32": 4, "U8": 1, "I8": 1, "I32": 4, "I64": 8, "F8_E4M3": 1}


# ------------------------------------------------------------------------------------------------ weight source
class Source:
    """Tensors of a safetensors checkpoint by name, from a Hub repository (range reads) or a local folder.
    ``rows`` reads only a slice of the first dimension, which is contiguous on disk."""

    def __init__(self, repo: str, revision: str = "main"):
        self.repo, self.revision, self.local = repo, revision, Path(repo).is_dir()
        self._hdr, self.bytes_read, self.reads = {}, 0, 0
        self._loc, self._tl, self._lock = {}, threading.local(), threading.Lock()
        idx = self._json("model.safetensors.index.json")
        if idx is not None:
            self.index = idx["weight_map"]
        else:
            self.index = {k: "model.safetensors" for k in self._header("model.safetensors")[0] if k != "__metadata__"}

    def _url(self, f):
        return f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{f}"

    def _json(self, f):
        if self.local:
            p = Path(self.repo) / f
            return json.loads(p.read_text()) if p.exists() else None
        try:
            return json.loads(urllib.request.urlopen(self._url(f), timeout=60).read())
        except Exception:
            return None

    def _get(self, f, a, b, tries=6):
        with self._lock:
            self.bytes_read += b - a + 1; self.reads += 1
        if self.local:
            with open(Path(self.repo) / f, "rb") as fh:
                fh.seek(a); return fh.read(b - a + 1)
        import requests
        if not hasattr(self._tl, "s"):
            self._tl.s = requests.Session()                      # one keep-alive session per thread
        for k in range(tries):
            try:
                if f not in self._loc:                           # follow the Hub's redirect once per file, then read the CDN directly
                    r = self._tl.s.head(self._url(f), allow_redirects=False, timeout=60)
                    loc = r.headers.get("location") or self._url(f)
                    self._loc[f] = ("https://huggingface.co" + loc) if loc.startswith("/") else loc
                r = self._tl.s.get(self._loc[f], headers={"Range": f"bytes={a}-{b}"}, timeout=300)
                if r.status_code in (403, 404, 410):
                    self._loc.pop(f, None)                       # signed link expired: resolve again
                elif len(r.content) == b - a + 1:
                    return r.content
            except Exception:
                self._loc.pop(f, None)
            time.sleep(min(30, 2 ** k))
        raise RuntimeError(f"could not read {f} bytes {a}-{b}")

    def _header(self, f):
        if f not in self._hdr:
            n = struct.unpack("<Q", self._get(f, 0, 7))[0]
            self._hdr[f] = (json.loads(self._get(f, 8, 7 + n)), 8 + n)
        return self._hdr[f]

    def meta(self, name):
        h, off = self._header(self.index[name])
        return h[name], off

    def __contains__(self, name):
        return name in self.index

    def get(self, name, rows: Optional[slice] = None) -> torch.Tensor:
        m, off = self.meta(name)
        a, b = m["data_offsets"]; shape = list(m["shape"]); dt = m["dtype"]
        if rows is not None:
            per = BYTES[dt]
            for s in shape[1:]:
                per *= s
            r0, r1 = rows.start, rows.stop
            a, b = a + r0 * per, a + r1 * per
            shape[0] = r1 - r0
        raw = self._get(self.index[name], off + a, off + b - 1)
        return torch.frombuffer(bytearray(raw), dtype=DT[dt]).reshape(shape)

    def rows(self, name, ids) -> torch.Tensor:
        """Selected rows of a matrix (embedding rows for the prompt's tokens), one read per distinct row."""
        ids = list(ids)
        got = {i: self.get(name, slice(i, i + 1))[0] for i in sorted(set(ids))}
        return torch.stack([got[i] for i in ids])

    def total_parameters(self) -> dict:
        """Parameter and byte counts from every shard's header (headers only)."""
        n = by = 0
        dts = {}
        for f in sorted(set(self.index.values())):
            h, _ = self._header(f)
            for k, m in h.items():
                if k == "__metadata__":
                    continue
                c = 1
                for s in m["shape"]:
                    c *= s
                packed = 2 if m["dtype"] == "U8" and k.endswith("_blocks") else 1      # two 4-bit values per byte
                n += c * packed; by += m["data_offsets"][1] - m["data_offsets"][0]; dts[m["dtype"]] = dts.get(m["dtype"], 0) + c
        return dict(parameters=n, bytes=by, dtypes=dts, shards=len(set(self.index.values())))


# ------------------------------------------------------------------------------------------------ the model
def _set(module: nn.Module, name: str, t: torch.Tensor):
    if name in module._parameters:
        module._parameters[name] = nn.Parameter(t, requires_grad=False)
    else:
        module._buffers[name] = t


def _lastrow(h):
    return h[-1] if h.dim() == 2 else h[0, -1]


def _setlast(h, v):
    h = h.clone()
    if h.dim() == 2:
        h[-1] = v
    else:
        h[0, -1] = v
    return h


def _nbytes(t):
    return sum(_nbytes(x) for x in t[1:]) if isinstance(t, tuple) else t.numel() * t.element_size()


def _unpack(t):
    if isinstance(t, tuple):
        from transformers.integrations.mxfp4 import convert_moe_packed_tensors
        return convert_moe_packed_tensors(t[1], t[2], dtype=torch.bfloat16)[0]
    return t


def _experts_modules(layer: nn.Module):
    out = []
    for n, m in layer.named_modules():
        ps = dict(m.named_parameters(recurse=False))
        E = getattr(m, "num_experts", None)
        if E and any(p.dim() >= 2 and p.shape[0] == E for p in ps.values()) and ("gate_up_proj" in ps or "down_proj" in ps):
            out.append((n, m))
    return out


class StreamedModel:
    def __init__(self, repo: str, expert_cache_gb: float = 6.0, dtype=torch.float32, say=print):
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        self.repo, self.say, self.dtype = repo, say, dtype
        self.src = Source(repo)
        cfg = AutoConfig.from_pretrained(repo, trust_remote_code=False)        # built-in classes only
        self.quant = (getattr(cfg, "quantization_config", None) or {})
        if isinstance(self.quant, dict) and self.quant:
            cfg.quantization_config = None
            try:
                delattr(cfg, "quantization_config")
            except Exception:
                pass
        cfg._attn_implementation = "eager"
        try:
            cfg._experts_implementation = "eager"
        except Exception:
            pass
        self.cfg = cfg
        with torch.device("meta"):
            self.model = AutoModelForCausalLM.from_config(cfg, dtype=dtype)
        self.model.eval()
        try:
            self.tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=False)
        except Exception:
            self.tok = None
        base = self.model.model
        self.base, self.layers = base, base.layers
        # rotary tables are computed at construction: rebuild them on the CPU
        for n, m in list(base.named_modules()):
            if "rotary" in type(m).__name__.lower() and any(b.is_meta for b in m.buffers()):
                parent = base.get_submodule(n.rsplit(".", 1)[0]) if "." in n else base
                setattr(parent, n.rsplit(".", 1)[-1], type(m)(config=cfg))
        # name map: layer index and the rest of the key -> checkpoint key, whatever prefix the checkpoint uses
        self.keys = {}
        for k in self.src.index:
            mm = re.match(r".*?layers\.(\d+)\.(.*)$", k)
            if mm:
                self.keys[(int(mm.group(1)), mm.group(2))] = k
            else:
                self.keys[(None, k.split("model.")[-1] if "embed_tokens" in k or k.endswith("norm.weight") else k)] = k
        self.n_layers = len(self.layers)
        self.experts = {i: _experts_modules(l) for i, l in enumerate(self.layers)}
        self.is_moe = any(self.experts.values())
        self.layer_cache = {}                                    # layer -> {param name: tensor (bf16)}
        self.expert_cache = OrderedDict()                        # (layer, expert) -> dict of tensors
        self.expert_cache_bytes, self.expert_cache_limit = 0, expert_cache_gb * 1e9
        self._embed_key = next(k for k in self.src.index if k.endswith("embed_tokens.weight") or k.endswith("wte.weight") or k.endswith("embed_tokens.weight"))
        self._head_key = next((k for k in self.src.index if k.endswith("lm_head.weight")), None) or self._embed_key
        self._head = None
        self.ko, self.rec, self.layer_idx, self.track, self.full = [], None, None, None, None
        for n, t in list(base.named_parameters()) + list(base.named_buffers()):   # final norm and any other global tensor
            if n.startswith("layers.") or n.startswith("embed_tokens.") or not t.is_meta:
                continue
            k = next((k for k in self.src.index if "layers." not in k and (k == "model." + n or k.endswith("." + n) or k == n)), None)
            if k is None:
                raise KeyError(f"no checkpoint tensor for {n}")
            mod, _, attr = n.rpartition(".")
            _set(base.get_submodule(mod) if mod else base, attr, self.src.get(k).to(dtype))
        self._install()
        self.fetch_seconds = 0.0

    # ---------------------------------------------------------------------------------------- weights
    def _ck(self, L, rest):
        k = self.keys.get((L, rest))
        if k is None:
            raise KeyError(f"layer {L}: no checkpoint tensor for {rest}")
        return k

    def _load_layer(self, L):
        layer = self.layers[L]
        skip = {n for n, _ in self.experts[L]}
        if L not in self.layer_cache:
            t0 = time.time(); got = {}
            want = [(n, p) for n, p in list(layer.named_parameters()) + [(n, b) for n, b in layer.named_buffers() if b.is_meta]
                    if not any(n == s or n.startswith(s + ".") for s in skip)]
            for n, _ in want:
                if self.keys.get((L, n)) is None:
                    raise KeyError(f"layer {L}: no checkpoint tensor for {n}")
            with ThreadPoolExecutor(8) as ex:
                fetched = list(ex.map(lambda np_: self.src.get(self.keys[(L, np_[0])]), want))
            for (n, p), t in zip(want, fetched):
                key = self.keys[(L, n)]
                if tuple(t.shape) != tuple(p.shape):
                    if t.dim() == 2 and tuple(t.T.shape) == tuple(p.shape):
                        t = t.T
                    else:
                        raise ValueError(f"{key}: checkpoint {list(t.shape)} vs model {list(p.shape)}")
                got[n] = t.to(torch.bfloat16) if t.is_floating_point() and t.dtype != torch.float32 else t
            self.layer_cache[L] = got
            self.fetch_seconds += time.time() - t0
        for n, t in self.layer_cache[L].items():
            mod, _, attr = n.rpartition(".")
            _set(layer.get_submodule(mod) if mod else layer, attr, t.to(self.dtype) if t.is_floating_point() else t)

    def _unload_layer(self, L):
        self.layers[L].to("meta")

    def _expert_tensors(self, L, e, mod, mname) -> dict:
        key = (L, mname, e)
        with self.src._lock:
            if key in self.expert_cache:
                self.expert_cache.move_to_end(key)
                return self.expert_cache[key]
        t0 = time.time()
        ps = dict(mod.named_parameters(recurse=False))
        out = {}
        pre = (mname + "." if mname else "")
        for pn, p in ps.items():
            fused = self.keys.get((L, pre + pn))
            if fused is not None:                                            # stored fused: [experts, ...]
                t = self.src.get(fused, slice(e, e + 1))[0]
            elif (L, pre + pn + "_blocks") in self.keys:                     # mxfp4 packed (gpt-oss): cached packed, unpacked on use
                b = self.src.get(self._ck(L, pre + pn + "_blocks"), slice(e, e + 1))
                s = self.src.get(self._ck(L, pre + pn + "_scales"), slice(e, e + 1))
                out[pn] = ("mxfp4", b, s)
                continue
            elif pn == "gate_up_proj":                                       # one tensor per expert (Qwen, DeepSeek, ...)
                g = self.src.get(self._ck(L, f"{pre}{e}.gate_proj.weight"))
                u = self.src.get(self._ck(L, f"{pre}{e}.up_proj.weight"))
                t = torch.cat([self._deq(L, f"{pre}{e}.gate_proj", g), self._deq(L, f"{pre}{e}.up_proj", u)], 0)
            elif pn == "down_proj":
                t = self._deq(L, f"{pre}{e}.down_proj", self.src.get(self._ck(L, f"{pre}{e}.down_proj.weight")))
            else:
                raise KeyError(f"layer {L}: cannot find expert tensor {pn}")
            want = tuple(p.shape[1:])
            if tuple(t.shape) != want:
                if t.dim() == 2 and tuple(t.T.shape) == want:
                    t = t.T.contiguous()
                else:
                    raise ValueError(f"layer {L} expert {e} {pn}: {list(t.shape)} vs {list(want)}")
            out[pn] = t.to(torch.bfloat16) if t.is_floating_point() and t.dtype != torch.float32 else t
        nb = sum(_nbytes(t) for t in out.values())
        with self.src._lock:
            self.expert_cache[key] = out; self.expert_cache_bytes += nb
            while self.expert_cache_bytes > self.expert_cache_limit and len(self.expert_cache) > 1:
                _, old = self.expert_cache.popitem(last=False)
                self.expert_cache_bytes -= sum(_nbytes(t) for t in old.values())
        return out

    def _deq(self, L, stem, w):
        """Block-scaled fp8 weights (DeepSeek-style ``weight_scale_inv``, 128x128 blocks) to bf16."""
        if w.dtype != torch.float8_e4m3fn:
            return w
        s = self.src.get(self._ck(L, stem + ".weight_scale_inv")).float()
        bs = (-(-w.shape[0] // s.shape[0]), -(-w.shape[1] // s.shape[1]))
        s = s.repeat_interleave(bs[0], 0).repeat_interleave(bs[1], 1)[: w.shape[0], : w.shape[1]]
        return (w.float() * s).to(torch.bfloat16)

    # ---------------------------------------------------------------------------------------- hooks
    def _install(self):
        for L, layer in enumerate(self.layers):
            layer.register_forward_pre_hook(lambda m, a, L=L: self._pre(L))
            layer.register_forward_hook(lambda m, a, o, L=L: self._post(L, o))
            attn = getattr(layer, "self_attn", None) or getattr(layer, "attention", None) or getattr(layer, "linear_attn", None)
            mlp = getattr(layer, "mlp", None) or getattr(layer, "feed_forward", None) or getattr(layer, "block_sparse_moe", None)
            if attn is not None:
                attn.register_forward_hook(lambda m, a, o, L=L: self._part(L, "attn", o))
                o = getattr(attn, "o_proj", None) or getattr(attn, "dense", None)
                if isinstance(o, nn.Linear):
                    o.register_forward_pre_hook(lambda m, a, L=L: self._heads(L, m, a))
            if mlp is not None:
                mlp.register_forward_hook(lambda m, a, o, L=L: self._part(L, "mlp", o))
            for mname, mod in self.experts[L]:
                orig = mod.forward
                mod.forward = (lambda *a, _o=orig, _m=mod, _n=mname, L=L, **k: self._experts(L, _m, _n, _o, *a, **k))

    def _pre(self, L):
        self.layer_idx = L
        if self.rec is None and (L % 6 == 0 or L == self.n_layers - 1):
            self.say(f"  layer {L}/{self.n_layers}: {self.src.bytes_read / 1e9:.1f} GB fetched, experts cached {self.expert_cache_bytes / 1e9:.1f} GB")
        self._load_layer(L)

    def _post(self, L, out):
        if self.track is not None:                               # every position's output, for patching later
            h = out[0] if isinstance(out, tuple) else out
            self.track.setdefault(L, []).append((h[0] if h.dim() == 3 else h).detach().float().clone())
        if self.rec is not None:
            h = out[0] if isinstance(out, tuple) else out
            self.rec["resid"][L] = _lastrow(h).detach().float().clone()
        self._unload_layer(L)

    def _heads(self, L, o, args):
        """Per-head writes at the last position (the output projection's input, split by head), and head switch-offs."""
        if self.rec is None or not self.rec.get("last"):
            return None
        x = args[0]
        H = getattr(self.cfg, "num_attention_heads"); hd = x.shape[-1] // H
        off = [k[2] for k in self.ko if k[0] == "head" and k[1] == L]
        put = [(k[2], k[3]) for k in self.ko if k[0] == "headpatch" and k[1] == L]     # head input replaced (donor's)
        if off or put:
            x = x.clone()
            for h in off:
                x[..., -1, h * hd:(h + 1) * hd] = 0
            for h, v in put:
                x[..., -1, h * hd:(h + 1) * hd] = v.to(x.dtype)
            off = off or put
        xl = x.reshape(-1, x.shape[-1])[-1].float()
        self.rec.setdefault("head_in", {})[L] = xl.clone()
        W = o.weight.float()
        self.rec["heads"][L] = torch.stack([W[:, h * hd:(h + 1) * hd] @ xl[h * hd:(h + 1) * hd] for h in range(H)])
        return (x,) + tuple(args[1:]) if off else None

    def _part(self, L, kind, out):
        h = out[0] if isinstance(out, tuple) else out
        if any(k[0] == kind and k[1] == L for k in self.ko) and self.rec is not None and self.rec.get("last"):
            h = _setlast(h, 0)
            out = (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        if self.rec is not None:
            self.rec[kind][L] = _lastrow(h).detach().float().clone()
            if kind == "attn" and isinstance(out, tuple) and len(out) > 1 and torch.is_tensor(out[1]) and out[1].dim() == 4:
                self.rec.setdefault("attnw", {})[L] = out[1][0, :, -1, :].detach().float().clone()   # [heads, keys]
        return out

    def _experts(self, L, mod, mname, orig, hidden, idx=None, w=None, *rest, **kw):
        idx = idx if idx is not None else kw.pop("top_k_index", None) if "top_k_index" in kw else kw.pop("router_indices", None)
        w = w if w is not None else kw.pop("top_k_weights", None) if "top_k_weights" in kw else kw.pop("routing_weights", None)
        E = mod.num_experts
        last = self.rec is not None and self.rec.get("last")
        w = w.clone()
        if last:
            for k in self.ko:
                if k[0] == "expert" and k[1] == L:
                    w[-1][idx[-1] == k[2]] = 0
        hit = sorted(int(e) for e in torch.unique(idx) if int(e) < E)
        t0 = time.time()
        with ThreadPoolExecutor(8) as ex:
            tens = dict(zip(hit, ex.map(lambda e: self._expert_tensors(L, e, mod, mname), hit)))
        self.fetch_seconds += time.time() - t0
        remap = torch.full((E + 1,), len(hit), dtype=torch.long)
        for j, e in enumerate(hit):
            remap[e] = j
        idx2 = remap[idx.clamp(max=E)]
        saved = {pn: p for pn, p in mod._parameters.items()}
        for pn in saved:
            mod._parameters[pn] = nn.Parameter(torch.stack([_unpack(tens[e][pn]).to(self.dtype) for e in hit]), requires_grad=False)
        mod.num_experts = len(hit)
        try:
            out = orig(hidden, idx2, w)
            if last and self.rec is not None:                        # each routed expert's own write at the last token
                parts = []
                for j in range(idx.shape[-1]):
                    e = int(idx[-1, j])
                    if e >= E:
                        continue
                    one = orig(hidden[-1:], idx2[-1:, j:j + 1], w[-1:, j:j + 1])
                    parts.append(dict(expert=e, weight=float(w[-1, j]), vec=one[0].detach().float().clone()))
                self.rec["experts"][L] = parts
        finally:
            mod.num_experts = E
            for pn, p in saved.items():
                mod._parameters[pn] = p
        return out

    # ---------------------------------------------------------------------------------------- running
    def head(self) -> torch.Tensor:
        if self._head is None:
            t0 = time.time()
            t = self.src.get(self._head_key)
            self._head = t if t.dtype == torch.float32 else t.to(torch.bfloat16)
            self.fetch_seconds += time.time() - t0
        return self._head

    def logits(self, h_final_normed: torch.Tensor) -> torch.Tensor:
        H = self.head()
        out = torch.empty(H.shape[0])
        for a in range(0, H.shape[0], 32768):
            out[a:a + 32768] = H[a:a + 32768].float() @ h_final_normed.float()
        return out

    def final_norm(self, h):
        return self.base.norm(h.to(self.dtype))

    def encode(self, prompt: str, chat: bool = False) -> list:
        if chat and getattr(self.tok, "chat_template", None):
            ids = self.tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=True)
            return list(ids["input_ids"] if isinstance(ids, dict) else ids)
        return self.tok(prompt)["input_ids"]

    @torch.no_grad()
    def prepare(self, ids: list):
        """The prefix pass: every token but the last, with a cache kept for the last-token passes."""
        self.ids = list(ids)
        emb = self.src.rows(self._embed_key, self.ids).to(self.dtype)
        scale = getattr(self.base, "embed_scale", None) or getattr(self.base.embed_tokens, "embed_scale", None)
        if scale is not None:
            emb = emb * (scale if not torch.is_tensor(scale) else scale.to(emb.dtype))
        self.emb = emb
        self.rec, self.full, self.track = None, None, {}
        t0 = time.time()
        try:
            if len(ids) > 1:
                from transformers import DynamicCache
                cache = DynamicCache(config=self.cfg)
                cache.activate_past_recording()                 # sliding-window layers keep what a crop needs
                out = self.base(inputs_embeds=emb[None, :-1], cache=cache, use_cache=True)
                self.cache = out.past_key_values if out.past_key_values is not None else cache
            else:
                self.cache = None
            self.prefix_seconds = time.time() - t0
            self.clean_rec = self.last()                         # the clean last token completes every layer's record
        finally:
            self.track = None

    @torch.no_grad()
    def last(self, ko: Optional[list] = None) -> dict:
        """The last-token pass on the prefix cache, with optional switch-offs. Returns the record of the run."""
        self.ko = [tuple(k) for k in (ko or [])]
        self.rec = dict(last=True, resid={}, attn={}, mlp={}, experts={}, heads={})
        cache = copy.deepcopy(self.cache) if self.cache is not None else None
        out = self.base(inputs_embeds=self.emb[None, -1:], cache=cache, use_cache=cache is not None)
        h = out.last_hidden_state[0, -1].float()
        rec, self.rec, self.ko = self.rec, None, []
        if self.track is not None:
            self.full = {L: torch.cat(v, 0) for L, v in self.track.items()}     # layer -> [positions, d], outputs
            self.track = None
            self.clean_logits = self.logits(h)
        rec["final_normed"] = h
        rec["logits"] = self.logits(h)
        rec["embed"] = self.emb[-1].float()
        return rec

    # ---------------------------------------------------------------------------------------- patching
    def state(self) -> dict:
        """Everything a prompt's run leaves behind, so two prompts can be held at once (clean and donor)."""
        return dict(ids=self.ids, emb=self.emb, cache=self.cache, full=self.full, clean_logits=self.clean_logits)

    def use(self, st: dict):
        self.ids, self.emb, self.cache, self.full, self.clean_logits = st["ids"], st["emb"], st["cache"], st["full"], st["clean_logits"]

    def resid_in(self, L: int, pos: int, st: Optional[dict] = None) -> torch.Tensor:
        """The residual stream entering layer L at a position (L = n_layers: after the last layer)."""
        st = st or self.state()
        return (st["emb"][pos].float() if L == 0 else st["full"][L - 1][pos]).clone()

    @torch.no_grad()
    def patched(self, patches: dict) -> torch.Tensor:
        """Logits at the last position with the residual stream entering layer L at position p replaced:
        ``patches = {(L, p): vector}``. Only the positions from the first patched one on are re-run, and only from the
        first patched layer on; earlier layers return their recorded outputs and earlier positions keep their cache."""
        T = len(self.ids)
        p0 = min(p for _, p in patches); L0 = min(L for L, _ in patches)
        cache = None
        if p0 > 0:
            cache = copy.deepcopy(self.cache)
            if cache.get_seq_length() > p0:
                cache.crop(p0 - cache.get_seq_length())
        emb = self.emb[p0:].clone()
        for (L, p), v in patches.items():
            if L == 0:
                emb[p - p0] = v.to(emb.dtype)
        hooks, saved = [], {}
        for l in range(L0):                                       # layers before the first patch: recorded outputs
            saved[l] = self.layers[l].forward
            out_l = self.full[l][p0:][None].to(self.dtype)
            self.layers[l].forward = (lambda *a, _o=out_l, **k: _o)
        for (L, p), v in patches.items():
            if 0 < L < self.n_layers:
                def pre(m, args, kwargs, p=p, v=v):
                    h = args[0] if args else kwargs["hidden_states"]
                    h = h.clone(); h[0, p - p0] = v.to(h.dtype)
                    if args:
                        return (h,) + tuple(args[1:]), kwargs
                    kwargs["hidden_states"] = h
                    return args, kwargs
                hooks.append(self.layers[L].register_forward_pre_hook(pre, with_kwargs=True))
        try:
            out = self.base(inputs_embeds=emb[None], cache=cache, use_cache=cache is not None)
            h = out.last_hidden_state[0, -1]
            if any(L == self.n_layers for L, _ in patches):
                h = self.final_norm(next(v for (L, p), v in patches.items() if L == self.n_layers and p == T - 1)[None])[0]
        finally:
            for hk in hooks:
                hk.remove()
            for l, f in saved.items():
                self.layers[l].forward = f
        return self.logits(h.float())

    def token_id(self, s: str) -> int:
        ids = self.tok(s, add_special_tokens=False)["input_ids"]
        return ids[0]

    def credit(self, rec: dict, a: int, b: int) -> dict:
        """Exact split of logit(a) - logit(b) over the parts that write the last position's residual stream, with the
        final norm's scale held at this run's value (RMSNorm: gamma * x / rms(x); for LayerNorm the mean is removed)."""
        proj = self.projector(rec, a, b)
        parts = dict(embed=proj(rec["embed"]))
        for L in range(self.n_layers):
            if L in rec["attn"]:
                parts[f"attn {L}"] = proj(rec["attn"][L])
            if L in rec["mlp"]:
                parts[f"mlp {L}"] = proj(rec["mlp"][L])
        experts = {f"expert {L}.{p['expert']}": proj(p["vec"]) for L, ps in rec["experts"].items() for p in ps}
        heads = {f"head {L}.{h}": proj(v) for L, hs in rec.get("heads", {}).items() for h, v in enumerate(hs)}
        gap = float(rec["logits"][a] - rec["logits"][b])
        return dict(gap=gap, parts=parts, experts=experts, heads=heads, sum=sum(parts.values()), bias=gap - sum(parts.values()))

    def projector(self, rec: dict, a: int, b: int):
        """v -> its share of logit(a) - logit(b) when written to the last position, the final norm's scale frozen at rec's."""
        n = self.base.norm
        x = rec["resid"][self.n_layers - 1]
        g = n.weight.float() if getattr(n, "weight", None) is not None and not n.weight.is_meta else torch.ones_like(x)
        layer_norm = isinstance(n, nn.LayerNorm)
        H = self.head()
        u = H[a].float() - H[b].float()
        if layer_norm:
            xc = x - x.mean(); rms = xc.pow(2).mean().add(n.eps).sqrt()
            proj = lambda v: float(((v - v.mean()) * g / rms) @ u)
        else:
            eps = getattr(n, "variance_epsilon", None) or getattr(n, "eps", 1e-6)
            off = float(getattr(n, "offset", 0.0) or 0.0)                 # (1 + w) norms keep their offset in the weight here
            rms = x.pow(2).mean().add(eps).sqrt()
            proj = lambda v: float((v * (g + off) / rms) @ u)
        return proj

    def lens(self, rec: dict, a: int, b: int) -> list:
        """Logit lens at the last position: the final norm and unembedding applied after each layer."""
        H = self.head(); out = []
        for L in range(self.n_layers):
            h = self.final_norm(rec["resid"][L][None])[0].float()
            lg = self.logits(h)
            top = int(lg.argmax())
            out.append(dict(layer=L, gap=round(float(lg[a] - lg[b]), 3), rank=int((lg > lg[a]).sum()), top=self.tok.decode([top])))
        return out
