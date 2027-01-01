"""One download, many experiments: a model larger than memory, run once over its weights with every variant in one batch.

A streamed model (prism.stream.StreamedModel) fetches each layer's weights over HTTP range reads, runs it and frees it.
Running one experiment per pass would fetch the whole model per experiment: for a dense 70B model in bf16, about
145 GB each time. Here every experiment is a row of one batch. Row 0 is the clean prompt, row 1 the corrupted prompt,
and each further row names blocks (one layer's attention, or its MLP) whose output it takes from row 1 (``noise``)
or sets to zero (``zero``). The corrupted row reaches each block in the same layer-major pass, so its output is there
to copy when the other rows need it. Each layer is fetched once (the next layer downloads while this one computes)
and freed after use, so memory holds about two layers, never the model.

Block-level only: scoring every head of a 70B model one at a time would cost 5,120 rows; blocks cost 2 per layer.
"""
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import torch


def _fetch_layer(sm, L):
    """Download layer L's tensors into the streamed model's layer cache (bf16), without installing them."""
    if L in sm.layer_cache or L >= sm.n_layers:
        return
    layer, got = sm.layers[L], {}
    shapes = {n: t.shape for n, t in list(layer.named_parameters()) + [(n, b) for n, b in layer.named_buffers() if b.is_meta]}
    want = list(shapes)
    with ThreadPoolExecutor(8) as ex:
        ts = list(ex.map(lambda n: sm.src.get(sm.keys[(L, n)]), want))
    for n, t in zip(want, ts):
        if tuple(t.shape) != tuple(shapes[n]) and t.dim() == 2 and tuple(t.T.shape) == tuple(shapes[n]):
            t = t.T
        got[n] = t.to(torch.bfloat16) if t.is_floating_point() and t.dtype != torch.float32 else t
    sm.layer_cache[L] = got


@torch.no_grad()
def sweep(sm, clean: list, corrupt: list, variants: list, a: int, b: int, say=print) -> dict:
    """Run clean, corrupted and every variant in one pass over the weights.

    variants: [{"noise": ["A3", "M7", ...], "zero": [...]}] (A = attention block, M = MLP block, by layer).
    a, b: token ids; the score is logit(a) - logit(b) at the last position.
    Returns per-row scores and top tokens, the clean run's per-block direct credit, and the bytes and seconds spent."""
    assert len(clean) == len(corrupt), "clean and corrupted prompts need the same number of tokens"
    B, T, L = 2 + len(variants), len(clean), sm.n_layers
    e_c, e_x = sm.src.rows(sm._embed_key, clean).float(), sm.src.rows(sm._embed_key, corrupt).float()
    scale = getattr(sm.base, "embed_scale", None) or getattr(sm.base.embed_tokens, "embed_scale", None)
    if scale is not None:
        e_c, e_x = e_c * float(scale), e_x * float(scale)
    h = torch.stack([e_c, e_x] + [e_c] * len(variants)).to(sm.dtype)
    pos = torch.arange(T)[None].expand(B, T)
    pe = sm.base.rotary_emb(h, pos)
    mask = torch.full((T, T), float("-inf")).triu(1)[None, None].expand(B, 1, T, T).to(sm.dtype)
    rows = {(kind, l): ([], []) for kind in "AM" for l in range(L)}
    for i, v in enumerate(variants, start=2):
        for k in v.get("noise", []):
            rows[(k[0], int(k[1:]))][0].append(i)
        for k in v.get("zero", []):
            rows[(k[0], int(k[1:]))][1].append(i)
    last = {}

    def edit(kind, l):
        def f(mod, args, out):
            o = out[0] if isinstance(out, tuple) else out
            last[(kind, l)] = o[0, -1].float().clone()
            nz, zz = rows[(kind, l)]
            if nz or zz:
                o = o.clone()
                if nz:
                    o[nz] = o[1].clone()
                if zz:
                    o[zz] = 0
                return (o,) + tuple(out[1:]) if isinstance(out, tuple) else o
            return None
        return f

    handles = []
    for l, layer in enumerate(sm.layers):
        attn = getattr(layer, "self_attn", None) or getattr(layer, "attention", None)
        mlp = getattr(layer, "mlp", None) or getattr(layer, "feed_forward", None)
        handles += [attn.register_forward_hook(edit("A", l)), mlp.register_forward_hook(edit("M", l))]
    t0, b0 = time.time(), sm.src.bytes_read
    massive = []
    try:
        nxt = threading.Thread(target=_fetch_layer, args=(sm, 0)); nxt.start()
        for l in range(L):
            x = h[0].float().abs()                         # massive activations: the clean row's largest entry vs typical
            v, i = x.flatten().max(0)
            massive.append(dict(layer=l, ratio=round(float(v / x.median().clamp_min(1e-9)), 1), value=round(float(v), 1),
                                pos=int(i) // x.shape[1], dim=int(i) % x.shape[1]))
            nxt.join()
            nxt = threading.Thread(target=_fetch_layer, args=(sm, l + 1)); nxt.start()
            out = sm.layers[l](h, attention_mask=mask, position_embeddings=pe, position_ids=pos)
            h = out[0] if isinstance(out, tuple) else out
            sm.layer_cache.pop(l, None)                    # freed: memory holds the layer being run and the next one
            if l % 8 == 0 or l == L - 1:
                say(f"  layer {l + 1}/{L}: {(sm.src.bytes_read - b0) / 1e9:.1f} GB fetched, {time.time() - t0:.0f}s")
        nxt.join()
    finally:
        for hd in handles:
            hd.remove()
    hl = h[:, -1].float()
    normed = sm.final_norm(hl).float()
    # the answer and the contrast from their two unembedding rows; the top token from the head streamed in chunks
    key = sm._head_key
    ua, ub = sm.src.rows(key, [a])[0].float(), sm.src.rows(key, [b])[0].float()
    score = normed @ ua - normed @ ub
    V = sm.src.meta(key)[0]["shape"][0]
    best_v, best_i = torch.full((B,), -float("inf")), torch.zeros(B, dtype=torch.long)
    lse = torch.full((B,), -float("inf"))
    for s in range(0, V, 16384):
        Wc = sm.src.get(key, slice(s, min(V, s + 16384))).float()
        lg = normed @ Wc.T
        v, i = lg.max(-1)
        upd = v > best_v
        best_v, best_i = torch.where(upd, v, best_v), torch.where(upd, i + s, best_i)
        lse = torch.logaddexp(lse, torch.logsumexp(lg, -1))
    # direct credit of each block on the clean run: its last-position output through the final norm's frozen scale
    w = getattr(sm.base.norm, "weight", None)
    w = w.float() if w is not None else torch.ones_like(ua)
    rms = hl[0].pow(2).mean().add(getattr(sm.base.norm, "variance_epsilon", 1e-6)).sqrt()
    d = (ua - ub) * w / rms
    credit = {f"{k}{l}": float(v @ d) for (k, l), v in last.items()}
    return dict(score=score.tolist(), top=best_i.tolist(), top_prob=(best_v - lse).exp().tolist(), credit=credit, massive=massive,
                bytes=sm.src.bytes_read - b0, seconds=time.time() - t0, rows=B, tokens=T)
