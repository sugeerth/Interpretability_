"""ICA lens: independent component analysis on the residual stream, after ICA Lens (Liu, Han et al., arXiv 2606.11722;
on Neuronpedia since November 2026). No dictionary is trained: activations at one layer are centred, whitened onto
their top-k principal directions, and FastICA (log-cosh) rotates them into maximally non-Gaussian components.

For each component the dashboard shows its top-activating tokens in context, the tokens its writing direction
promotes through the unembedding (read), and its excess kurtosis. Two checks:

* concentration (read): share of a direction's top-20 activations that fall on its single most common token;
  compared for ICA, PCA and random directions in the same whitened space;
* steering (measured): adding a component's writing direction to the residual stream at that layer and measuring
  how much the log-probability of its top promoted token rises at the next position, against random directions
  of the same norm.
"""
from __future__ import annotations

from pathlib import Path

import torch

from .backend import Hook, WhiteBoxModel

r = lambda x, k=4: round(float(x), k)


def corpus(max_chars: int = 60000) -> list:
    """General English text: WikiText-2 (test split) from the local Hugging Face cache when present, else the repo's docs."""
    import glob
    hits = glob.glob(str(Path.home() / ".cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-2-raw-v1/test-*.parquet"))
    if hits:
        import pyarrow.parquet as pq
        rows = [t.strip() for t in pq.read_table(hits[0]).column("text").to_pylist() if len(t.strip()) > 300 and not t.strip().startswith("=")]
        out, n = [], 0
        for x in rows:
            out.append(x[:600]); n += len(out[-1])
            if n > max_chars:
                break
        return out
    root = Path(__file__).resolve().parents[1]
    paras = []
    for f in ("README.md", "docs/RESEARCH_LOG.md", "docs/SCALE.md"):
        p = root / f
        if p.exists():
            paras += [x.strip() for x in p.read_text().split("\n\n") if len(x.strip()) > 200 and not x.strip().startswith(("```", "|", "#"))]
    out, n = [], 0
    for x in paras:
        out.append(x[:600]); n += len(out[-1])
        if n > max_chars:
            break
    return out


def collect(m: WhiteBoxModel, layer: int, texts: list):
    acts, toks, ctx = [], [], []
    for t in texts:
        ids = m.encode(t)[:, :160]
        with torch.no_grad():
            c = m.forward(ids, cache=["resid_pre"])
        x = (c.resid_pre[layer + 1] if layer + 1 < m.n_layers else c.resid_final)[0].float()
        words = [m.tok.decode([int(i)]) for i in ids[0]]
        for i in range(1, ids.shape[1]):                         # skip the first position (a sink, huge norm)
            acts.append(x[i]); toks.append(words[i]); ctx.append("".join(words[max(1, i - 8):i]))
    return torch.stack(acts), toks, ctx


def fastica(Z: torch.Tensor, iters: int = 300, seed: int = 0) -> torch.Tensor:
    """Z: [k, N] whitened. Returns W [k, k] with rows the unmixing vectors (symmetric FastICA, log-cosh)."""
    k, N = Z.shape
    g = torch.Generator().manual_seed(seed)
    W = torch.linalg.qr(torch.randn(k, k, generator=g, dtype=Z.dtype))[0]

    def sym(W):
        u, s, vt = torch.linalg.svd(W)
        return u @ vt
    W = sym(W)
    for _ in range(iters):
        G = torch.tanh(W @ Z)
        Wn = sym(G @ Z.T / N - (1 - G ** 2).mean(1, keepdim=True) * W)
        if float((torch.abs((Wn * W).sum(1)) - 1).abs().max()) < 1e-6:
            W = Wn; break
        W = Wn
    return W


def lens(m: WhiteBoxModel, layer: int, k: int = 48, texts: list = None, show: int = 16, seed: int = 0) -> dict:
    texts = texts or corpus()
    X, toks, ctx = collect(m, layer, texts)
    mu = X.mean(0); Xc = X - mu
    U, S, Vt = torch.linalg.svd(Xc, full_matrices=False)
    E, sd = Vt[:k], S[:k] / (X.shape[0] - 1) ** 0.5             # principal directions, their std
    Z = (Xc @ E.T / sd).T                                        # [k, N] whitened
    W = fastica(Z, seed=seed)
    read = (W / sd) @ E                                          # rows: s = read . (x - mu)
    write = (W * sd) @ E                                         # rows: the direction one unit of s adds to x
    Sx = (read @ Xc.T)                                           # [k, N] sources
    skew = (Sx ** 3).mean(1)
    sign = torch.where(skew < 0, -1.0, 1.0)
    read, write, Sx = read * sign[:, None], write * sign[:, None], Sx * sign[:, None]
    kurt = (Sx ** 4).mean(1) - 3

    def conc(src, top=20):
        out = []
        for row in src:
            ix = row.topk(top).indices.tolist()
            ws = [toks[i].strip().lower() for i in ix]
            out.append(max(ws.count(w) for w in set(ws)) / top)
        return out
    g = torch.Generator().manual_seed(seed + 1)
    R = torch.linalg.qr(torch.randn(k, k, generator=g))[0]
    c_ica, c_pca, c_rnd = conc(Sx), conc(Z), conc(R @ Z)
    dt = next(m.model.parameters()).dtype
    order = kurt.argsort(descending=True).tolist()
    comps = []
    for j in order[:show]:
        ix = Sx[j].topk(8).indices.tolist()
        d = write[j]
        lg = (m.lens(((mu + 4 * d) )[None, None].to(dt))[0, 0] - m.lens(mu[None, None].to(dt))[0, 0]).float()
        comps.append(dict(id=j, kurtosis=r(kurt[j], 2), concentration=r(c_ica[j], 2),
                          top=[dict(token=toks[i], context=ctx[i], value=r(Sx[j, i], 2)) for i in ix],
                          promotes=[m.tok.decode([int(t)]) for t in lg.topk(8).indices]))
    # steering test on the shown components: add the writing direction at this layer, last position of a neutral prompt
    probe = m.encode("Here is a short note about it:")
    with torch.no_grad():
        base = m.forward(probe).logits[0, -1].float().log_softmax(-1)
    steer = []
    for cmp in comps[:8]:
        j = cmp["id"]; tgt = m.tok(cmp["promotes"][0], add_special_tokens=False).input_ids
        if not tgt:
            continue
        tgt = tgt[0]
        def run(vec):
            def fn(x):
                x = x.clone(); x[:, -1] += vec.to(x.dtype); return x
            site = layer + 1
            hooks = [Hook("resid_pre", site, fn)] if site < m.n_layers else []
            with torch.no_grad():
                return float(m.forward(probe, hooks=hooks).logits[0, -1].float().log_softmax(-1)[tgt])
        vec = 8 * write[j]
        up = run(vec) - float(base[tgt])
        ctrl = []
        for s_ in range(4):
            rv = torch.randn(vec.shape, generator=torch.Generator().manual_seed(100 + s_)); rv = rv / rv.norm() * vec.norm()
            ctrl.append(run(rv) - float(base[tgt]))
        steer.append(dict(id=j, token=cmp["promotes"][0], logp_rise=r(up, 3), random_rise=r(sum(ctrl) / len(ctrl), 3)))
    return dict(layer=layer, k=k, tokens=len(toks), texts=len(texts), components=comps, steering=steer,
                concentration=dict(ica=r(sum(c_ica) / k, 3), pca=r(sum(c_pca) / k, 3), random=r(sum(c_rnd) / k, 3)),
                kurtosis=dict(ica=r(kurt.mean(), 2), pca=r(((Z ** 4).mean(1) - 3).mean(), 2)))
