"""Two 35B mixtures of experts read from their raw weights: Qwen3.5-35B-A3B and Qwen4-35B-A3B (web/bundles/qwen35b.json).

Both have 40 layers of 256 experts (8 per token) on a 2048-wide stream and the same 248,320-row vocabulary, so the
same reads apply to both and the two can be compared tensor by tensor. Everything is fetched over HTTP range requests
from the safetensors files (about 24 GB per model, streamed and discarded); nothing is loaded into a model, no
repository code runs, and every number is read from the weights (none is a measurement of behaviour).

* lineage   is Qwen4 trained from Qwen3.5? Row-wise cosine of the embeddings and output head, and for every layer the
            cosine between the two models' routers and experts, matched by index and by best match. Unrelated
            matrices of this size give cosines near 0.
* tokens    rows of the output head with unusually small norm, a sign the token was rarely or never trained
            (after Land and Bartolo 2024, "Fishing for Magikarp").
* experts   per layer: output norm of each expert, near-duplicate experts (cosine of their down projections), and
            how much of each expert's weight lies along its single strongest output direction.
* routers   per layer: which expert each token's embedding would select (cosine of router rows with the embedding,
            an approximation that ignores what attention adds), how evenly the vocabulary spreads over experts,
            and the common words whose embedding picks each expert first, with their coherence against random word sets.
* ngram     Qwen4 only: sampled rows of the 20.5B-entry n-gram table; how many still look like their initialisation.

    python scripts/newest/build_qwen35b.py
"""
import json
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "newest"))
from newest_dec04 import Repo, get  # noqa: E402

OUT = ROOT / "web/bundles/qwen35b.json"
A, B = "Qwen/Qwen3.5-35B-A3B", "Qwen/Qwen4-35B-A3B"
SHOW = [0, 1, 10, 20, 30, 39]
import os
SMOKE = bool(os.environ.get("SMOKE"))
NL = 2 if SMOKE else 40
r = lambda x, k=4: round(float(x), k)
torch.set_num_threads(4)


def bf16(buf, shape):
    return torch.frombuffer(bytearray(buf), dtype=torch.bfloat16).reshape(shape)


def rows(R, k, a, b):
    """Rows a..b-1 of a 2-D tensor (or of the first axis of a 3-D one) as bf16."""
    m = R.h[k]; sh = m["shape"]; w = 2
    for d in sh[1:]:
        w *= d
    return bf16(R.raw(k, a * w, b * w), [b - a] + sh[1:])


def tok_strings():
    """Qwen4 keeps Qwen3.5's BPE vocabulary (its README says so; checked here: every shared token has the same id)."""
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    ta = Tokenizer.from_file(hf_hub_download(A, "tokenizer.json"))
    tb = Tokenizer.from_file(hf_hub_download(B, "tokenizer-compat/tokenizer.json"))
    va, vb = ta.get_vocab(), tb.get_vocab()
    same = all(vb.get(t) == i for t, i in va.items())
    return ta, dict(same_ids=same, qwen35=len(va), qwen4=len(vb), added_in_qwen4=sorted(set(vb) - set(va)))


def key(R, l, name):
    pre = "model.language_model.layers." if any(k.startswith("model.language_model.") for k in R.h) else "model.layers."
    return f"{pre}{l}.mlp.{name}"


def top_tokens(tok, scores, k=8, bad=None):
    s = scores.clone()
    if bad is not None:
        s[bad] = -1e9
    return [tok.decode([int(i)]) for i in s.topk(k).indices]


def main():
    t0 = time.time()
    RA, RB = Repo(A), Repo(B)
    tok, same_vocab = tok_strings()
    V = 16384 if SMOKE else RA.h["lm_head.weight"]["shape"][0]
    emb = "model.language_model.embed_tokens.weight"
    out = dict(kind="qwen35b", date=time.strftime("%Y-%m-%d"), models=[A, B], tokenizer=same_vocab, layers=40, experts=256, top_k=8,
               method="weights only, over HTTP range requests; nothing measured by intervention")

    # ---- embeddings and output head: norms, lineage, normalised copies for the router read ----
    chunk = 8192
    norms = {A: {"embed": [], "head": []}, B: {"embed": [], "head": []}}
    cos_rows = {"embed": [], "head": []}
    E_dir, H_dir = {}, {}
    for which, kname in (("embed", emb), ("head", "lm_head.weight")):
        parts = {A: [], B: []}
        for a in range(0, V, chunk):
            b = min(V, a + chunk)
            xa, xb = rows(RA, kname, a, b).float(), rows(RB, kname, a, b).float()
            na, nb = xa.norm(dim=1), xb.norm(dim=1)
            norms[A][which].append(na); norms[B][which].append(nb)
            cos_rows[which].append((xa * xb).sum(1) / (na * nb).clamp_min(1e-9))
            parts[A].append((xa / na[:, None].clamp_min(1e-9)).bfloat16()); parts[B].append((xb / nb[:, None].clamp_min(1e-9)).bfloat16())
        for M in (A, B):
            norms[M][which] = torch.cat(norms[M][which])
            (E_dir if which == "embed" else H_dir)[M] = torch.cat(parts[M])
        cos_rows[which] = torch.cat(cos_rows[which])
        print(which, "read", round(time.time() - t0), "s", flush=True)

    real = torch.zeros(V, dtype=torch.bool); real[: min(V, tok.get_vocab_size())] = True
    model_out = {}
    for M in (A, B):
        hn = norms[M]["head"]; en = norms[M]["embed"]
        med = hn[real].median(); mad = (hn[real] - med).abs().median()
        low = real & (hn < med - 6 * mad)
        ids = low.nonzero()[:, 0]
        ex = sorted(ids.tolist(), key=lambda i: float(hn[i]))[:40]
        RR = RA if M == A else RB
        model_out[M] = dict(params=sum(RR.numel(k) for k in RR.h),
                            tokens=dict(rows=V, tokenizer_tokens=tok.get_vocab_size(), padding_rows=V - tok.get_vocab_size(), head_norm_median=r(med), head_norm_mad=r(mad, 5),
                                        threshold=r(med - 6 * mad), low_norm=int(low.sum()), embed_near_zero=int((real & (en < 0.05 * en[real].median())).sum()), embed_norm_median=r(en[real].median()), examples=[dict(id=i, token=tok.decode([i]), head_norm=r(hn[i]), embed_norm=r(en[i])) for i in ex],
                                        hist=torch.histc(hn[real], 40, 0, float(hn[real].max())).int().tolist(), hist_max=r(hn[real].max())))
        model_out[M]["_low"] = low
    out["lineage"] = dict(embed_row_cos=dict(mean=r(cos_rows["embed"][real].mean()), median=r(cos_rows["embed"][real].median()), hist=torch.histc(cos_rows["embed"][real], 40, -1, 1).int().tolist()),
                          head_row_cos=dict(mean=r(cos_rows["head"][real].mean()), median=r(cos_rows["head"][real].median()), hist=torch.histc(cos_rows["head"][real], 40, -1, 1).int().tolist()))
    bad_out = model_out[A]["_low"] | model_out[B]["_low"] | ~real
    import re
    wl = [i for i in range(min(V, tok.get_vocab_size())) if not bad_out[i] and re.fullmatch(r" [A-Za-z]{3,}", tok.decode([i]) or "")]
    wid = torch.tensor(wl); words_txt = {i: tok.decode([i]) for i in wl}
    out["word_tokens"] = len(wl)
    print("lineage embed", out["lineage"]["embed_row_cos"]["mean"], "head", out["lineage"]["head_row_cos"]["mean"], flush=True)

    # ---- per layer: routers and experts ----
    per = {A: [], B: []}; lin = []
    labels = {A: {}, B: {}}
    for l in range(NL):
        G, D = {}, {}
        for M, R in ((A, RA), (B, RB)):
            G[M] = R.T(key(R, l, "gate.weight")).float()                                 # [256, 2048]
            D[M] = R.T(key(R, l, "experts.down_proj")).float()                            # [256, 2048, 512]
        row = {}
        for M in (A, B):
            g, d = G[M], D[M]
            flat = d.reshape(256, -1); fn = flat.norm(dim=1)
            fnn = flat / fn[:, None]
            S = fnn @ fnn.T; S.fill_diagonal_(-1)
            mx = S.max(1).values
            pairs = [(int(i), int(j), r(S[i, j], 3)) for i, j in (S > 0.5).nonzero().tolist() if i < j]
            # top output direction of each expert by power iteration on d d^T
            u = torch.randn(256, 2048, generator=torch.Generator().manual_seed(l))
            for _ in range(25):
                u = torch.einsum("eij,ej->ei", d, torch.einsum("eij,ei->ej", d, u)); u = u / u.norm(dim=1, keepdim=True)
            sv1 = torch.einsum("eij,ei->ej", d, u).norm(dim=1)
            top_share = (sv1 ** 2) / (fn ** 2)
            # routers through the embedding
            gn = g / g.norm(dim=1, keepdim=True)
            pick = torch.empty(V, dtype=torch.long); score_cols = []
            for a in range(0, V, 32768):
                sc = E_dir[M][a:a + 32768].float() @ gn.T
                pick[a:a + 32768] = sc.argmax(1)
            load = torch.bincount(pick[~bad_out], minlength=256).float(); p = load / load.sum()
            ent = float(-(p[p > 0] * p[p > 0].log()).sum() / torch.log(torch.tensor(256.0)))
            row[M] = dict(layer=l, expert_norm=dict(min=r(fn.min()), median=r(fn.median()), max=r(fn.max())), dup_max=r(mx.max(), 3), dup_mean=r(mx.mean(), 3),
                          pairs_over_half=len(pairs), pairs=pairs[:12], top_dir_share=r(top_share.mean(), 3),
                          vocab_load_entropy=r(ent, 3), experts_no_token=int((load == 0).sum()), busiest_share=r(p.max(), 4), router_norm=r(g.norm(dim=1).mean(), 3))
            if l in SHOW:
                # each expert's router read through the embedding, on common whole words only: the words whose
                # embedding picks this expert first, strongest first; coherence = mean cosine among those words
                sc = E_dir[M][wid].float() @ gn.T                                          # [W, 256]
                top1 = sc.argmax(1)
                labs, coh = [], []
                for e in range(256):
                    mine = (top1 == e).nonzero()[:, 0]
                    order = mine[sc[mine, e].argsort(descending=True)][:8]
                    ws = wid[order]
                    if len(ws) >= 3:
                        X = E_dir[M][ws].float(); C = X @ X.T; k = len(ws)
                        coh.append(float((C.sum() - k) / (k * (k - 1))))
                    labs.append(dict(e=e, reads=[words_txt[int(i)] for i in ws], n_words=int(len(mine)), norm=r(fn[e], 3)))
                gr = torch.Generator().manual_seed(l); base = []
                for _ in range(256):
                    ws = wid[torch.randperm(len(wid), generator=gr)[:8]]; X = E_dir[M][ws].float(); C = X @ X.T
                    base.append(float((C.sum() - 8) / 56))
                labels[M][l] = labs
                row[M]["label_coherence"] = r(sum(coh) / max(1, len(coh)), 4); row[M]["random_coherence"] = r(sum(base) / len(base), 4)
            per[M].append(row[M])
        # lineage of this layer
        ga, gb = G[A] / G[A].norm(dim=1, keepdim=True), G[B] / G[B].norm(dim=1, keepdim=True)
        Cg = ga @ gb.T
        fa = D[A].reshape(256, -1); fb = D[B].reshape(256, -1)
        fa = fa / fa.norm(dim=1, keepdim=True); fb = fb / fb.norm(dim=1, keepdim=True)
        Cd = fa @ fb.T
        best = Cd.max(1)
        lin.append(dict(layer=l, router_same_index=r(Cg.diag().mean(), 4), router_best=r(Cg.max(1).values.mean(), 4),
                        expert_same_index=r(Cd.diag().mean(), 4), expert_best=r(best.values.mean(), 4), expert_best_is_same=int((best.indices == torch.arange(256)).sum()),
                        expert_best_min=r(best.values.min(), 4)))
        print("layer", l, "lineage", lin[-1]["expert_same_index"], lin[-1]["router_same_index"], "dup", row[A]["dup_max"], row[B]["dup_max"], round(time.time() - t0), "s", flush=True)
        del G, D
    out["lineage"]["layers"] = lin
    # random baseline for a cosine between unrelated 1M-dim vectors
    out["lineage"]["chance"] = r(1 / (2048 * 512) ** 0.5, 5)

    # ---- the n-gram table (Qwen4 only) ----
    pref = "model.language_model.layers.1.ple.ple_embedding."
    sh = RB.h[pref + "ngram_embedding.shard_0.weight"]["shape"]
    rng = random.Random(0); samp = []
    for s in range(4 if SMOKE else 128):
        k = pref + f"ngram_embedding.shard_{s}.weight"
        for _ in range(3):
            a = rng.randrange(0, sh[0] - 256)
            samp.append(rows(RB, k, a, a + 256).float())
    X = torch.cat(samp); n = X.norm(dim=1)
    init = 0.02 * sh[1] ** 0.5
    near = ((n - init).abs() < 0.1 * init).float().mean()
    zero = (n < 1e-6).float().mean()
    out["ngram"] = dict(rows_sampled=len(X), shard_shape=sh, norm_median=r(n.median()), norm_p10=r(n.quantile(0.1)), norm_p90=r(n.quantile(0.9)), init_norm_if_std_002=r(init),
                        share_near_init_norm=r(near), share_zero=r(zero), hist=torch.histc(n, 40, 0, float(n.quantile(0.995))).int().tolist(), hist_max=r(n.quantile(0.995)),
                        kurtosis=r(((X - X.mean()) / X.std()).pow(4).mean() - 3, 2))
    Xc = X - X.mean(0); sv = torch.linalg.svdvals(Xc); sig = Xc.std()
    edge = float(sig * (len(X) ** 0.5 + X.shape[1] ** 0.5))
    g2 = torch.Generator().manual_seed(5); i1 = torch.randint(0, len(X), (20000,), generator=g2); i2 = torch.randint(0, len(X), (20000,), generator=g2)
    cs = ((X[i1] * X[i2]).sum(1) / (n[i1] * n[i2])).abs().mean()
    Rn = torch.randn_like(Xc) * sig; svr = torch.linalg.svdvals(Rn)
    out["ngram"].update(sv_top=r(sv[0], 2), mp_edge=r(edge, 2), sv_over_edge=int((sv > edge).sum()), sv_top_over_edge=r(sv[0] / edge, 3),
                        sv=[r(x, 2) for x in sv.tolist()], sv_random=[r(x, 2) for x in svr.tolist()], mean_abs_cos=r(cs, 4), mean_abs_cos_random=r((2 / 3.14159265 / X.shape[1]) ** 0.5, 4))
    for M in (A, B):
        model_out[M].pop("_low")
        model_out[M]["layers"] = per[M]
        model_out[M]["labels"] = labels[M]
    out["by_model"] = model_out
    out["bytes_fetched"] = {A: RA.fetched, B: RB.fetched}
    out["seconds"] = round(time.time() - t0)
    (OUT.with_name("qwen35b_smoke.json") if SMOKE else OUT).write_text(json.dumps(out, separators=(",", ":"), ensure_ascii=False))
    print("saved", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
