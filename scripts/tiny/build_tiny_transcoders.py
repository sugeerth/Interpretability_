"""Transcoders for the tiny agent: every MLP rewritten as 2,048 sparse features, then tested as hard as its neurons were.

Neurons are polysemantic: on held-out emails only 12% of the tiny agent's neurons have an explanation with r > 0.5
(web/bundles/tiny_neurons.json). A transcoder is a wide, sparse stand-in for one MLP: it reads the same input (the
MLP's normed residual), keeps only its K largest features at each position, and must reproduce the MLP's output:

    f   = topK(relu(W_enc x + b_enc))            2,048 features per layer, K active at a time
    mlp(x) ~ W_dec f + b_dec + W_skip x          W_skip: a 128 x 128 linear bypass, so features carry the nonlinear part

Trained on 2,000 fresh training-split emails (every role; each email's own characters counted once), then measured
on the same test emails as the neuron atlas, with the same rules:
  fidelity   variance of the MLP output it fails to explain, per layer (set B), and the agent's answers with all four
             MLPs replaced by transcoders and no error term (the strict test: does the rewritten model still work?)
  explained  the identical four-family hypothesis search: chosen on set A, scored by r on set B
  writes     each feature's decoder row read through the final norm's gain and the output head (read from weights)
  credit     -(activation x gradient) with the error term kept, so the model's output is unchanged
  measured   top 128 features by credit and 32 random live ones, switched off for real on set B (error term kept)
Weights are stored as int8 with a scale per row and evaluated after quantisation, exactly as the page runs them.
    python scripts/tiny/build_tiny_transcoders.py   -> web/bundles/tiny_features.json
"""
import base64
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts" / "tiny"))
from build_neuron_atlas import FAMS, MINCOUNT, Tables, batches, features, items, label, load  # noqa: E402
from prism.tiny import world as W  # noqa: E402
from prism.tiny.model import CHARS, PL, decode  # noqa: E402

NF, K, MODEL = 2048, 12, "rl"
SMOKE = __import__("os").environ.get("SMOKE") == "1"   # tiny run to check the plumbing; writes to the scratch path
torch.manual_seed(0)


class Transcoder(torch.nn.Module):
    def __init__(self, d, n=NF, k=K):
        super().__init__()
        self.k = k
        dec = F.normalize(torch.randn(n, d), dim=1)
        self.enc = torch.nn.Parameter(dec.clone() * 0.5); self.b_enc = torch.nn.Parameter(torch.zeros(n))
        self.dec = torch.nn.Parameter(dec.clone()); self.b_dec = torch.nn.Parameter(torch.zeros(d))
        self.skip = torch.nn.Parameter(torch.zeros(d, d))

    def acts(self, x):
        pre = F.relu(x @ self.enc.T + self.b_enc)
        v, i = pre.topk(self.k, -1)
        return torch.zeros_like(pre).scatter_(-1, i, v)

    def forward(self, x, f=None):
        f = self.acts(x) if f is None else f
        return f @ self.dec + self.b_dec + x @ self.skip.T, f


def q8(t):
    """int8 with one scale per row; returns the dequantised tensor and the stored form."""
    s = t.abs().amax(1).clamp(min=1e-8) / 127
    q = (t / s[:, None]).round().clamp(-127, 127).to(torch.int8)
    return q.float() * s[:, None], q, s


class Hooks:
    """Record each MLP's input; optionally replace its output by the transcoder (with or without the error term),
    switch features off, and keep feature activations for gradients."""
    def __init__(self, model):
        self.x, self.f, self.tc, self.keep_err, self.off, self.grad = {}, {}, None, True, {}, False
        for l, b in enumerate(model.blocks):
            b.up.register_forward_pre_hook(self._in(l)); b.down.register_forward_hook(self._out(l))

    def _in(self, l):
        def h(mod, inp):
            self.x[l] = inp[0]
        return h

    def _out(self, l):
        def h(mod, inp, out):
            if self.tc is None or l not in self.tc:
                return out
            T = self.tc[l]; f = T.acts(self.x[l])
            if self.grad:
                f.requires_grad_(True); f.retain_grad()
            self.f[l] = f
            fo = f
            if l in self.off:
                fo = f.clone(); fo[..., self.off[l]] = 0
            rec, _ = T(self.x[l], fo)
            if self.keep_err:
                rec = rec + (out - T(self.x[l], f)[0]).detach()
            return rec
        return h


def collect(model, H, its, first):
    """MLP inputs and outputs at real positions; for all but each email's first prompt, only its own suffix and answer."""
    X = [[] for _ in model.blocks]; Y = [[] for _ in model.blocks]
    k = 0
    for b, x, m, c, real in batches(its, 128):
        for r, (p, a) in enumerate(b):
            if not first[k + r]:
                lo = PL - min(len(p), PL) - c
                real[r, lo:lo + p.rfind("\n>")] = False
        k += len(b)
        with torch.no_grad():
            model(x[:, :-1], start=c)
        for l, blk in enumerate(model.blocks):
            xi = H.x[l][real]
            X[l].append(xi); Y[l].append(blk.down(F.gelu(blk.up(xi))))
    return [torch.cat(v) for v in X], [torch.cat(v) for v in Y]


@torch.enable_grad()
def train(X, Y, steps=300 if SMOKE else 9000, bs=4096, lr=2e-3):
    T = Transcoder(X.shape[1])
    opt = torch.optim.Adam(T.parameters(), lr=lr)
    var = Y.var(0).sum()
    seen = torch.zeros(NF)
    for s in range(steps):
        i = torch.randint(0, X.shape[0], (bs,))
        y, f = T(X[i])
        loss = (y - Y[i]).pow(2).sum(-1).mean() / var
        # revive features that have not fired in a while: a small auxiliary loss through their pre-activations
        dead = seen > 2000
        if dead.any() and s < steps * 0.8:
            pre = X[i] @ T.enc[dead].T + T.b_enc[dead]
            r = (Y[i] - y.detach())
            v, j = pre.topk(min(K * 2, int(dead.sum())), -1)
            aux = torch.zeros_like(pre).scatter_(-1, j, F.relu(v)) @ T.dec[dead]
            loss = loss + 0.1 * (aux - r).pow(2).sum(-1).mean() / var
        opt.zero_grad(); loss.backward(); opt.step()
        for g in opt.param_groups:
            g["lr"] = lr * min(1, (steps - s) / (0.2 * steps))
        with torch.no_grad():
            T.dec.data = F.normalize(T.dec.data, dim=1)
            seen += 1; seen[(f > 0).any(0)] = 0
        if s % 1500 == 0:
            print(f"  step {s} loss {loss.item():.4f} dead {int(dead.sum())}", flush=True)
    return T


def quantise(T):
    out, store = Transcoder(T.dec.shape[1]), {}
    with torch.no_grad():
        for nm in ("enc", "dec", "skip"):
            dq, q, s = q8(getattr(T, nm).data)
            getattr(out, nm).data = dq
            store[nm] = dict(int8=base64.b64encode(q.numpy().tobytes()).decode(), scale=[round(float(v), 8) for v in s], shape=list(q.shape))
        out.b_enc.data = T.b_enc.data.clone(); out.b_dec.data = T.b_dec.data.clone()
        store["b_enc"] = [round(float(v), 5) for v in T.b_enc]; store["b_dec"] = [round(float(v), 5) for v in T.b_dec]
    return out, store


def explain(TA, TB, n):
    best = {"rA": torch.full((n,), -2.0), "fam": [None] * n, "set": [None] * n, "rB": torch.zeros(n)}
    for f, Vf in FAMS.items():
        mean = TA.sum[f] / TA.cnt[f].clamp(min=1)
        mean[:, TA.cnt[f] < MINCOUNT] = -1e9
        order = mean.argsort(1, descending=True)[:, :6]
        for k in range(1, 7):
            mem = torch.zeros(n, Vf); mem.scatter_(1, order[:, :k], 1.0)
            rA = TA.r(f, mem)
            better = rA > best["rA"]
            if better.any():
                rB = TB.r(f, mem)
                for j in torch.nonzero(better).flatten().tolist():
                    best["rA"][j] = rA[j]; best["rB"][j] = rB[j]; best["fam"][j] = f
                    best["set"][j] = [[label(f, v), round(mean[j, v].item(), 3)] for v in order[j, :k].tolist()]
    return best


def main():
    t0 = time.time()
    model = load(MODEL)
    for p in model.parameters():
        p.requires_grad_(False)
    H = Hooks(model)
    L, D = len(model.blocks), model.tok.weight.shape[1]
    train_emails = W.dataset(100 if SMOKE else 2000, 7001, "train")
    its, first = [], []
    for e in train_emails:
        q = items([e]); its += q; first += [True] + [False] * (len(q) - 1)
    X, Y = collect(model, H, its, first)
    print("positions per layer", X[0].shape[0], flush=True)
    test = W.dataset(300, 3001, "test")
    A, B = items(test[:150]), items(test[150:])
    if SMOKE:
        A, B = A[:60], B[:60]
    TCs, stores, fvu_train = [], [], []
    for l in range(L):
        print("layer", l, flush=True)
        T = train(X[l], Y[l])
        Tq, st = quantise(T)
        for p in Tq.parameters():
            p.requires_grad_(False)
        TCs.append(Tq); stores.append(st)
        with torch.no_grad():
            fvu_train.append(round(float((Tq(X[l][:50000])[0] - Y[l][:50000]).pow(2).sum() / (Y[l][:50000] - Y[l][:50000].mean(0)).pow(2).sum()), 4))
    del X, Y

    def evaluate(keep_err=True, off=None, only=None):
        H.keep_err, H.off = keep_err, off or {}
        saved = H.tc
        H.tc = saved if only is None else {l: saved[l] for l in only}
        r = _plain(model, B)
        H.tc, H.keep_err, H.off = saved, True, {}
        return r

    H.tc = None
    base = _plain(model, B)
    H.tc = {l: T for l, T in enumerate(TCs)}
    replaced = evaluate(keep_err=False)
    per_layer = [evaluate(keep_err=False, only=[l]) for l in range(L)]
    with_err = evaluate(keep_err=True)
    print("base", base, "replaced all", replaced, "per layer", per_layer, "with error", with_err, flush=True)

    # fidelity on set B and the explanation tables
    n = L * NF
    TA, TB = Tables(n), Tables(n)
    fvu_num = torch.zeros(L); fvu_den = torch.zeros(L); ymean = None
    fire = torch.zeros(n); mass = torch.zeros(n, len(CHARS)); mass_ans = torch.zeros(n); credit = torch.zeros(n)
    top_v = torch.full((n, 6), -1e9); top_ctx = [[None] * 6 for _ in range(n)]
    H.keep_err = True
    n_ans = 0
    for tag, S in (("A", A), ("B", B)):
        for b, x, m, c, real in batches(S):
            if tag == "A":
                H.grad = True
                with torch.enable_grad():
                    logits = model(x[:, :-1], start=c)
                    lp = (torch.log_softmax(logits, -1).gather(-1, x[:, 1:, None])[..., 0] * m).sum()
                    lp.backward()
                H.grad = False
                acts = torch.cat([H.f[l].detach() for l in range(L)], -1)
                credit += (-(acts * torch.cat([H.f[l].grad for l in range(L)], -1))).sum((0, 1))
                n_ans += len(b)
                TA.add(features(b, x, c), acts, real)
                tok = x[:, :-1]; T_ = tok.shape[1]
                pos = acts * real[..., None]
                fire += (pos > 0).sum((0, 1)).float()
                mass.index_add_(1, tok.reshape(-1), pos.reshape(-1, n).T)
                mass_ans += (pos * (torch.arange(T_)[None, :] + c >= PL)[..., None]).sum((0, 1))
                flat = pos.reshape(-1, n); v, idx = flat.topk(6, 0)
                for kk in range(6):
                    for j in torch.nonzero(v[kk] > top_v[:, -1]).flatten().tolist():
                        r, p_ = divmod(idx[kk, j].item(), T_)
                        ids = x[r, :p_ + 1].tolist(); s = decode(ids[max(0, p_ - 17):]).replace("\n", "⏎")
                        if s in top_ctx[j]:
                            continue
                        vals = top_v[j].tolist() + [v[kk, j].item()]; ctxs = top_ctx[j] + [s]
                        o = sorted(range(7), key=lambda q: -vals[q])[:6]
                        top_v[j] = torch.tensor([vals[q] for q in o]); top_ctx[j] = [ctxs[q] for q in o]
            else:
                with torch.no_grad():
                    model(x[:, :-1], start=c)
                acts = torch.cat([H.f[l] for l in range(L)], -1)
                TB.add(features(b, x, c), acts, real)
                with torch.no_grad():
                    for l, blk in enumerate(model.blocks):
                        xi = H.x[l][real]; y = blk.down(F.gelu(blk.up(xi)))
                        rec = TCs[l](xi)[0]
                        fvu_num[l] += (rec - y).pow(2).sum(); fvu_den[l] += (y - y.mean(0)).pow(2).sum()
    credit /= n_ans
    fvu = [round(float(a / b), 4) for a, b in zip(fvu_num, fvu_den)]
    alive = fire >= MINCOUNT
    print("fvu B", fvu, "alive", int(alive.sum()), "of", n, flush=True)
    best = explain(TA, TB, n)
    score = best["rB"]

    g, te = model.ln.weight, model.tok.weight
    writes = torch.cat([te @ ((T.dec.T - T.dec.T.mean(0, keepdim=True)) * g[:, None]) for T in TCs], 1).T   # [n, V]

    # switch off for real, error term kept
    def ev_off(j):
        l, k = divmod(j, NF)
        return evaluate(keep_err=True, off={l: [k]})
    base_err = with_err
    rng = random.Random(0)
    chosen = [j for j in credit.abs().argsort(descending=True).tolist() if alive[j]][:4 if SMOKE else 128]
    rand = rng.sample([j for j in range(n) if alive[j] and j not in set(chosen)], 2 if SMOKE else 32)
    meas = {}
    for i, j in enumerate(chosen + rand):
        a, e, lp = ev_off(j)
        meas[j] = [round(a - base_err[0], 4), round(e - base_err[1], 4), round(lp - base_err[2], 4)]
        if i % 20 == 0:
            print("  measured", i, j, meas[j], flush=True)

    share = mass / mass.sum(1, keepdim=True).clamp(min=1e-9)
    feats = []
    for j in range(n):
        l, k = divmod(j, NF)
        if not alive[j]:
            feats.append(None); continue
        sh, o = share[j].sort(descending=True)
        kk = int(min(5, (sh.cumsum(0) < 0.6).sum().item() + 1))
        w = writes[j]; up = w.argsort(descending=True)[:5].tolist(); dn = w.argsort()[:5].tolist()
        feats.append(dict(l=l, n=k, trig=[[CHARS[t], round(share[j, t].item(), 3)] for t in o[:kk].tolist()],
                          ans=round((mass_ans[j] / mass[j].sum().clamp(min=1e-9)).item(), 3),
                          score=round(score[j].item(), 3), fam=best["fam"][j], set=best["set"][j], rA=round(best["rA"][j].item(), 3),
                          ctx=[[s, round(v, 2)] for s, v in zip(top_ctx[j], top_v[j].tolist()) if s is not None],
                          up=[[CHARS[t], round(w[t].item(), 2)] for t in up], down=[[CHARS[t], round(w[t].item(), 2)] for t in dn],
                          credit=round(credit[j].item(), 4), meas=meas.get(j), rand=j in set(rand),
                          freq=round(fire[j].item() / TA.N, 5)))
    live = [f for f in feats if f]
    sc = np.array([f["score"] for f in live])
    neur = json.loads((ROOT / "web/bundles/tiny_neurons.json").read_text())["models"][MODEL]
    nsc = np.array([x["score"] for x in neur["neurons"]])
    mc = [(feats[j]["credit"], meas[j][2]) for j in chosen + rand]
    r_cm = float(np.corrcoef([a for a, _ in mc], [b for _, b in mc])[0, 1])
    # explanation quality histograms, features vs neurons (same bins)
    bins = np.linspace(-0.2, 1.0, 25)
    summary = dict(
        model=MODEL, features_per_layer=NF, k=K, alive=int(alive.sum()), total=n,
        fvu_train=fvu_train, fvu_B=fvu,
        base=dict(zip(("char_acc", "exact", "logp"), base)), replaced_all=dict(zip(("char_acc", "exact", "logp"), replaced)),
        replaced_layer=[dict(zip(("char_acc", "exact", "logp"), r)) for r in per_layer],
        score_over_half=round(float((sc > 0.5).mean()), 3), score_median=round(float(np.median(sc)), 3),
        neuron_score_over_half=round(float((nsc > 0.5).mean()), 3), neuron_score_median=round(float(np.median(nsc)), 3),
        hist=dict(bins=[round(float(b), 3) for b in bins], features=np.histogram(sc, bins)[0].tolist(), neurons=np.histogram(nsc, bins)[0].tolist()),
        families={f: sum(1 for x in live if x["fam"] == f) for f in FAMS},
        credit_vs_measured_r=round(r_cm, 3),
        measured_any_exact_drop=sum(1 for j in chosen if meas[j][1] < 0), measured_random_exact_drop=sum(1 for j in rand if meas[j][1] < 0),
        worst_exact_drop=min(meas[j][1] for j in chosen), n_measured=len(chosen), n_random=len(rand), items_B=len(B))
    print(json.dumps(summary), flush=True)
    out = dict(kind="tiny_features", method=__doc__.split("\n\n")[0], summary=summary,
               corpus=dict(train_emails=2000, train_seed=7001, test_emails=300, test_seed=3001),
               weights=stores, features=feats, seconds=round(time.time() - t0))
    p = Path("/tmp/claude-0/tiny_features_smoke.json") if SMOKE else ROOT / "web/bundles/tiny_features.json"
    p.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    print("wrote", p, p.stat().st_size // 1024, "kB in", out["seconds"], "s")


def _plain(model, B):
    ch_ok = ch_n = ex_ok = 0; lp_sum = 0.0
    with torch.no_grad():
        for b, x, m, c, real in batches(B):
            logits = model(x[:, :-1], start=c)
            pred = logits.argmax(-1); tgt = x[:, 1:]
            ok = (pred == tgt) | (m == 0)
            ch_ok += ((pred == tgt) & (m > 0)).sum().item(); ch_n += (m > 0).sum().item()
            ex_ok += ok.all(1).sum().item()
            lp_sum += (torch.log_softmax(logits, -1).gather(-1, tgt[..., None])[..., 0] * m).sum().item()
    return round(ch_ok / ch_n, 4), round(ex_ok / len(B), 4), round(lp_sum / len(B), 4)


if __name__ == "__main__":
    main()
