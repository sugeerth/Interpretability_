"""Neuron atlas for the tiny agent: what each of its 2,048 MLP neurons responds to, what it writes, and whether it matters.

Built from the same int8 weights the X-ray page runs, on fresh emails from the world (test split, every role):
  fires on   activation mass by the character being read, from half the emails (set A); the explanation is the
             smallest set of characters (at most 5) holding 60% of the neuron's positive activation
  explained  a search over four hypothesis families, each "the value at this position is one of S" (|S| <= 6): the
             character read, the character before it, the character read in the answer or the email, and which
             role's answer at which character. S and the family are chosen on set A by Pearson r with the activation;
  score      the same r on the other half (set B): an explanation is only as good as its fit to text it was not
             written from
  writes     the neuron's output weights read through the final norm's gain and the output head: the characters it
             pushes the next prediction toward and away from (read from weights; ignores the norm's scale)
  credit     estimated change in answer log-probability if it were switched off: -(activation x gradient), summed
             over every position, averaged per answer (set A)
  measured   for the 128 neurons with the largest credit and 32 random ones: switched off for real, on set B,
             change in answer-character accuracy, whole-answer accuracy and log-probability
    python scripts/tiny/build_neuron_atlas.py   -> web/bundles/tiny_neurons.json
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
sys.path.insert(0, str(ROOT))
from prism.tiny import world as W  # noqa: E402
from prism.tiny.model import CHARS, PL, TinyGPT, decode  # noqa: E402
from prism.tiny.train import _batch  # noqa: E402

torch.set_grad_enabled(False)
EXP = json.loads((ROOT / "web/bundles/tiny_agent.json").read_text())["export"]


def load(name):
    """Dequantise the exported int8 weights exactly as web/tiny_engine.js does."""
    m = TinyGPT(**EXP["cfg"]).eval()
    M = EXP["models"][name]
    q = np.frombuffer(base64.b64decode(M["int8"]), dtype=np.int8).astype(np.float32)
    sd = {}
    for k, meta in M["meta"].items():
        if meta.get("scale"):
            r, c = meta["shape"]
            sd[k] = torch.tensor(q[meta["off"]:meta["off"] + r * c].reshape(r, c) * np.array(meta["scale"], dtype=np.float32)[:, None])
        else:
            sd[k] = torch.tensor(np.array(meta["f32"], dtype=np.float32)).reshape(m.state_dict()[k].shape)
    m.load_state_dict(sd, strict=True)
    return m


def items(emails):
    out = []
    for e in emails:
        out.append((W.lead_prompt(e), W.lead_answer(e["subs"])))
        for s in e["subs"]:
            out.append((W.sub_prompt(e, s), W.sub_answer(e["truth"][s])))
    return out


class Probe:
    """Pre-hooks on every MLP's output layer: record activations, switch neurons off, keep gradients."""
    def __init__(self, model):
        self.acts, self.off, self.grad = [None] * len(model.blocks), {}, False
        for l, b in enumerate(model.blocks):
            b.down.register_forward_pre_hook(self._hook(l))

    def _hook(self, l):
        def f(mod, inp):
            a = inp[0]
            if l in self.off:
                a = a.clone(); a[..., self.off[l]] = 0
            if self.grad:
                a.retain_grad()
            self.acts[l] = a
            return (a,)
        return f


def batches(its, bs=96):
    for i in range(0, len(its), bs):
        b = its[i:i + bs]
        x, m, c = _batch(b)
        real = torch.zeros(x.shape[0], x.shape[1] - 1, dtype=torch.bool)     # positions holding an email or answer char
        for r, (p, a) in enumerate(b):
            lo = PL - min(len(p), PL) - c
            real[r, lo:lo + min(len(p), PL) + len(a) - 1] = True
        yield b, x, m, c, real


ROLES, KMAX, MINCOUNT = ["lead", "calendar", "finance", "forward", "travel"], 28, 15
FAMS = {"cur": len(CHARS), "prev": len(CHARS), "cur_where": 2 * len(CHARS), "role_pos": 1 + len(ROLES) * KMAX}


def features(b, x, c):
    """Value ids of each hypothesis family at every input position: the character read, the one before it, the
    character read together with whether it is in the answer, and which role's answer at which character."""
    tok = x[:, :-1]; T = tok.shape[1]
    prev = torch.cat([torch.zeros_like(tok[:, :1]), tok[:, :-1]], 1)
    k = torch.arange(T)[None, :] + c - PL                                  # >= 0: reading answer character k
    ans = k >= 0
    role = torch.tensor([ROLES.index(p.rsplit(">", 1)[1].rstrip(":")) for p, _ in b])[:, None].expand(-1, T)
    rk = torch.where(ans, 1 + role * KMAX + k.clamp(0, KMAX - 1), torch.zeros_like(tok))
    return {"cur": tok, "prev": prev, "cur_where": tok + len(CHARS) * ans, "role_pos": rk}


def label(f, v):
    if f in ("cur", "prev"):
        return CHARS[v]
    if f == "cur_where":
        return CHARS[v % len(CHARS)] + ("|answer" if v >= len(CHARS) else "|email")
    return "email" if v == 0 else f"{ROLES[(v - 1) // KMAX]}:{(v - 1) % KMAX}"


class Tables:
    """Per-value counts and activation sums for every family: enough to score any 'value in S' explanation exactly."""
    def __init__(self, n):
        self.cnt = {f: torch.zeros(V) for f, V in FAMS.items()}
        self.sum = {f: torch.zeros(n, V) for f, V in FAMS.items()}
        self.N = 0; self.sa = torch.zeros(n); self.saa = torch.zeros(n)

    def add(self, feats, acts, real):
        a = acts[real]                                                     # [P, n]
        self.N += a.shape[0]; self.sa += a.sum(0); self.saa += (a * a).sum(0)
        for f, ids in feats.items():
            v = ids[real]
            self.cnt[f] += torch.bincount(v, minlength=FAMS[f]).float()
            self.sum[f].index_add_(1, v, a.T)

    def r(self, f, members):                                               # members: [n, V] 0/1
        N = self.N; mu = self.sa / N; var = (self.saa / N - mu ** 2).clamp(min=1e-12)
        C = members @ self.cnt[f] / N; S = (members * self.sum[f]).sum(1) / N
        return (S - C * mu) / ((C * (1 - C)).clamp(min=1e-12) * var).sqrt()


def atlas(name, A, B, n_measure=128, n_random=32, seed=0):
    model = load(name)
    P = Probe(model)
    L, N, V = len(model.blocks), model.blocks[0].up.out_features, len(CHARS)
    mass = torch.zeros(L * N, V); mass_ans = torch.zeros(L * N); credit = torch.zeros(L * N)
    top_v = torch.full((L * N, 8), -1e9); top_ctx = [[None] * 8 for _ in range(L * N)]
    n_ans = 0; TA, TB = Tables(L * N), Tables(L * N)
    for b, x, m, c, real in batches(A):
        with torch.enable_grad():
            P.grad = True
            logits = model(x[:, :-1], start=c)
            lp = (torch.log_softmax(logits, -1).gather(-1, x[:, 1:, None])[..., 0] * m).sum()
            lp.backward()
            P.grad = False
        acts = torch.cat([a.detach() for a in P.acts], -1)                 # [B, T, L*N]
        grads = torch.cat([a.grad for a in P.acts], -1)
        TA.add(features(b, x, c), acts, real)
        credit += (-(acts * grads)).sum((0, 1))
        model.zero_grad(set_to_none=True)
        n_ans += len(b)
        pos = acts.clamp(min=0) * real[..., None]
        tok = x[:, :-1]
        mass.index_add_(1, tok.reshape(-1), pos.reshape(-1, L * N).T)
        T = tok.shape[1]
        ans = torch.arange(T)[None, :] + c >= PL                           # reading an answer character
        mass_ans += (pos * ans[..., None]).sum((0, 1))
        flat = pos.reshape(-1, L * N)
        v, idx = flat.topk(8, 0)                                           # [8, L*N]
        for k in range(8):
            for nn_ in torch.nonzero(v[k] > top_v[:, -1]).flatten().tolist():
                r, j = divmod(idx[k, nn_].item(), T)
                ids = x[r, :j + 1].tolist(); s = decode(ids[max(0, j - 17):]).replace("\n", "⏎")
                vals = top_v[nn_].tolist() + [v[k, nn_].item()]; ctxs = top_ctx[nn_] + [s]
                order = sorted(range(9), key=lambda q: -vals[q])[:8]
                if s in ctxs[:8]:                                          # the same context from another role prompt
                    continue
                top_v[nn_] = torch.tensor([vals[q] for q in order]); top_ctx[nn_] = [ctxs[q] for q in order]
    credit /= n_ans
    share = mass / mass.sum(1, keepdim=True).clamp(min=1e-9)
    trig = []
    for n in range(L * N):
        sh, o = share[n].sort(descending=True)
        k = int(min(5, (sh.cumsum(0) < 0.6).sum().item() + 1))
        trig.append(o[:k].tolist())
    for b, x, m, c, real in batches(B):
        model(x[:, :-1], start=c)
        TB.add(features(b, x, c), torch.cat(P.acts, -1), real)
    # hypothesis search on set A: for each family, values ranked by mean activation, the best prefix of up to 6;
    # then the family whose explanation correlates best with the activation. Scored once, on set B.
    best = {"rA": torch.full((L * N,), -2.0), "fam": [None] * (L * N), "set": [None] * (L * N), "rB": torch.zeros(L * N)}
    for f, Vf in FAMS.items():
        mean = TA.sum[f] / TA.cnt[f].clamp(min=1)
        mean[:, TA.cnt[f] < MINCOUNT] = -1e9
        order = mean.argsort(1, descending=True)[:, :6]                    # [n, 6]
        for k in range(1, 7):
            mem = torch.zeros(L * N, Vf); mem.scatter_(1, order[:, :k], 1.0)
            rA = TA.r(f, mem)
            better = rA > best["rA"]
            if better.any():
                rB = TB.r(f, mem)
                for n in torch.nonzero(better).flatten().tolist():
                    best["rA"][n] = rA[n]; best["rB"][n] = rB[n]; best["fam"][n] = f
                    best["set"][n] = [[label(f, v), round(mean[n, v].item(), 3)] for v in order[n, :k].tolist()]
    score = best["rB"]
    # what each neuron writes, read through the final norm's gain and the output head
    g, te = model.ln.weight, model.tok.weight
    writes = []
    for l, blk in enumerate(model.blocks):
        Wd = blk.down.weight                                               # [D, N]
        d = (Wd - Wd.mean(0, keepdim=True)) * g[:, None]
        writes.append(te @ d)                                              # [V, N]
    writes = torch.cat(writes, 1).T                                        # [L*N, V]

    # switch off for real: the top neurons by credit and random controls, on set B
    def evaluate(off=None):
        P.off = off or {}
        ch_ok = ch_n = ex_ok = 0; lp_sum = 0.0
        for b, x, m, c, real in batches(B):
            logits = model(x[:, :-1], start=c)
            pred = logits.argmax(-1); tgt = x[:, 1:]
            ok = (pred == tgt) | (m == 0)
            ch_ok += ((pred == tgt) & (m > 0)).sum().item(); ch_n += (m > 0).sum().item()
            ex_ok += ok.all(1).sum().item()
            lp_sum += (torch.log_softmax(logits, -1).gather(-1, tgt[..., None])[..., 0] * m).sum().item()
        P.off = {}
        return ch_ok / ch_n, ex_ok / len(B), lp_sum / len(B)
    base = evaluate()
    rng = random.Random(seed)
    chosen = credit.abs().argsort(descending=True)[:n_measure].tolist()
    rand = rng.sample([n for n in range(L * N) if n not in set(chosen)], n_random)
    meas = {}
    for n in chosen + rand:
        l, k = divmod(n, N)
        a, e, lp = evaluate({l: [k]})
        meas[n] = [round(a - base[0], 4), round(e - base[1], 4), round(lp - base[2], 4)]
    neurons = []
    for n in range(L * N):
        l, k = divmod(n, N)
        w = writes[n]; up = w.argsort(descending=True)[:5].tolist(); dn = w.argsort()[:5].tolist()
        neurons.append(dict(l=l, n=k, trig=[[CHARS[t], round(share[n, t].item(), 3)] for t in trig[n]],
                            ans=round((mass_ans[n] / mass[n].sum().clamp(min=1e-9)).item(), 3), score=round(score[n].item(), 3),
                            fam=best["fam"][n], set=best["set"][n], rA=round(best["rA"][n].item(), 3),
                            ctx=[[s, round(v, 2)] for s, v in zip(top_ctx[n], top_v[n].tolist()) if s is not None][:6],
                            up=[[CHARS[t], round(w[t].item(), 2)] for t in up], down=[[CHARS[t], round(w[t].item(), 2)] for t in dn],
                            credit=round(credit[n].item(), 4), meas=meas.get(n), rand=n in set(rand)))
    mc = [(neurons[n]["credit"], meas[n][2]) for n in chosen + rand]
    r_cm = float(np.corrcoef([a for a, _ in mc], [b for _, b in mc])[0, 1])
    sc = np.array([x["score"] for x in neurons])
    summary = dict(base=dict(char_acc=round(base[0], 4), exact=round(base[1], 4), logp=round(base[2], 4)),
                   score_over_half=round(float((sc > 0.5).mean()), 3), score_median=round(float(np.median(sc)), 3),
                   families={f: sum(1 for x in neurons if x["fam"] == f) for f in FAMS},
                   credit_vs_measured_r=round(r_cm, 3),
                   measured_any_exact_drop=sum(1 for n in chosen if meas[n][1] < 0), measured_random_exact_drop=sum(1 for n in rand if meas[n][1] < 0),
                   n_measured=len(chosen), n_random=len(rand))
    print(name, json.dumps(summary), flush=True)
    return dict(neurons=neurons, summary=summary)


def main():
    emails = W.dataset(300, 3001, "test")
    A, B = items(emails[:150]), items(emails[150:])
    t = time.time()
    out = dict(kind="tiny_neurons", method=__doc__.split("\n\n")[0], corpus=dict(emails=300, seed=3001, items_A=len(A), items_B=len(B)),
               models={m: atlas(m, A, B) for m in ("rl", "sft")})
    out["seconds"] = round(time.time() - t)
    p = ROOT / "web/bundles/tiny_neurons.json"
    p.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    print("wrote", p, p.stat().st_size // 1024, "kB in", out["seconds"], "s")


if __name__ == "__main__":
    main()
