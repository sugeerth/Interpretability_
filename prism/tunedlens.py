"""Tuned lens (Belrose et al. 2023, arXiv:2303.08112), graded against the logit lens.

The logit lens decodes layer l's residual stream with the final norm and unembedding, as if the remaining layers
did nothing. A tuned lens first applies one learned affine map per layer, h -> h + h W_l + b_l, trained so that
decoding it matches the model's own final distribution (KL divergence) on ordinary text. With W_l = 0 and b_l = 0
it is the logit lens, so training starts from the logit lens.

Graded three ways, all on data the translators never saw:
  1. KL to the model's final distribution, per layer, on held-out text;
  2. how often each lens's top token already equals the model's final top token, per layer;
  3. on stored examples, how well each lens's answer-minus-contrast curve over depth tracks the measured
     activation-patching curve at the last position (Pearson r): which readout follows the causal picture.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .backend import WhiteBoxModel


def collect(m: WhiteBoxModel, texts: list, max_tokens: int = 4096, ctx: int = 128) -> tuple:
    """Residual states of every layer [L,N,d] and the final state [N,d], skipping each text's first position."""
    hs, fin, n = [], [], 0
    for t in texts:
        ids = m.encode(t)[:, :ctx]
        if ids.shape[1] < 3:
            continue
        with torch.no_grad():
            c = m.forward(ids, cache=["resid_pre"])
        hs.append(torch.stack(c.resid_pre, 0)[:, 0, 1:].float())
        fin.append(c.resid_final[0, 1:].float())
        n += ids.shape[1] - 1
        if n >= max_tokens:
            break
    return torch.cat(hs, 1)[:, :max_tokens], torch.cat(fin, 0)[:max_tokens]


class TunedLens(torch.nn.Module):
    def __init__(self, n_layers: int, d: int):
        super().__init__()
        self.W = torch.nn.Parameter(torch.zeros(n_layers, d, d))
        self.b = torch.nn.Parameter(torch.zeros(n_layers, d))

    def translate(self, layer: int, h: torch.Tensor) -> torch.Tensor:
        return h + h @ self.W[layer] + self.b[layer]


def _decode(m: WhiteBoxModel, h: torch.Tensor) -> torch.Tensor:
    x = m.final_norm(h.to(m.unembed.weight.dtype)) if m.final_norm is not None else h
    return (m.unembed(x) / m.logit_scale).float()


def train(m: WhiteBoxModel, H: torch.Tensor, Hf: torch.Tensor, steps: int = 200, batch: int = 64, lr: float = 1e-3,
          seed: int = 0, progress=None) -> TunedLens:
    """Fit every layer's translator to the model's final distribution (forward KL), all layers per step."""
    L, N, d = H.shape
    lens = TunedLens(L, d)
    opt = torch.optim.Adam(lens.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    frozen = list(m.final_norm.parameters() if m.final_norm is not None else []) + list(m.unembed.parameters())
    was = [p.requires_grad for p in frozen]
    for p in frozen:
        p.requires_grad_(False)
    for step in range(steps):
        idx = torch.randint(0, N, (batch,), generator=g)
        with torch.no_grad():
            target = F.log_softmax(_decode(m, Hf[idx]), -1)
        loss = 0.0
        for layer in range(L):
            pred = F.log_softmax(_decode(m, lens.translate(layer, H[layer, idx])), -1)
            loss = loss + F.kl_div(pred, target, log_target=True, reduction="batchmean")
        opt.zero_grad()
        (loss / L).backward()
        opt.step()
        if progress and step % 25 == 0:
            progress(step, float(loss.detach()) / L)
    for p, w in zip(frozen, was):
        p.requires_grad_(w)
    return lens


@torch.no_grad()
def grade_text(m: WhiteBoxModel, lens: TunedLens, H: torch.Tensor, Hf: torch.Tensor, chunk: int = 128) -> dict:
    """Held-out KL to the final distribution and top-1 agreement with the final top token, per layer, both lenses."""
    L, N, _ = H.shape
    kl = torch.zeros(2, L)
    agree = torch.zeros(2, L)
    for s in range(0, N, chunk):
        target = F.log_softmax(_decode(m, Hf[s:s + chunk]), -1)
        top = target.argmax(-1)
        for layer in range(L):
            for k, h in enumerate((H[layer, s:s + chunk], lens.translate(layer, H[layer, s:s + chunk]))):
                lp = F.log_softmax(_decode(m, h), -1)
                kl[k, layer] += F.kl_div(lp, target, log_target=True, reduction="sum")
                agree[k, layer] += (lp.argmax(-1) == top).sum()
    kl, agree = kl / N, agree / N
    return dict(tokens=N, kl_logit=[round(float(v), 3) for v in kl[0]], kl_tuned=[round(float(v), 3) for v in kl[1]],
                top1_logit=[round(float(v), 3) for v in agree[0]], top1_tuned=[round(float(v), 3) for v in agree[1]])


def _pearson(a: list, b: list) -> float | None:
    x, y = torch.tensor(a, dtype=torch.float64), torch.tensor(b, dtype=torch.float64)
    if x.std() < 1e-12 or y.std() < 1e-12:
        return None
    return round(float(torch.corrcoef(torch.stack([x, y]))[0, 1]), 3)


@torch.no_grad()
def grade_example(m: WhiteBoxModel, lens: TunedLens, task, patch_last: list | None = None) -> dict:
    """Answer rank and metric per layer at the last position under both lenses; correlation with patching."""
    c = m.forward(task.ids, cache=["resid_pre"])
    L = m.n_layers
    out = {}
    for name, f in (("logit", lambda l, h: h), ("tuned", lambda l, h: lens.translate(l, h))):
        lg = torch.stack([_decode(m, f(l, c.resid_pre[l][0, -1:].float()))[0] for l in range(L)])  # [L,V]
        metric = [round(float(v), 3) for v in task.read(lg)]
        rank = [int((row > row[task.target]).sum()) for row in lg]
        out[name] = dict(metric=metric, rank=rank, first_top1=next((l for l, v in enumerate(rank) if v == 0), None),
                         tracks_patching=_pearson(metric, patch_last) if patch_last else None)
    return out
