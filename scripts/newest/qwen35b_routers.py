"""Follow-up to build_qwen35b.py: why do Qwen3.5's and Qwen4's routers line up a little by index?

Rotations are free in a transformer's residual stream, so two independently trained models should agree on no
coordinate. A small cosine between router row e of one model and router row e of the other can come from two things:
the same expert index meaning the same thing (shared ancestry), or a direction that every router row shares and that
happens to sit on the same coordinates in both models. The first raises matched pairs only; the second raises all
pairs alike. This compares matched with mismatched pairs, removes each model's mean router row and compares again,
and reports the coordinates the mean rows lean on. Weights only (about 42 MB per model).

    python scripts/newest/qwen35b_routers.py          # adds "router_follow" to web/bundles/qwen35b.json
"""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "newest"))
from newest_dec04 import Repo  # noqa: E402

A, B = "Qwen/Qwen3.5-35B-A3B", "Qwen/Qwen4-35B-A3B"
r = lambda x, k=4: round(float(x), k)


def main():
    RA, RB = Repo(A), Repo(B)
    rows = []
    for l in range(40):
        g = {}
        for M, R in ((A, RA), (B, RB)):
            g[M] = R.T(f"model.language_model.layers.{l}.mlp.gate.weight").float()
        na = g[A] / g[A].norm(dim=1, keepdim=True); nb = g[B] / g[B].norm(dim=1, keepdim=True)
        C = na @ nb.T; off = (C.sum() - C.diag().sum()) / (256 * 255)
        ma, mb = g[A].mean(0), g[B].mean(0)
        ca, cb = g[A] - ma, g[B] - mb
        ca = ca / ca.norm(dim=1, keepdim=True); cb = cb / cb.norm(dim=1, keepdim=True)
        Cc = ca @ cb.T; offc = (Cc.sum() - Cc.diag().sum()) / (256 * 255)
        share_a = float(ma.norm() ** 2 / g[A].pow(2).sum(1).mean()); share_b = float(mb.norm() ** 2 / g[B].pow(2).sum(1).mean())
        ta = set(ma.abs().topk(8).indices.tolist()); tb = set(mb.abs().topk(8).indices.tolist())
        rows.append(dict(layer=l, matched=r(C.diag().mean()), mismatched=r(off), matched_centred=r(Cc.diag().mean()), mismatched_centred=r(offc),
                         mean_rows_cos=r(torch.dot(ma, mb) / (ma.norm() * mb.norm()), 3), mean_share=[r(share_a, 3), r(share_b, 3)],
                         top_coords=[sorted(ta), sorted(tb)], shared_top_coords=len(ta & tb)))
        print(rows[-1], flush=True)
    p = ROOT / "web/bundles/qwen35b.json"; d = json.loads(p.read_text())
    d["router_follow"] = dict(layers=rows, chance_single=r(1 / 2048 ** 0.5, 4),
                              note="matched = router row e in Qwen3.5 vs row e in Qwen4, mean over 256; mismatched = all other pairs; centred = after removing each model's mean router row")
    p.write_text(json.dumps(d, separators=(",", ":"), ensure_ascii=False))


if __name__ == "__main__":
    main()
