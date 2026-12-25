"""Olmicro: how much can the input lengthen a linear-attention head's memory? Weight-only bound.
The decay per token is exp(-exp(A_log) * softplus(a_proj·x + dt_bias)); x is the RMS-normed hidden state times the input
norm's gain. Treating x as isotropic with unit RMS per dimension, a_proj·x has spread sigma = ||a_row ⊙ gain||. We report
the half-life at a_proj·x = -2 sigma (the input pushing toward remembering), a generous bound, for the final checkpoint
of each size.   python scripts/newest/newest_olmicro_bound.py  -> merges "input_bound" into web/bundles/newest_olmicro.json"""
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "newest"))
from newest_olmicro import SIZES, config, header, tensor, url  # noqa: E402

rows = []
for s in SIZES:
    repo = f"allenai/olmicro-{s}-base"; c = config(repo); u = url(repo, "main"); h, off = header(u)
    base, bound = [], []
    for l, t in enumerate(c["layer_types"]):
        if t != "linear_attention":
            continue
        A = tensor(u, h, off, f"model.layers.{l}.linear_attn.A_log"); dt = tensor(u, h, off, f"model.layers.{l}.linear_attn.dt_bias")
        a = tensor(u, h, off, f"model.layers.{l}.linear_attn.a_proj.weight"); g = tensor(u, h, off, f"model.layers.{l}.input_layernorm.weight")
        sig = (a * g).norm(dim=1)
        hl = lambda z: [math.log(2) / max(float(r), 1e-9) for r in torch.exp(A) * torch.nn.functional.softplus(z)]
        base += hl(dt); bound += hl(dt - 2 * sig)
    base.sort(); bound.sort()
    rows.append(dict(size=s, median=round(base[len(base) // 2], 2), median_at_2sigma=round(bound[len(bound) // 2], 2), max_at_2sigma=round(bound[-1], 1),
                     share_over_100_at_2sigma=round(sum(x > 100 for x in bound) / len(bound), 3)))
    print(rows[-1], flush=True)
p = ROOT / "web" / "bundles" / "newest_olmicro.json"
d = json.loads(p.read_text()); d["input_bound"] = dict(rows=rows, note="Half-life when the input pushes toward remembering by two standard deviations, treating the normed input as isotropic with unit RMS; a generous weight-only bound, not a measurement on text.")
p.write_text(json.dumps(d, separators=(",", ":"), allow_nan=False))
