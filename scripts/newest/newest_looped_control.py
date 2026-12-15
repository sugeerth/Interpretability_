"""Control for the looped-LFM3 finding: is the gain from looping, or from halving the block? WikiText-2 test, base model edited in place.
    python scripts/newest/newest_looped_control.py   -> merges "control" into web/bundles/newest_looped.json"""
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from prism.backend import WhiteBoxModel  # noqa: E402

wiki = "\n".join(x for x in pq.read_table(hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset")).column("text").to_pylist())
N, CH = 48, 256


def chunks(m, bos):
    ids = m.tok(wiki[:400000])["input_ids"]
    out = []
    for i in range(N):
        c = ids[i * CH:(i + 1) * CH]
        out.append(torch.tensor([([m.tok.bos_token_id] if bos else []) + c]))
    return out


def loss(m, cs, bos):
    tot, n = 0.0, 0
    for ids in cs:
        with torch.no_grad():
            lg = m.forward(ids).logits[0, :-1].float()
        tgt = ids[0, 1:]
        l = torch.nn.functional.cross_entropy(lg, tgt, reduction="none")
        if bos:
            l = l[1:]                                    # score the same tokens with and without BOS
        tot += float(l.sum()); n += l.numel()
    return round(tot / n, 4)


def scaled(m, layers, f):
    saved = []
    for l in layers:
        b = m.blocks[l]
        for name, p in b.named_parameters():
            if name.endswith(("post_operator_norm.weight", "post_ffn_norm.weight")):
                saved.append((p, p.data.clone())); p.data.mul_(f)
    return saved


res = {}
m = WhiteBoxModel.load("LiquidAI/LFM3-1.7B-Base")
names = sorted({n.split(".", 1)[1] for l in (8,) for n, _ in m.blocks[l].named_parameters()})
print("block params", names, flush=True)
for bos in (False, True):
    cs = chunks(m, bos)
    row = {"base": loss(m, cs, bos)}
    for lab, layers, f in [("half 8-11", range(8, 12), 0.5), ("0.75 8-11", range(8, 12), 0.75), ("half 16-19", range(16, 20), 0.5), ("half 2-5", range(2, 6), 0.5), ("skip 8-11", range(8, 12), 0.0)]:
        sv = scaled(m, layers, f)
        assert sv, "no post-norm weights found"
        row[lab] = loss(m, cs, bos)
        for p, d in sv:
            p.data.copy_(d)
    res["bos" if bos else "no_bos"] = row
    print("bos" if bos else "no_bos", row, flush=True)
del m
m = WhiteBoxModel.load("vaultpls/LFM3-1.7B-Looped")
for bos in (False, True):
    res["bos" if bos else "no_bos"]["looped"] = loss(m, chunks(m, bos), bos)
    print("looped", bos, res["bos" if bos else "no_bos"]["looped"], flush=True)
p = ROOT / "web" / "bundles" / "newest_looped.json"
d = json.loads(p.read_text()); d["control"] = dict(corpus="WikiText-2 test", chunks=N, tokens_per_chunk=CH, loss=res,
                                                   note="Post-attention and post-feed-forward norm weights scaled in place; 'skip' scales them to zero, so the block adds nothing.")
p.write_text(json.dumps(d, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
print("done")
