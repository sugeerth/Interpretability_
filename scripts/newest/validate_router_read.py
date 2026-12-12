"""Does reading a router through the embedding predict real routing? (web/bundles/router_read_check.json)

The 35B read (build_qwen35b.py) guesses, from weights alone, which expert each token goes to: the router row with the
largest cosine to the token's input embedding. That guess ignores everything attention and earlier layers add. Here
the same guess is made for a small mixture of experts that runs on this CPU, ibm-granite/granite-3.0-1b-a400m-base
(32 experts, 8 per token), and checked against the experts the model actually selects on WikiText, layer by layer.

    python scripts/newest/validate_router_read.py
"""
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NAME = "ibm-granite/granite-3.0-1b-a400m-base"
r = lambda x, k=4: round(float(x), k)


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from prism.icalens import corpus
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(NAME)
    m = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.float32).eval()
    E = m.get_input_embeddings().weight.detach()
    routers = [(n, p.detach()) for n, p in m.named_parameters() if "router" in n and p.dim() == 2]
    L, K = len(routers), m.config.num_experts_per_tok
    n_exp = routers[0][1].shape[0]
    texts = corpus()[:40]
    hit1 = torch.zeros(L); hitk = torch.zeros(L); n = 0
    load_pred = torch.zeros(L, n_exp); load_real = torch.zeros(L, n_exp)
    for t in texts:
        ids = tok(t, return_tensors="pt").input_ids[:, :160]
        with torch.no_grad():
            o = m(ids, output_router_logits=True)
        x = E[ids[0]]; xn = x / x.norm(dim=1, keepdim=True)
        for l, (_, g) in enumerate(routers):
            pred = (xn @ (g / g.norm(dim=1, keepdim=True)).T).argmax(1)
            real = o.router_logits[l].reshape(ids.shape[1], -1).topk(K, dim=-1).indices
            hit1[l] += (real[:, 0] == pred).sum(); hitk[l] += (real == pred[:, None]).any(1).sum()
            load_pred[l] += torch.bincount(pred, minlength=n_exp); load_real[l] += torch.bincount(real.flatten(), minlength=n_exp)
        n += ids.shape[1]
    lp = load_pred / load_pred.sum(1, keepdim=True); lr = load_real / load_real.sum(1, keepdim=True)
    corr = [float(torch.corrcoef(torch.stack([lp[l], lr[l]]))[0, 1]) for l in range(L)]
    out = dict(kind="router_read_check", date=time.strftime("%Y-%m-%d"), model=NAME, experts=n_exp, top_k=K, layers=L, tokens=n,
               top1_match=[r(x / n) for x in hit1], in_topk=[r(x / n) for x in hitk], chance_top1=r(1 / n_exp), chance_topk=r(K / n_exp),
               load_correlation=[r(c, 3) for c in corr],
               note="guess = router row with the largest cosine to the token's input embedding; real = the experts the model selects at that layer for that token on WikiText; measured")
    (ROOT / "web/bundles/router_read_check.json").write_text(json.dumps(out, separators=(",", ":")))
    print("layer0 in top-k", out["in_topk"][0], "top1", out["top1_match"][0], "mean in top-k", r(sum(out["in_topk"]) / L), "chance", out["chance_topk"])


if __name__ == "__main__":
    main()
