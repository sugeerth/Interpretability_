"""Router anatomy of the largest new mixture-of-experts models, read from the weights by HTTP range requests.
No model is loaded and no repository code runs; only each sampled layer's router matrix (and load-balancing bias) is fetched.

Per layer: how many independent directions the router uses (participation ratio of its singular values, as a share of
the expert count), the closest pair of experts (cosine between router rows: near 1 means two experts are chosen by the
same inputs), and, where the model has a load-balancing bias, how far it spreads and whether it holds back the experts
whose router rows are largest (correlation of bias with row norm).
    python scripts/newest/newest_big_routers.py   -> web/bundles/newest_big_routers.json"""
import json, re, struct, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
MODELS = ["ai-sage/GigaChat4-708B-A41B", "inclusionAI/LingSante-3.1-flash", "baidu/ERNIE-5.5-Flash-Preview", "Aleph-Alpha/Kolibri-1.1",
          "InfiX-ai/InfiX-V1-base", "RecursiveSI/flint-v1.1", "ai-sage/GigaChat4-37B-A4B", "Amazon-FMR/Ergo"]
DT = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}


def get(u, a, b, tries=5):
    for k in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(u, headers={"Range": f"bytes={a}-{b}"}), timeout=120).read()
        except Exception:
            time.sleep(2 ** k)
    raise RuntimeError(u)


_hdr = {}
def header(u):
    if u not in _hdr:
        n = struct.unpack("<Q", get(u, 0, 7))[0]
        _hdr[u] = (json.loads(get(u, 8, 7 + n)), 8 + n)
    return _hdr[u]


def fetch(repo, idx, name):
    u = f"https://huggingface.co/{repo}/resolve/main/{idx[name]}"
    h, off = header(u); m = h[name]; a, b = m["data_offsets"]
    if m["dtype"] not in DT:
        raise ValueError(f"{name}: {m['dtype']}")
    return torch.frombuffer(bytearray(get(u, off + a, off + b - 1)), dtype=DT[m["dtype"]]).float().reshape(m["shape"])


def study(repo, n_layers=12):
    idx = json.loads(urllib.request.urlopen(f"https://huggingface.co/{repo}/resolve/main/model.safetensors.index.json", timeout=60).read())["weight_map"]
    cfg = json.loads(urllib.request.urlopen(f"https://huggingface.co/{repo}/raw/main/config.json", timeout=60).read())
    cfg = cfg.get("text_config", cfg)
    gates = {}
    for k in idx:
        mm = re.match(r"(.*?layers\.(\d+)\.)(.*)$", k)
        if not mm or "experts." in k: continue
        rest = mm.group(3)
        if re.fullmatch(r"(mlp|block_sparse_moe|moe|feed_forward)\.(gate|router)(\.(gate|router|weight|linear\.weight))*(\.weight)?", rest) or rest.endswith("router.weight") or rest.endswith("gate.weight") and ("mlp.gate" in rest or "moe" in rest):
            if rest.endswith("weight"): gates.setdefault(int(mm.group(2)), {})["W"] = k
        if re.search(r"(e_score_correction_bias|expert_bias|router_bias)$", rest):
            gates.setdefault(int(mm.group(2)), {})["b"] = k
    E = cfg.get("n_routed_experts") or cfg.get("num_experts") or cfg.get("moe_num_experts") or cfg.get("num_local_experts")
    if isinstance(E, list): E = E[0]
    L = sorted(gates)
    pick = [L[round(i * (len(L) - 1) / (n_layers - 1))] for i in range(n_layers)] if len(L) > n_layers else L
    pick = sorted(set(pick))
    def one(l):
        g = gates[l]; row = dict(layer=l)
        if "W" in g:
            W = fetch(repo, idx, g["W"])
            if W.dim() == 2 and E and W.shape[0] != E and W.shape[1] == E: W = W.T
            if W.dim() != 2 or (E and W.shape[0] != E): return dict(layer=l, skipped=f"shape {list(W.shape)}")
            n = W.norm(dim=1); Wn = W / n[:, None].clamp_min(1e-12); C = Wn @ Wn.T; C.fill_diagonal_(-1)
            s = torch.linalg.svdvals(W - W.mean(0)); pr = float(s.pow(2).sum() ** 2 / s.pow(4).sum())
            i = int(C.max(1).values.argmax()); j = int(C[i].argmax())
            row.update(experts=W.shape[0], d=W.shape[1], directions=round(pr, 1), directions_share=round(pr / W.shape[0], 3), max_cos=round(float(C[i, j]), 3), pair=[i, j],
                       pairs_over_05=int((C > 0.5).sum() // 2), norm_cv=round(float(n.std() / n.mean()), 3))
        if "b" in g:
            b = fetch(repo, idx, g["b"]).flatten()
            row.update(bias_spread=round(float(b.max() - b.min()), 4), bias_std=round(float(b.std()), 4))
            if "W" in g and row.get("experts") == b.numel():
                row["bias_vs_norm"] = round(float(torch.corrcoef(torch.stack([b, n]))[0, 1]), 3)
                row["held_back"] = int((b < b.mean() - 2 * b.std()).sum())
        return row
    with ThreadPoolExecutor(6) as ex:
        rows = list(ex.map(one, pick))
    return dict(repo=repo, experts=E, top_k=cfg.get("num_experts_per_tok") or cfg.get("moe_k") or cfg.get("moe_topk"), moe_layers=len(L), layers=rows,
                has_router_weight=any("W" in g for g in gates.values()), has_bias=any("b" in g for g in gates.values()))


def main():
    out = dict(kind="newest_big_routers", date=time.strftime("%Y-%m-%d"), models=[])
    for repo in (sys.argv[1:] or MODELS):
        t = time.time()
        try:
            r = study(repo)
        except Exception as e:
            r = dict(repo=repo, error=f"{type(e).__name__}: {str(e)[:200]}")
        out["models"].append(r)
        print(repo, round(time.time() - t), "s", json.dumps([{k: v for k, v in x.items() if k in ("layer", "directions_share", "max_cos", "bias_spread", "bias_vs_norm")} for x in r.get("layers", [])])[:600], r.get("error", ""), flush=True)
        (ROOT / "web" / "bundles" / "newest_big_routers.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
