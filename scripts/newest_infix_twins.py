"""InfiX-V1 (211B, 288 experts): are experts 256-287 copies of earlier experts? Router rows and expert weights compared
by range reads of the fused expert tensors (only the two experts' slices are fetched). Merges "infix_twins" into
web/bundles/newest_big_routers.json."""
import json, sys, time, urllib.request
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent))
import newest_big_routers as b

REPO = "InfiX-ai/InfiX-V1-base"


def expert_slice(idx, name, e):
    u = f"https://huggingface.co/{REPO}/resolve/main/{idx[name]}"
    h, off = b.header(u); m = h[name]; a, _ = m["data_offsets"]; shape = m["shape"]
    per = 1
    for s in shape[1:]: per *= s
    nb = per * {"BF16": 2, "F16": 2, "F32": 4}[m["dtype"]]
    raw = b.get(u, off + a + e * nb, off + a + (e + 1) * nb - 1)
    return torch.frombuffer(bytearray(raw), dtype=b.DT[m["dtype"]]).float().reshape(shape[1:])


def main(layers=(5, 16, 30, 41)):
    idx = json.loads(urllib.request.urlopen(f"https://huggingface.co/{REPO}/resolve/main/model.safetensors.index.json", timeout=60).read())["weight_map"]
    rows = []
    for l in layers:
        W = b.fetch(REPO, idx, f"model.layers.{l}.moe.gate.weight"); Wn = W / W.norm(dim=1, keepdim=True)
        C = Wn[256:] @ Wn[:256].T                                  # new experts against the first 256
        best, src = C.max(1)
        old = Wn[:256] @ Wn[:256].T; old.fill_diagonal_(-1)
        pairs = []
        for k in best.argsort(descending=True)[:4].tolist() + best.argsort()[:2].tolist():
            e_new, e_old = 256 + k, int(src[k]); sims = {}
            for part in ("gate_proj", "up_proj", "down_proj"):
                x = expert_slice(idx, f"model.layers.{l}.moe.{part}.weight", e_new).flatten(); y = expert_slice(idx, f"model.layers.{l}.moe.{part}.weight", e_old).flatten()
                sims[part] = round(float(x @ y / (x.norm() * y.norm())), 4)
            # control: the same old expert against its nearest neighbour among the first 256
            pairs.append(dict(new=e_new, closest_old=e_old, router_cos=round(float(best[k]), 4), weight_cos=sims))
        ctl_i = int(old.max(1).values.argmax()); ctl_j = int(old[ctl_i].argmax()); x = expert_slice(idx, f"model.layers.{l}.moe.gate_proj.weight", ctl_i).flatten(); y = expert_slice(idx, f"model.layers.{l}.moe.gate_proj.weight", ctl_j).flatten()
        rows.append(dict(layer=l, new_experts=int(W.shape[0] - 256), new_router_cos_median=round(float(best.median()), 4), new_router_cos_min=round(float(best.min()), 4),
                         new_over_09=int((best > 0.9).sum()), old_pairs_max_cos=round(float(old.max()), 4), old_pairs_over_09=int((old > 0.9).sum() // 2),
                         control_old_pair=dict(pair=[ctl_i, ctl_j], gate_proj_cos=round(float(x @ y / (x.norm() * y.norm())), 4)), pairs=pairs))
        print(json.dumps(rows[-1])[:900], flush=True)
    p = Path(__file__).resolve().parent.parent / "web" / "bundles" / "newest_big_routers.json"
    d = json.loads(p.read_text()); d["infix_twins"] = dict(repo=REPO, date=time.strftime("%Y-%m-%d"), layers=rows); p.write_text(json.dumps(d, indent=1))


if __name__ == "__main__":
    main()
