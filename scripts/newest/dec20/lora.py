import torch, json, glob, re
from safetensors import safe_open
P = "base_model.model.model.language_model.layers."
def load(path):
    f = safe_open(path, "pt"); mods = {}
    for k in f.keys():
        m = re.match(re.escape(P) + r"(\d+)\.(.*)\.lora_([AB])\.weight", k)
        mods.setdefault((int(m.group(1)), m.group(2)), {})[m.group(3)] = f.get_tensor(k).float()
    return mods
def sub(Bm):  # orthonormal basis of the output columns
    q, r = torch.linalg.qr(Bm); return q
def ov(U, V): return float((U.T @ V).pow(2).sum() / min(U.shape[1], V.shape[1]))  # 1 = same subspace, 0 = orthogonal
trials = {}
for p in sorted(glob.glob("lora/trial_*.st")):
    t = p.split("/")[-1][:-3]; mods = load(p); rows = []
    for (l, name), ab in sorted(mods.items()):
        A, B = ab["A"], ab["B"]
        if name == "mlp.experts":
            E = B.shape[1] // 2
            Us = [sub(B[:, 2*e:2*e+2]) for e in range(E)]
            norms = torch.stack([(B[:, 2*e:2*e+2] @ A[2*e:2*e+2]).norm() for e in range(E)])
            rows.append(dict(layer=l, module="experts", n=E, delta_norm_mean=float(norms.mean()), delta_norm_max=float(norms.max()),
                             U=Us[0], expert_same_subspace_min=min(ov(Us[0], u) for u in Us)))
        else:
            rows.append(dict(layer=l, module=name.split(".")[-1] if "shared" not in name else "shared_down", U=sub(B), delta_norm_mean=float((B @ A).norm())))
    trials[t] = rows
root = trials["trial_010_ref5_th2_kl0.2245"]
# 1) one subspace for the whole model?
Us = [r["U"] for r in root]
import itertools
ovs = [ov(a, b) for a, b in itertools.combinations(Us, 2)]
print("root modules", len(Us), "pairwise subspace overlap min/mean", round(min(ovs), 4), round(sum(ovs)/len(ovs), 4))
print("experts share one subspace within layer (min over layers):", round(min(r["expert_same_subspace_min"] for r in root if r["module"] == "experts"), 4))
# 2) across trials vs root
for t, rows in trials.items():
    o = [ov(rows[0]["U"], Us[0])]
    print(t, "modules", len(rows), "overlap with default", round(ov(rows[0]["U"], root[0]["U"]), 4),
          "layers", min(r["layer"] for r in rows), max(r["layer"] for r in rows))
# 3) strength profile by layer for the default
prof = {}
for r in root: prof.setdefault(r["layer"], {})[r["module"]] = round(r["delta_norm_mean"], 4)
for l in sorted(prof): print(l, prof[l])
