import torch, json, glob, re
from lora import load, trials
def us(B, A):
    q, r = torch.linalg.qr(B); u, s, vh = torch.linalg.svd(r @ A, full_matrices=False); return q @ u, s
res = {}
G = None
for p in sorted(glob.glob("lora/trial_*.st")):
    t = p.split("/")[-1][:-3]; mods = load(p); cols = []; per = []
    for (l, name), ab in sorted(mods.items()):
        A, B = ab["A"], ab["B"]
        if name == "mlp.experts":
            E = B.shape[1] // 2
            for e in range(E):
                U, S = us(B[:, 2*e:2*e+2], A[2*e:2*e+2]); cols.append(U * S); per.append((l, "expert", e, U, S))
        else:
            U, S = us(B, A); cols.append(U * S); per.append((l, name.split(".")[-1], -1, U, S))
    M = torch.cat(cols, 1); u, s, _ = torch.linalg.svd(M, full_matrices=False); e = s**2 / (s**2).sum()
    res[t] = dict(energy_top=[round(float(x), 4) for x in e[:4]], G=u[:, :2], per=per)
    print(t, "energy in global dirs 1..4:", res[t]["energy_top"])
root = res["trial_010_ref5_th2_kl0.2245"]; G = root["G"]
# each module's directions against the global pair
import statistics as st
c1 = [float((U[:, 0] @ G).norm()) for (_, _, _, U, S) in root["per"]]
c2 = [float((U[:, 1] @ G).norm()) for (_, _, _, U, S) in root["per"] if S[1] > 1e-3 * S[0]]
sv = [float(S[1] / S[0]) for (*_, S) in root["per"]]
print("modules' first direction inside global plane: min", round(min(c1), 4), "median", round(st.median(c1), 4))
print("second direction inside plane: min", round(min(c2), 4), "median", round(st.median(c2), 4), "n", len(c2))
print("s2/s1 median", round(st.median(sv), 4), "min", round(min(sv), 4), "max", round(max(sv), 4))
ex = [float(S.norm()) for (l, k, e, U, S) in root["per"] if k == "expert"]
print("expert delta norm: min", round(min(ex), 4), "median", round(st.median(ex), 4), "max", round(max(ex), 4), "zero-ish", sum(x < 1e-3 for x in ex))
for t, r in res.items():
    o = float((r["G"].T @ G).pow(2).sum() / 2); print(t, "global plane overlap with default", round(o, 4))
torch.save({t: r["G"] for t, r in res.items()}, "planes.pt")
