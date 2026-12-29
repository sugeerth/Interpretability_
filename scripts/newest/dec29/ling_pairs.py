"""Ling-3.3-flash follow-up (weights only): (1) for the most similar router rows at a few layers, are the two experts
also similar in their weights? Output subspaces of the down-projections (dequantized from FP8, 128x128 block scales)
compared by principal angles, which ignores the order of hidden units; the flattened cosine is kept only for reference. A random pair is the
control. (2) The heavily biased expert 453 at layer 71: its bias z-score, router-row norm rank and cosine with the mean row.
Writes out_dec29/ling_pairs.json."""
import json, os, random, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util
spec = importlib.util.spec_from_file_location("lg", os.path.join(os.path.dirname(os.path.abspath(__file__)), "ling_io.py")); io = importlib.util.module_from_spec(spec); spec.loader.exec_module(io)
OD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out_dec29"); J = json.load(open(os.path.join(OD, "ling.json")))
def down(L, e):
    n = f"model.layers.{L}.mlp.experts.{e}.down_proj.weight"; w = io.fp8(n); s = io.tensor(n + "_scale_inv")
    return w * np.repeat(np.repeat(s, 128, 0), 128, 1)[: w.shape[0], : w.shape[1]]
cos = lambda a, b: float(a.ravel() @ b.ravel() / np.linalg.norm(a) / np.linalg.norm(b))
def sub(a, b, k=32):
    """Permutation-invariant: mean squared cosine of principal angles between the two experts' top-k output subspaces
    (chance for random k-dim subspaces of R^4096: k/4096)."""
    ua, ub = np.linalg.svd(a, full_matrices=False)[0][:, :k], np.linalg.svd(b, full_matrices=False)[0][:, :k]
    return float((np.linalg.svd(ua.T @ ub, compute_uv=False) ** 2).mean())
random.seed(0); out = {"pairs": [], "magnet": None}
for L in (39, 55, 71):
    W = io.tensor(f"model.layers.{L}.mlp.gate.weight"); Wn = W / np.linalg.norm(W, axis=1, keepdims=True); C = Wn @ Wn.T; np.fill_diagonal(C, -1)
    i, j = np.unravel_index(C.argmax(), C.shape); a, b = random.sample(range(512), 2)
    di, dj, da, db = down(L, i), down(L, j), down(L, a), down(L, b)
    r = dict(layer=L, top_pair=[int(i), int(j)], router_cos=float(C[i, j]), down_cos=cos(di, dj), rand_pair=[a, b], rand_router_cos=float(C[a, b]), rand_down_cos=cos(da, db),
             out_overlap=sub(di, dj), rand_out_overlap=sub(da, db), chance_overlap=32 / 4096)
    out["pairs"].append(r); print(r, flush=True)
L = 71; W = io.tensor(f"model.layers.{L}.mlp.gate.weight"); b = io.tensor(f"model.layers.{L}.mlp.gate.expert_bias"); n = np.linalg.norm(W, axis=1)
e = int(np.argmin(b)); rest = np.delete(b, e); mu = W.mean(0)
out["magnet"] = dict(layer=L, expert=e, bias=float(b[e]), z=float((b[e] - rest.mean()) / rest.std()), next_lowest=float(np.sort(b)[1]),
    norm_rank=int((n > n[e]).sum()) + 1, norm=float(n[e]), median_norm=float(np.median(n)), cos_mean_row=cos(W[e], mu),
    median_cos_mean_row=float(np.median([cos(W[k], mu) for k in range(512)])))
print(out["magnet"]); json.dump(out, open(os.path.join(OD, "ling_pairs.json"), "w"), indent=1)
