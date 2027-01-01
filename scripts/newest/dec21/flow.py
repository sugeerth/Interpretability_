"""Linear flow model of NemoChonk's wide residual, from the stored gates only.
Assumed per writing block i, stream s:  h_s <- ret_i[s]*h_s + w_i[s]*out_i ;  block input = sum_s read_i[s]*h_s
with read = softmax(read_logit), w = sigmoid(write_logit), ret = 1 - 0.1*sigmoid(retention_logit) (stated init 0.999 at logit -4.6).
Ignores what the blocks compute (their nonlinear functions): it says which block outputs CAN reach which later inputs, and how damped."""
import json, math, os, re, sys
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out_dec21")
from collections import defaultdict
sig = lambda x: 1 / (1 + math.exp(-x))
def sm(v): m = max(v); e = [math.exp(x - m) for x in v]; s = sum(e); return [x / s for x in e]
def load(path, pattern):
    d = json.load(open(path)); B = defaultdict(dict)
    for k, v in d.items():
        m = re.match(r"layers\.(\d+)\.(attention|ffn)_connection\.", k) or re.match(r"layers\.(\d+)\.(shortcut)_moe_reader", k)
        if m: B[(int(m.group(1)), m.group(2))]["ret" if "retention" in k else k.split(".")[-1].replace("_logit", "")] = v["values"]
    order = {"attention": 0, "shortcut": 1, "ffn": 2}
    blocks = []
    for (l, kind), f in sorted(B.items(), key=lambda x: (x[0][0], order[x[0][1]])):
        mixer = pattern[l]
        typ = {"attention": {"M": "gated-delta", "*": "sparse attention"}.get(mixer, "attention"),
               "ffn": "MoE" if (l + 1 < len(pattern) and pattern[l + 1] == "E") else "dense FFN", "shortcut": "MoE shortcut read"}[kind]
        blocks.append(dict(layer=l, kind=kind, type=typ, read=[round(x, 4) for x in sm(f["read"])] if "read" in f else None,
                           write=[round(sig(x), 4) for x in f["write"]] if "write" in f else None,
                           ret=[round(1 - 0.1 * sig(x), 5) for x in f["ret"]] if "ret" in f else None))
    ro = sm(d["wide_residual_readout.read_logit"]["values"])
    W = [b for b in blocks if b["write"]]
    # survival of a write at writer index i in stream s until the readout
    for i, b in enumerate(blocks):
        if not b["write"]: continue
        later = [c for c in blocks[i + 1:] if c["ret"]]
        surv = [math.prod(c["ret"][s] for c in later) for s in range(3)]
        b["survive"] = [round(x, 4) for x in surv]
        b["direct"] = round(sum(b["write"][s] * surv[s] * ro[s] for s in range(3)), 5)   # straight to the readout
        b["direct_by_stream"] = [round(b["write"][s] * surv[s] * ro[s], 5) for s in range(3)]
    # block-to-block reach: output of i into input of j (j after i), through the streams
    idx = [i for i, b in enumerate(blocks)]
    def reach(i, j):
        b, c = blocks[i], blocks[j]
        if not b["write"] or not c["read"]: return 0.0
        mid = [x for x in blocks[i + 1:j] if x["ret"]]
        return sum(b["write"][s] * math.prod(x["ret"][s] for x in mid) * c["read"][s] for s in range(3))
    for j, c in enumerate(blocks):
        if not c["read"]: continue
        srcs = sorted(((reach(i, j), i) for i in range(j)), reverse=True)[:3]
        c["top_sources"] = [dict(i=i, layer=blocks[i]["layer"], kind=blocks[i]["kind"], reach=round(r, 4)) for r, i in srcs if r > 0]
    return dict(blocks=blocks, readout=[round(x, 4) for x in ro], readout_logit=d["wide_residual_readout.read_logit"]["values"])
P = {"nano": (os.path.join(D, "nano_wide.json"), json.load(open(os.path.join(D, "nemochonk_nano_params.json")))["hybrid_layer_pattern"]),
     "flash": (os.path.join(D, "flash_wide.json"), json.load(open(os.path.join(D, "nemochonk_flash_params.json")))["hybrid_layer_pattern"])}
out = {k: load(p, pat) | dict(pattern=pat) for k, (p, pat) in P.items()}
json.dump(out, open(os.path.join(D, "flow.json"), "w"))
for k, o in out.items():
    B = o["blocks"]; W = [b for b in B if b["write"]]; tot = sum(b["direct"] for b in W)
    print("==", k, "blocks", len(B), "writers", len(W), "readout", o["readout"])
    top = sorted(W, key=lambda b: -b["direct"])[:8]
    print(" top direct-to-output:", [(b["layer"], b["kind"][:4], b["direct"]) for b in top], " share of top8", round(sum(b["direct"] for b in top) / tot, 3))
    half = [b for b in W if b["layer"] < len(o["pattern"]) / 2]; print(" first-half writers' share of direct reach", round(sum(b["direct"] for b in half) / tot, 3))
