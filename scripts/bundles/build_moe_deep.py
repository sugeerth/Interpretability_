"""MoE deep dive on Granite: router attribution, reaction split, routing consistency, base vs instruct.

    python scripts/bundles/build_moe_deep.py
"""
import gc
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from prism import methods as M  # noqa: E402
from prism.backend import WhiteBoxModel  # noqa: E402
from prism.moe_deep import checkpoint_diff, reaction_split, router_attribution, routing_consistency  # noqa: E402
from prism.study import _boot, prompts_for  # noqa: E402

OUT = ROOT / "web" / "bundles"
BASE, BASE31, INSTR = "ibm-granite/granite-3.0-1b-a400m-base", "ibm-granite/granite-3.1-1b-a400m-base", "ibm-granite/granite-3.0-1b-a400m-instruct"
study = {x["model"]["name"]: x for x in json.loads((OUT / "study.json").read_text())["models"]}
res = dict(kind="moe_deep", model=BASE)
t0 = time.time()
m = WhiteBoxModel.load(BASE)
items = prompts_for(m, 40)
tasks = [M.make_task(m, it["prompt"], it["target"], it["contrast"]) for it in items]
de = m.d_expert


def expert_writes(task):
    c = m.forward(task.ids, cache=["neurons", "resid_pre"])
    d, _ = m.unembed_dir(c.resid_final[0, -1], task.readout_weights(c.logits[0, -1]))
    out = torch.zeros(m.n_layers, m.n_experts)
    for l in range(m.n_layers):
        n, P = c.neurons[l][0, -1].float(), m.mlp_proj_matrix(l).float()
        sc = c.mlp_scale[l][0, -1].float() if c.mlp_scale and c.mlp_scale[l] is not None else 1.0
        out[l] = ((n[:, None] * P).view(m.n_experts, de, -1).sum(1) * sc * m.resid_mult) @ d.float()
    return out


obs = study[BASE]["observations"]
per, parts_tot, layer_tot = [], {}, None
for k, (it, task) in enumerate(zip(items, tasks)):
    ew = expert_writes(task)
    l, e = divmod(int(ew[16:].argmin()) + 16 * m.n_experts, m.n_experts)     # the expert writing most against the answer, late layers
    ra = router_attribution(m, task, l, e, top=12)
    row = dict(prompt=k, layer=l, expert=e, write=round(float(ew[l, e]), 3), margin=ra["margin"], exact=ra["exact"], parts=ra["parts"][:6], embedding=ra["embedding"])
    lt = torch.tensor(ra["by_layer"] + [0.0] * (m.n_layers - len(ra["by_layer"])))
    layer_tot = lt if layer_tot is None else layer_tot + lt
    for p in ra["parts"]:
        parts_tot[p["name"]] = parts_tot.get(p["name"], 0.0) + p["margin"]
    cop = [o for o in obs if o["p"] == k and o["role"] == 0 and o["c"] > 0]
    if cop:
        c0 = max(cop, key=lambda o: o["c"])
        T = task.ids.shape[1]
        rs = reaction_split(m, task, l, e, [M.head_hook(m, c0["l"], c0["h"], 0.0, pos=T - 1)])
        ra2 = router_attribution(m, task, l, e, hooks=[M.head_hook(m, c0["l"], c0["h"], 0.0, pos=T - 1)])
        row.update(copier=f"{c0['l']}.{c0['h']}", split=rs, margin_without_copier=ra2["margin"], chosen_without_copier=ra2["chosen"],
                   copier_share_of_margin=next((p["margin"] for p in ra["parts"] if p["name"] == f"head {c0['l']}.{c0['h']}"), None))
    per.append(row)
    if k % 10 == 0:
        print(k, l, e, row["write"], ra["margin"], ra["exact"], row.get("copier"), row.get("split"), flush=True)
N = len(per)
which = {}
for p in per:
    which[f"L{p['layer']}E{p['expert']}"] = which.get(f"L{p['layer']}E{p['expert']}", 0) + 1
sp = [p for p in per if p.get("split", {}).get("available")]
rout = [p["split"]["routing_part"] for p in sp]; comp = [p["split"]["computation_part"] for p in sp]; tot = [p["split"]["change"] for p in sp]
res["router"] = dict(n=N, exact_share=round(sum(p["exact"] for p in per) / N, 3), which_expert=dict(sorted(which.items(), key=lambda x: -x[1])),
                     top_parts=[dict(name=k, mean_margin=round(v / N, 3)) for k, v in sorted(parts_tot.items(), key=lambda x: -abs(x[1]))[:12]],
                     by_layer=[round(float(v) / N, 3) for v in layer_tot], mean_margin=round(sum(p["margin"] for p in per) / N, 3),
                     embedding=round(sum(p["embedding"] for p in per) / N, 3), examples=per[:8])
res["reaction"] = dict(n=len(sp), mean_change=round(sum(tot) / len(tot), 3) if tot else None, routing=round(sum(rout) / len(rout), 3) if rout else None,
                       computation=round(sum(comp) / len(comp), 3) if comp else None, routing_share=round(sum(rout) / sum(tot), 3) if tot and abs(sum(tot)) > 1e-9 else None,
                       routing_ci=_boot(rout), computation_ci=_boot(comp), dropped_out=sum(not p["split"]["still_chosen"] for p in sp),
                       margin_drop=round(sum(p["margin"] - p["margin_without_copier"] for p in sp) / len(sp), 3) if sp else None,
                       copier_share=round(sum((p["copier_share_of_margin"] or 0) for p in sp) / max(1e-9, sum(p["margin"] for p in sp)), 3) if sp else None)
print("router", {k: v for k, v in res["router"].items() if k not in ("examples",)}, flush=True)
print("reaction", res["reaction"], flush=True)
res["consistency"] = {BASE: routing_consistency(m, tasks)}
print("consistency base", res["consistency"][BASE]["mean_last"], res["consistency"][BASE]["mean_other"], res["consistency"][BASE]["chance"], round(time.time() - t0), "s", flush=True)
del m; gc.collect()
for name in (BASE31, INSTR):
    try:
        m = WhiteBoxModel.load(name)
        tk = [M.make_task(m, it["prompt"], it["target"], it["contrast"]) for it in items]
        res["consistency"][name] = routing_consistency(m, tk)
        res.setdefault("routing_sets", {})
        print("consistency", name, res["consistency"][name]["mean_last"], res["consistency"][name]["mean_other"], flush=True)
        del m; gc.collect()
    except Exception as e:
        print(name, "SKIPPED", type(e).__name__, str(e)[:150], flush=True)
try:
    res["diff"] = checkpoint_diff(BASE, INSTR)
    d = res["diff"]
    print("diff router", d["router"][:4], "expert mean", d["expert_mean"][:4], "attn", d["attention"][:4], flush=True)
except Exception as e:
    print("diff SKIPPED", type(e).__name__, str(e)[:200], flush=True)
(OUT / "moe_deep.json").write_text(json.dumps(res, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
idx = json.loads((OUT / "index.json").read_text())
if not any(x["kind"] == "moe_deep" for x in idx):
    idx.append(dict(id="moe_deep", title="Mixture of experts: routing, attribution and fine-tuning", kind="moe_deep"))
    (OUT / "index.json").write_text(json.dumps(idx, indent=1))
print("done", round(time.time() - t0), "s")
