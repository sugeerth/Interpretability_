"""Gather the comparable numbers from every stored result into one benchmark table.   python scripts/bundles/build_benchmark.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "web" / "bundles"
idx = json.loads((OUT / "index.json").read_text())
EXACT = "token swap (exact)"
examples, per = [], {}
for x in idx:
    if x["kind"] != "sweep":
        continue
    b = json.loads((OUT / f"{x['id']}.json").read_text())
    a = b.get("attribution")
    if not a or "methods" not in a:
        continue
    ex = next(m for m in a["methods"] if m["method"] == EXACT)
    ref = ex["deletion_score"] or 1e-9
    for m in a["methods"]:
        if m["method"] == EXACT:
            continue
        d = per.setdefault(m["method"], dict(rel=[], rank=[], wins=0))
        d["rel"].append(m["deletion_score"] / ref)
        if m["rank_agreement"] is not None:
            d["rank"].append(m["rank_agreement"])
        d["wins"] += m["method"] == a["best"]
    per.setdefault("random order", dict(rel=[], rank=[], wins=None))["rel"].append(a["random_deletion_score"] / ref)
    c = b.get("circuit") if isinstance(b.get("circuit"), dict) else None
    c90 = None
    if c and "faithfulness" in c:
        for t in c["faithfulness"].get("minimal", []) or []:
            if abs(t.get("threshold", 0) - 0.9) < 1e-6:
                c90 = t.get("pruned_size") or t.get("size")
    d = b["dla"]
    pat = b.get("patching") if isinstance(b.get("patching"), dict) else {}
    examples.append(dict(model=b["model"]["name"], task=x["title"], exact=abs(d["total"] + d.get("constant", 0.0) - b["predictions"]["metric"]) < 0.02 * max(1.0, abs(b["predictions"]["metric"])) or not d.get("exact_norm", True),
                         best=a["best"], ig_error=a.get("ig_relative_error"), patching_correlation=pat.get("approx_correlation"),
                         circuit_90=c90, n_components=c["n_components"] if c else None, relevance_drift=a["flow"]["relevance"]["conservation_error"]))
mean = lambda v: round(sum(v) / len(v), 3) if v else None
methods = sorted((dict(method=k, mean_relative_deletion=mean(v["rel"]), mean_rank_agreement=mean(v["rank"]), wins=v["wins"]) for k, v in per.items()), key=lambda r: -r["mean_relative_deletion"])
agents = []
tp = OUT / "toolmap.json"
if tp.exists():
    for t in json.loads(tp.read_text())["models"]:
        ms = t.get("multi_step") or {}
        agents.append(dict(model=t["model"]["name"], right=t["n_correct"], n=t["n_calls"], multi_right=ms.get("n_correct"), multi_n=ms.get("n_steps"),
                           n_wrong=t.get("n_wrong"), single_fix=t.get("n_single_fix"), readable_depth=t["mean_readable_depth"]))
# how often does a credited part behave as credited when it is switched off? (from the analyst runs stored with each example)
tests = {}
for x in idx:
    if x["kind"] != "sweep":
        continue
    for f in ((json.loads((OUT / f"{x['id']}.json").read_text()).get("analyst") or {}).get("findings") or []):
        if f["kind"] in ("head", "unit", "layer", "expert"):
            t = tests.setdefault(f["kind"], dict(kind=f["kind"], confirmed=0, weaker=0, refuted=0))
            t["confirmed" if f["status"] == "confirmed" else "refuted" if f["status"] == "refuted" else "weaker"] += 1
for t in tests.values():
    t["n"] = t["confirmed"] + t["weaker"] + t["refuted"]
bench = dict(tests=sorted(tests.values(), key=lambda t: -t["confirmed"] / t["n"]), kind="bench", n_examples=len(examples), n_models=len({e["model"] for e in examples}), methods=methods, examples=examples, agents=agents)
(OUT / "bench.json").write_text(json.dumps(bench, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
if not any(x["kind"] == "bench" for x in idx):
    idx.append(dict(id="bench", title="Benchmarks", kind="bench"))
    (OUT / "index.json").write_text(json.dumps(idx, indent=1))
for m in methods:
    print(m)
print([(t["kind"], t["confirmed"], t["n"]) for t in bench["tests"]])
print(len(examples), "examples from", bench["n_models"], "models")
