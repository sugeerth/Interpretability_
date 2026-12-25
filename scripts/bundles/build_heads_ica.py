"""Head finder (after HeadVis) and ICA lens (after ICA Lens), the two Neuronpedia features of 2026, on GPT-2 and
Qwen2.5-0.5B-Instruct (web/bundles/heads_ica.json). GPT-2 is the check: its induction heads are known (5.1, 5.5, 6.9,
7.2, 7.10; Olsson et al. 2022, Wang et al. 2022).

    python scripts/bundles/build_heads_ica.py
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from prism.backend import WhiteBoxModel   # noqa: E402
from prism.headvis import head_finder     # noqa: E402
from prism.icalens import lens            # noqa: E402

KNOWN = {"gpt2": ["L5H1", "L5H5", "L6H9", "L7H2", "L7H10"]}
out = dict(kind="heads_ica", date=time.strftime("%Y-%m-%d"),
           sources=dict(headvis="https://transformer-circuits.pub/2026/headvis/index.html", neuronpedia_headvis="https://www.neuronpedia.org/blog/headvis",
                        ica_lens="https://arxiv.org/abs/2606.11722", neuronpedia_ica="https://www.neuronpedia.org/blog/neurons-ica"), models=[])
prev = {x['model']: x for x in json.loads((ROOT / 'web/bundles/heads_ica.json').read_text())['models']} if (ROOT / 'web/bundles/heads_ica.json').exists() else {}
for name, layer in (("gpt2", 6), ("Qwen/Qwen2.5-0.5B-Instruct", 12)):
    t0 = time.time()
    m = WhiteBoxModel.load(name, device="cpu")
    hf = prev[name]['head_finder'] if name in prev else head_finder(m, k=4, controls=6)
    ranked = sorted(hf["heads"], key=lambda x: -x["induction"])
    known = KNOWN.get(name)
    row = dict(model=name, layers=m.n_layers, heads=m.n_heads, head_finder=hf, known_induction=known,
               known_in_top8=sum(f"L{x['layer']}H{x['head']}" in (known or []) for x in ranked[:8]) if known else None)
    print(name, "heads", hf["test"], row["known_in_top8"], round(time.time() - t0), "s", flush=True)
    row["ica"] = lens(m, layer, k=48); row["ica"]["corpus"] = "WikiText-2 (test), 60k characters"
    print(name, "ica", row["ica"]["concentration"], row["ica"]["steering"][:3], round(time.time() - t0), "s", flush=True)
    out["models"].append(row)
    (ROOT / "web/bundles/heads_ica.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    del m
