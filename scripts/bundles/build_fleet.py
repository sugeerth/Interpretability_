"""Health-probe every model that passes the self-check and store the side-by-side table.

    python scripts/bundles/build_fleet.py [model ids...]      # resumable: reports are kept in .fleet/
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from prism.scan import fleet  # noqa: E402

OUT = ROOT / "web" / "bundles"
work = ROOT / ".fleet"
work.mkdir(exist_ok=True)
checked = {x["model"]: x for x in json.loads((OUT / "models.json").read_text())["models"]}
models = sys.argv[1:] or sorted((n for n, x in checked.items() if x["ok"]), key=lambda n: checked[n]["info"]["n_params"])
hp = OUT / "health.json"
if hp.exists():                                   # reuse health probes that are already stored
    for h in json.loads(hp.read_text())["models"]:
        f = work / (h["model"]["name"].replace("/", "__") + ".json")
        if not f.exists() and h["model"]["name"] in checked:
            f.write_text(json.dumps(dict(model=h["model"]["name"], self_check=checked[h["model"]["name"]], health=h)))
table = fleet(models, str(work), tools=False, say=lambda r: print(r["model"], r.get("loss"), r.get("dead_share"), r.get("critical_layers"), r.get("redundant_layers"), r.get("seconds"), r.get("error"), flush=True))
from prism.scan import fleet_similarity  # noqa: E402
reports = [json.loads(f.read_text()) for f in sorted(work.glob("*.json")) if f.name != "fleet.json"]
table["similarity"] = fleet_similarity([x for x in reports if x["model"] in models])
sm = table["similarity"]
print("within family", sm["within_family"], "between", sm["between_families"], "nearest neighbour in same family", sm["nearest_same_family"], "of", sm["nearest_n"], flush=True)
(OUT / "fleet.json").write_text(json.dumps(table, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
idx = json.loads((OUT / "index.json").read_text())
if not any(x["kind"] == "fleet" for x in idx):
    idx.append(dict(id="fleet", title="Fleet: all probed models", kind="fleet"))
    (OUT / "index.json").write_text(json.dumps(idx, indent=1))
print("done")
