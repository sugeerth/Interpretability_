"""Layout-check large open models without their weights and store the table.   python scripts/bundles/build_layouts.py [ids...]"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from prism.compat import check_structure  # noqa: E402

OUT = ROOT / "web" / "bundles"
MODELS = ["moonshotai/Kimi-K3", "moonshotai/Kimi-K3.1-Pro", "moonshotai/Kimi-K2.6", "moonshotai/Kimi-K2.5", "moonshotai/Kimi-Linear-48B-A3B-Base",
          "zai-org/GLM-5.3", "zai-org/GLM-5.3-Flash", "zai-org/GLM-4.7",
          "deepseek-ai/DeepSeek-V4-Flash", "deepseek-ai/DeepSeek-V3.2", "MiniMaxAI/MiniMax-M3", "MiniMaxAI/MiniMax-M2.7",
          "Qwen/Qwen3.8-27B", "Qwen/Qwen3.5-397B-A17B", "openai/gpt-oss-20b", "openai/gpt-oss-120b",
          "ibm-granite/granite-4.2-8b", "mistralai/Mistral-Large-4-1T-A52B", "unsloth/Llama-4-Scout-17B-16E",
          "unsloth/gemma-4-12b", "baidu/ERNIE-5.5-Flash-Base"]
WHY = {"deepseek-ai/DeepSeek-V4-Flash": "Its hash-routed experts need the token ids inside the feed-forward layers; Prism feeds embeddings, so this layout is not read yet.",
       "mistralai/Mistral-Large-4-1T-A52B": "The library has no text-only class for it.", "zai-org/GLM-5.3-Flash": "The library has no text-only class for it.",
       "baidu/ERNIE-5.5-Flash-Base": "The installed library does not know this architecture.",
       "unsloth/gemma-4-12b": "Per-layer head sizes; the shrinking step does not handle them yet.",
       "unsloth/Llama-4-Scout-17B-16E": "Fails inside the attribution step; not investigated yet."}
rows = []
for name in sys.argv[1:] or MODELS:
    r = check_structure(name)
    if not r["ok"] and name in WHY:
        r["note"] = WHY[name]
    rows.append(r)
    print(name, "ok" if r["ok"] else "FAIL", r.get("real"), r.get("note", ""), r.get("error", "")[:120], flush=True)
rows.sort(key=lambda r: not r["ok"])
(OUT / "layouts.json").write_text(json.dumps(dict(kind="layouts", models=rows), ensure_ascii=False, separators=(",", ":"), allow_nan=False))
idx = json.loads((OUT / "index.json").read_text())
if not any(x["kind"] == "layouts" for x in idx):
    idx.append(dict(id="layouts", title="Large models: layout checks", kind="layouts"))
    (OUT / "index.json").write_text(json.dumps(idx, indent=1))
print("done", sum(r["ok"] for r in rows), "of", len(rows))
