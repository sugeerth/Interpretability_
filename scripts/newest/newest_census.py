"""Newest models: config anatomy for each new repository, plus Prism's layout check where the library has a built-in class.
Reads only config.json files (no weights, no repository code).   python scripts/newest/newest_census.py repo [repo ...]
Merges into web/bundles/newest_census.json."""
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
P = ROOT / "web" / "bundles" / "newest_census.json"


def first(c, *ks):
    return next((c[k] for k in ks if c.get(k) not in (None, "")), None)


def anatomy(repo):
    api = json.loads(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}?expand[]=createdAt&expand[]=safetensors", timeout=60).read())
    raw = json.loads(urllib.request.urlopen(f"https://huggingface.co/{repo}/raw/main/config.json", timeout=60).read())
    c = raw.get("text_config") or raw
    lt = c.get("layer_types") or []
    kinds = {k: lt.count(k) for k in sorted(set(lt))}
    E = first(c, "n_routed_experts", "num_experts", "num_local_experts")
    k = first(c, "num_experts_per_tok", "num_experts_per_token", "moe_topk")
    total = (api.get("safetensors") or {}).get("total")
    feats = []
    if first(c, "index_topk"): feats.append(f"sparse attention: each query reads the top {c['index_topk']} earlier tokens")
    if first(c, "indexer_budget"): feats.append(f"sparse attention indexer: each query reads {c['indexer_budget']} earlier tokens (keys compressed {c.get('indexer_compress_ratio', 1)}x)")
    if first(c, "hc_count"): feats.append(f"hyper-connections: {c['hc_count']} parallel residual streams")
    if first(c, "ngram_size"): feats.append(f"{c['ngram_size']}-gram embedding memory ({c.get('heads_per_ngram')} heads per n-gram, {c.get('split_ngram_parts')} table shards)")
    if first(c, "ple_embed_dim"): feats.append("per-layer embeddings")
    if first(c, "kv_lora_rank"): feats.append(f"latent (MLA) attention, KV rank {c['kv_lora_rank']}")
    if any("linear" in x for x in kinds) or first(c, "linear_num_value_heads"): feats.append("linear-attention layers")
    sw = first(c, "sliding_window", "sliding_window_size", "local_attention_window")
    if sw: feats.append(f"local attention window {sw}")
    if any("loop" in str(v).lower() for v in (c.get("model_type"), raw.get("model_type"))): feats.append("looped (weight-shared) depth")
    if first(c, "num_nextn_predict_layers", "mtp_num_hidden_layers"): feats.append("multi-token prediction head")
    if E: feats.append(f"{E} experts, {k} per token" + (f" + {first(c, 'n_shared_experts', 'num_shared_experts')} shared" if first(c, "n_shared_experts", "num_shared_experts") else ""))
    from transformers import CONFIG_MAPPING
    mt = c.get("model_type") or raw.get("model_type")
    builtin = mt in CONFIG_MAPPING
    row = dict(repo=repo, created=api.get("createdAt", "")[:10], params_b=round(total / 1e9, 2) if total else None, model_type=mt, layers=first(c, "num_hidden_layers"),
               hidden=first(c, "hidden_size"), experts=E, top_k=k, active_share=round(k / E, 4) if E and k else None, layer_kinds=kinds or None, features=feats,
               builtin_class=builtin, needs_repo_code=bool(raw.get("auto_map")) and not builtin)
    if builtin:
        from prism.compat import check_structure
        r = check_structure(repo)
        row["layout_check"] = dict(ok=r["ok"], error=r.get("error"), note=r.get("note"), passed=sum(bool(x.get("ok")) for x in r.get("checks", [])), total=len(r.get("checks", [])))
    return row


if __name__ == "__main__":
    d = json.loads(P.read_text()) if P.exists() else dict(kind="newest_census", models=[])
    have = {m["repo"]: i for i, m in enumerate(d["models"])}
    for repo in sys.argv[1:]:
        try:
            row = anatomy(repo)
        except Exception as e:
            row = dict(repo=repo, error=f"{type(e).__name__}: {str(e)[:200]}")
        row["checked"] = time.strftime("%Y-%m-%d")
        if repo in have: d["models"][have[repo]] = row
        else: d["models"].append(row)
        print(json.dumps(row)[:400], flush=True)
    d["updated"] = time.strftime("%Y-%m-%d")
    P.write_text(json.dumps(d, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
