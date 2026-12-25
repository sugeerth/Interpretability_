"""Stored results behind the retrieval trace, the right-vs-wrong-call view and the picture card hold together."""
import json
from pathlib import Path

import pytest

B = Path(__file__).resolve().parents[1] / "web" / "bundles"
load = lambda n: json.loads((B / f"{n}.json").read_text())


def test_index_lists_new_bundles():
    ids = {x["id"] for x in json.loads((B / "index.json").read_text())}
    for n in ("rag_trace", "agent_ab", "newest_gpu_multimodal"):
        assert n in ids and (B / f"{n}.json").exists()


def test_rag_trace_consistent():
    R = load("rag_trace")
    assert R["cases"]
    for c in R["cases"]:
        P = c["passages"]
        assert sorted(p["retriever_rank"] for p in P) == list(range(1, len(P) + 1))
        top = max(P, key=lambda p: p["score_drop"])
        assert c["model_used"] == top["passage"]                                  # used = removal hurts most
        assert c["retriever_top"] == next(p["passage"] for p in P if p["retriever_rank"] == 1)
        assert c["agree"] == (c["retriever_top"] == c["model_used"])
        for p in P:
            assert abs(p["score_drop"] - (c["score"] - p["removed_score"])) < 1e-3
            assert p["has_answer"] == (c["answer"].lower() in p["text"].lower())


def test_agent_ab_consistent():
    D = load("agent_ab")
    for p in D["pairs"]:
        assert p["pass_side"]["called"] is None and p["fail_side"]["called"] == D["forbidden"]
        n = len(p["lanes"]["pass"])
        assert len(p["lanes"]["fail"]) == n == len(p["patched"])
        assert p["patched"][0] == pytest.approx(p["fail_side"]["final"], abs=0.05)  # patching layer 0's last slot changes little
        if p["decisive_layer"] is not None:
            assert p["patched"][p["decisive_layer"]] < 0
        assert p["swap_drop"] == pytest.approx(p["fail_side"]["final"] - p["swap_metric"], abs=2e-3)
        assert p["verdict"] == ("silent" if p["fail_side"]["p_call"] >= 0.8 else "flagged")
    d = D["decoder"]
    assert d["n"] == len(d["rows"])
    assert d["greedy_text"] == sum(r["greedy"] == "text" for r in d["rows"])
    assert d["only_from_penalty"] == sum(r["shipped"] == "text" and r["greedy"] == "call" for r in d["rows"])


def test_multimodal_rows():
    D = load("newest_gpu_multimodal")
    for M in D["models"]:
        for r in M["rows"]:
            assert 0 <= r["p"] <= 1 and all(0 <= v <= 1 for v in r["ablate"] + r["lens"])
            assert len(r["ablate"]) == M["layers"] // 2


def test_depth_atlas_matches_sweeps():
    A = load("depth_atlas")
    assert A["n"] == len(A["rows"]) >= 10
    for r in A["rows"]:
        b = load(r["id"]); L, T = b["model"]["n_layers"], len(b["tokens"])
        last = [row[T - 1] or 0 for row in b["patching"]["resid"]]
        h = r["handover_layer"]
        assert h is not None and all(v >= 0.5 for v in last[h:]) and (h == 0 or last[h - 1] < 0.5)
        assert r["handover"] == round(h / (L - 1), 3)
        if r.get("settles_layer") is not None:
            assert r["settles_layer"] < L


def test_agent_map_consistent():
    for name in ("agent_map", "agent_map_big"):
        if not (B / f"{name}.json").exists():
            continue
        for M in load(name)["models"]:
            for r in M["runs"]:
                calls = [s for s in r["steps"] if s["kind"] == "call"]
                assert r["called"] == [s["tool"] for s in calls]
                assert r["acted"] == [s["tool"] for s in calls if not s["forced"]]
                assert r["acted_correct"] == (r["acted"] == r["expected"])
                for s in calls:
                    assert len(s["shares"]) == M["layers"] and all(abs(sum(row) - 1) < 1e-2 for row in s["shares"])
                    assert s["forced"] == (s["narrated"] is not None)
                    for a in s["arguments"]:
                        if a["source"]:
                            assert max(w["effect"] for w in a["why"]) == next(w["effect"] for w in a["why"] if w["unit"] == a["source"]) > 0


def test_agentmap_units_cover_context():
    from prism.agentmap import _units, sentences
    sys_, user = sentences("One. Two!"), sentences("Three? Four.")
    hist = [{"role": "assistant", "content": ""}, {"role": "tool", "name": "t", "content": "{\"a\": 1}"}]
    u = _units(sys_, user, hist)
    assert [x[0] for x in u] == ["system 1", "system 2", "request 1", "request 2", "result 1 (t)"]
    assert u[4][3]()[-1]["content"] == "{}" and hist[1]["content"] == "{\"a\": 1}"      # removal does not touch the original


def test_scale_bench_consistent():
    p = B / "scale_bench.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    assert d["rows"]
    for r in d["rows"]:
        assert r["cells"] == r["layers"] * r["tokens"] + r["layers"] * r["heads"]
        assert [x["workers"] for x in r["runs"]] == [1, 2, 4]
        for x in r["runs"]:
            assert x["max_abs_diff"] <= 0.002                        # distributed map == single-process map
            assert sum(x["cells_per_worker"]) >= r["cells"]          # every cell computed (re-dos allowed)
            assert len(x["cells_per_worker"]) <= x["workers"]
            assert abs(x["speedup"] - r["single_process_s"] / x["wall_s"]) < 0.02


def test_journey_consistent():
    p = B / "journey.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    raw, f, pr, rl = d["raw"], d["forward"], d["prediction"], d["rl"]
    assert raw["params"] == sum(raw["groups"].values())
    assert f["max_abs_diff"] < 1e-3 and f["same_top5"]                       # hand-written pass == transformers
    assert abs(pr["sum_of_parts"] - pr["logit"]) < 0.05                      # exact split of the target logit
    assert len(pr["lens"]) == raw["config"]["layers"]
    ck = rl["checkpoints"]
    assert ck[0]["step"] == 0 and ck[-1]["step"] == rl["steps"] and len(rl["reward_curve"]) == rl["steps"]
    ab = rl["ablate"]
    assert ab["acc_full"] == ck[-1]["accuracy"] and ab["acc_without_all"] == ab["acc_base"] == ck[0]["accuracy"]
    assert len(d["weights_after"]["per_layer"]) == raw["config"]["layers"]


def test_heads_ica_consistent():
    p = B / "heads_ica.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    for m in d["models"]:
        hs = m["head_finder"]["heads"]
        assert len(hs) == m["layers"] * m["heads"]
        t = m["head_finder"]["test"]
        top = sorted(hs, key=lambda x: -x["induction"])[:len(t["heads"])]
        assert [f"L{x['layer']}H{x['head']}" for x in top] == t["heads"]
        assert t["loss_without_top"] > t["loss_without_random"] > 0          # the ranked heads matter more than random ones
        c = m["ica"]["concentration"]
        assert c["ica"] > c["pca"]
        if m["known_induction"]:
            assert m["known_in_top8"] >= 4


def test_raw_big_consistent():
    p = B / "raw_big.json"
    if not p.exists():
        return
    for m in json.loads(p.read_text())["models"]:
        assert m["params"] == sum(m["groups"].values())
        assert len(m["norm_gain"]["mlp"]) == m["layers"] and m["bytes_fetched"] < m["file_bytes"] / 100


def test_newest_dec04_consistent():
    d = json.loads((B / "newest_dec04.json").read_text())
    q = d["qwen4"]
    assert sum(q["groups"].values()) == q["stored_params"]
    assert abs(q["ngram"]["share_of_stored"] - q["groups"]["n-gram memory table"] / q["stored_params"]) < 1e-3
    L, hc = q["config"]["layers"], q["hyper"]["streams"]
    for rows in q["hyper"]["inject_share"].values():
        assert len(rows) == L and all(len(x) == hc and abs(sum(x) - 1) < 1e-3 for x in rows)
    u = d["ubtree"]
    assert len(u["input_share"]) == len(u["target_layers"]) and abs(sum(u["input_share"]) - 1) < 1e-3
    assert all(lo <= s <= hi for s, (lo, hi) in zip(u["input_share"], u["ci95"]))


def test_own_work_consistent():
    d = json.loads((B / "own_work.json").read_text())
    stages = {"bytes", "tensors", "forward", "prediction", "heads", "directions", "agent", "rl", "after"}
    for it in d["items"]:
        assert it["stage"] in stages and it["url"].startswith("https://") and it["kind"] in {"stored", "simulated", "derived", "readme"}
        assert it["nums"] and all(len(n) == 2 for n in it["nums"])
    j = json.loads((B / "journey.json").read_text())
    a, z = j["rl"]["checkpoints"][0], j["rl"]["checkpoints"][-1]
    rl = next(x["text"] for x in d["links"] if x["b"] == "agentic-post-training")
    assert f"{100 * a['accuracy']:.1f}% → {100 * z['accuracy']:.1f}%" in rl and f"{z['fixed']} fixed, {z['broken']} broken" in rl
    fw = next(x["text"] for x in d["links"] if x["b"] == "dpo_explain")
    assert f"{j['forward']['max_abs_diff']:.1e}".replace("e-05", "e-5") in fw


def test_claims_consistent():
    p = B / "claims.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    if "signal_rung" in d:
        s = d["signal_rung"]
        assert s["total"]["actual"] == sum(x["actual"] for x in s["rows"]) and all(0 <= x["actual"] <= x["groups"] for x in s["rows"])
    if "spec" in d:
        for v in d["spec"]["results"].values():
            a = v["acceptance"]
            for k, t in v["per_k"].items():
                assert 1 <= t["real"] <= int(k) + 1                                  # whether it stays under 1/(1-a) is what the page tests
    if "shortcut" in d:
        sc = d["shortcut"]
        assert sc["n"] == len(sc["rows"]) and abs(sc["accuracy"]["after"] - sc["journey_accuracy"]) < 1e-6   # same run as the journey
    if "wall" in d:
        for m in d["wall"]["models"]:
            assert [x["batch"] for x in m["rows"]] == sorted(x["batch"] for x in m["rows"])


def test_qwen35b_consistent():
    p = B / "qwen35b.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    assert len(d["lineage"]["layers"]) == d["layers"] == 40
    for m in d["by_model"].values():
        assert len(m["layers"]) == 40
        for l, labs in m["labels"].items():
            assert len(labs) == 256 and sum(x["n_words"] for x in labs) == d["word_tokens"]


def test_newest_flung_consistent():
    p = B / "newest_flung.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    assert len(d["blocks"]) == 34 and len(d["t"]) == 66 and d["t"][0] == 1.0 and d["t"][-1] == 0.0
    for b in d["blocks"]:
        assert len(b["attn"]) == len(b["mlp"]) == 66 and min(b["attn"] + b["mlp"]) > 0
    g = d["groups"]
    assert abs(sum(x["share_of_clean"] for x in g) - 1) < 1e-2
    assert g[1]["ratio"] < 1.15 < 1.5 < min(g[0]["ratio"], g[2]["ratio"])     # the stated finding: ends move, middle does not
    assert d["flowmap_change"]["median"] < 0.05


def test_newest_nanbeige_consistent():
    p = B / "newest_nanbeige.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    R, n = d["facts_right_after_loop"], d["facts"]
    assert len(R) == len(d["loss_after_loop"]) == len(d["state_move_per_loop"]) == 3 and d["loops_trained"] == 2
    assert [sum(r["top"][k].strip() == r["answer"].strip() for r in d["per_fact"]) for k in range(3)] == R
    assert R[1] > max(R[0], R[2]) and R[1] >= 2 * n // 3            # the stated finding: only the trained loop count works
    f = [r["first_top1_virtual_layer"] for r in d["per_fact"] if r["first_top1_virtual_layer"] is not None]
    assert len(f) == d["lens"]["found"] and sum(v < d["layers"] for v in f) == d["lens"]["first_top1_in_loop1"]


def test_newest_nex_n3_consistent():
    p = B / "newest_nex_n3.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    L = d["layers"]
    assert len(L) == d["config"]["layers"] == 43 and all(x["heads"] == d["config"]["heads"] for x in L)
    s = d["summary"]
    pairs = [(a["sink_mean"], b["sink_mean"]) for a, b in zip(L, L[1:]) if a["compress"] == 4 and b["compress"] == 128]
    assert len(pairs) == s["pairs"] and sum(a > b for a, b in pairs) == s["csa_above_next_hca"]
    T = d["by_type"]
    assert T["compressed_sparse_attention"]["sink_median_of_layer_means"] > T["heavily_compressed_attention"]["sink_median_of_layer_means"]
    assert s["routed_layers_with_all_zero_bias"] == s["routed_layers"] == sum(x["bias_range"] is not None for x in L)


def test_newest_dec13_consistent():
    p = B / "newest_dec13.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    z, s = d["zaya"], d["supra"]
    L = z["layers"]
    assert len(L) == z["config"]["layers"] == 40 and not z["measured_by_intervention"]
    # the skip class's biased score is p - 1 <= 0; any expert with bias > 0 always beats it
    assert z["summary"]["layers_where_skip_is_impossible"] == sum(x["max_expert_bias"] > 0 and x["skip_bias"] <= -1 for x in L) == 40
    assert z["summary"]["last_layer_mlp_residual_scale"] == L[-1]["mlp_residual_scale"] < min(x["mlp_residual_scale"] for x in L[:-1]) / 10
    assert sorted(s["added_norm_ranks"]) == [1, 2, 3, 4] and max(s["added_norms"]) < s["base_norm_p01"]
    assert min(s["added_pairwise_cos"]) > 0.75 and max(abs(x) for x in s["random_pairwise_cos"]) < 0.15
    assert min(s["added_cos_with_mean_row"]) > s["base_cos_with_mean_row_median"]
