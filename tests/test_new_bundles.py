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
