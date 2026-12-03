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
