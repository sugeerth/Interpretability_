"""Stored reward-driven circuit search (web/bundles/circuitsearch.json) and the 72B two-download circuit
(web/bundles/circuit70b.json): the numbers on the page follow from their own definitions."""
import json
from pathlib import Path

import pytest

B = Path(__file__).resolve().parents[1] / "web/bundles"


def _load(name):
    p = B / name
    if not p.exists():
        pytest.skip(f"{name} not built")
    return json.loads(p.read_text())


def test_circuit_search_bundle():
    cs, lab = _load("circuitsearch.json")["maps"], _load("circuitlab.json")["maps"]
    assert len(cs) >= 1
    for sid, m in cs.items():
        L, Q = lab[sid], m["search"]
        lam, T = Q["lam"], Q["trajectory"]
        # the reward is what it says it is, for the final circuit and at every step
        assert abs(Q["reward_value"] - (Q["restored"] - lam * len(Q["circuit"]))) < 2e-3, sid
        for t in T:
            assert abs(t["reward"] - (t["restored"] - lam * len(t["parts"]))) < 2e-3, (sid, t["step"])
        # seed steps are the lab's measured needed-order curve; every search move raises the reward
        seed = [t for t in T if t["action"] in ("seed", "seed_blocks")]
        for t in seed:
            if t["action"] == "seed_blocks":       # started from the block-first circuit
                assert t["parts"] == m["coarse"]["circuit"] and Q["seed"] == "block-first search", sid
                continue
            assert t["parts"] == L["keep_needed"][len(t["parts"])]["parts"], sid
            assert abs(t["restored"] - L["keep_needed"][len(t["parts"])]["restored"]) < 1e-6, sid
        moves = T[1 + len(seed):]
        for a, b in zip(T[len(seed):], moves):
            assert b["reward"] > a["reward"], (sid, b["step"])
            assert b["action"] in ("add", "drop")
            assert (b["part"] in b["parts"]) == (b["action"] == "add")
        assert T[-1]["parts"] == Q["circuit"]
        # same-size comparisons come from the lab curves
        n = min(len(Q["circuit"]), len(L["keep"]) - 1)
        assert Q["same_size_by_credit"] == L["keep"][n]["restored"]
        assert Q["same_size_by_need"] == L["keep_needed"][n]["restored"]
        # block-first: scoring blocks costs fewer runs than scoring parts whenever a layer has more than one head
        C = m["coarse"]
        assert C["runs"] == C["score_runs"] + C["search_runs"]
        assert C["fine_runs"] == C["fine_score_runs"] + C["fine_search_runs"]
        if m["heads"] > 1:
            assert C["score_runs"] < C["fine_score_runs"], sid
        assert set(C["circuit"]) <= set(L["single"])
        # fragile = exactly the parts whose knockout alone puts the contrast ahead
        hi = m["clean_metric"]
        want = {p for p, v in L["single"].items() if hi + v["delta"] < 0}
        assert {f["part"] for f in m["risk"]["fragile"]} == want, sid
        mx = max(m["risk"]["massive"], key=lambda x: x["ratio"])
        assert m["risk"]["massive_max"]["ratio"] == mx["ratio"]
        for r in m["risk"]["amplify"]:
            assert r["part"] in L["single"]


def test_circuit70b_bundle():
    z = _load("circuit70b.json")
    blocks = list(z["blocks"])
    assert len(blocks) == 2 * z["layers"]
    # two downloads; the second pass repeats the first's clean and corrupted scores
    assert len(z["downloads"]) >= 2
    assert abs(z["pass2_check"]["clean"] - z["clean"]["score"]) < 1e-2
    assert abs(z["pass2_check"]["corrupted"] - z["corrupted"]["score"]) < 1e-2
    assert z["naive_bytes"] > 10 * sum(d["bytes"] for d in z["downloads"])
    # orders follow the stored measurements
    nd = [z["blocks"][b]["noised"] for b in z["needed"]]
    assert nd == sorted(nd) and sorted(z["needed"]) == sorted(blocks)
    cr = [z["blocks"][b]["credit"] for b in z["credited"]]
    assert cr == sorted(cr, reverse=True)
    gap = z["clean"]["score"] - z["corrupted"]["score"]
    for name, c in z["curves"].items():
        assert c[0]["k"] == 0 and c[0]["restored"] == 0 and c[-1]["k"] == len(blocks) and c[-1]["restored"] == 1
        ks = [p["k"] for p in c]
        assert ks == sorted(ks)
        for p in c[1:-1]:
            assert abs(p["restored"] - (p["score"] - z["corrupted"]["score"]) / gap) < 2e-3, (name, p["k"])
    for n in ("needed", "credited"):
        bst = z["best"][n]
        pts = [p for p in z["curves"][n] if p["k"] < len(blocks)]
        assert abs(bst["reward"] - max(p["restored"] - z["lam"] * p["k"] for p in pts)) < 1e-3
        assert bst["blocks"] == z[n][:bst["k"]]
    if "refine" in z:                                   # pass 3: each block dropped alone from the first working set
        R = z["refine"]
        assert abs(R["clean_check"] - z["clean"]["score"]) < 1e-2
        assert set(R["drop"]) == set(z["needed"][:R["base_k"]])
        assert all(min(R["ks"]) > 0 and k < R["base_k"] for k in R["ks"])
