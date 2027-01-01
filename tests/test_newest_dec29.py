"""Dec 29 newest-models cycle: Ling-3.3-flash routers (read from weights) and Pascal Mini Base second pass (measured)."""
import json, os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = json.load(open(os.path.join(ROOT, "web", "bundles", "newest_dec29.json")))


def test_bundle_rebuilds(tmp_path):
    out = tmp_path / "b.json"
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "newest", "dec29", "bundle.py"), str(out)], check=True, capture_output=True)
    assert json.load(open(out)) == B


def test_ling_anatomy_and_magnet_expert():
    A = B["ling"]["anatomy"]; L = B["ling"]["layers"]
    assert A["experts"] == 512 and A["top_k"] == 8 and A["mla_layers"] == [7, 15, 23, 31, 39, 47, 55, 63, 71] and A["kda_layers"] == 63
    assert len(L) == 68 and L[0]["layer"] == 4 and L[-1]["layer"] == 71
    M = B["ling"]["magnet"]
    assert M["layer"] == 71 and M["expert"] == 453 and M["bias"] < -0.2 and M["z"] < -30 and M["next_lowest"] > -0.05
    assert M["cos_mean_row"] < 0.05 < 0.4 < M["median_cos_mean_row"]                       # points away from the shared direction
    early = sorted(r["bias_std"] for r in L if r["layer"] < 12); late = sorted(r["bias_std"] for r in L if r["layer"] >= 60)
    assert late[len(late) // 2] > 3 * early[len(early) // 2]                                   # balancing works harder late
    assert L[-1]["max_cos"] > 0.9 and L[0]["max_cos"] < 0.6


def test_ling_twin_routers_are_not_twin_experts():
    for p in B["ling"]["pairs"]:
        assert p["router_cos"] > 0.75 and p["out_overlap"] > 2 * p["rand_out_overlap"] and p["out_overlap"] < 0.2


def test_pascal_reimplementation_matches_report_and_routing_intervention():
    P = B["pascal"]; b = P["bpb"]
    assert abs(b["pt"]["two_passes"] - P["report_bpb"]["pt"]["two"]) < 0.02 and abs(b["pt"]["one_pass"] - P["report_bpb"]["pt"]["one"]) < 0.02
    for l in ("pt", "en"):
        two, reuse, rnd, one = (b[l][k] for k in ("two_passes", "reuse_router", "random_pass2", "one_pass"))
        assert two < reuse < rnd < one and reuse - two > 0.15 and (reuse - two) / (rnd - two) > 0.75   # reusing pass 1's router ~ random
        assert sum(P["overlap"][l]) / 4 < 1.5 * P["overlap_chance"]                                 # near-disjoint per token
    assert P["docs"] == {"pt": 40, "en": 40}
