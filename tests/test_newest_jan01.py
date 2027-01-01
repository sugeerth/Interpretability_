"""Jan 1 newest-models cycle: River-1 streams, LLaDA3.0-Air routers vs Ling-3.3-flash, Neo-Flash loop gate (all read from weights)."""
import json, os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = json.load(open(os.path.join(ROOT, "web", "bundles", "newest_jan01.json")))


def test_bundle_rebuilds(tmp_path):
    out = tmp_path / "b.json"
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "newest", "jan01", "bundle.py"), str(out)], check=True, capture_output=True)
    assert json.load(open(out)) == B


def test_river_scratch_lane():
    R = B["river"]; S = R["summary"]; A = R["anatomy"]
    assert A["streams"] == 4 and A["layers"] == 62 and A["experts"] == 1536 and A["top_k"] == 16 and len(R["subs"]) == 124
    ro = S["readout"]; assert ro[0] + ro[1] > 0.97 and ro[2] < 0.03 and ro[3] < 0.01                      # output reads streams 0 and 1
    assert S["attn_write_top"][2] > 31 and S["mlp_read_top"][2] > 20                                       # yet stream 2 is busiest inside
    assert S["visibility_median"][2] < 0.2 < S["visibility_median"][1]                                     # and mostly hidden from the output
    assert S["stay_median"] > 0.95                                                                        # streams behave like lanes
    fb = R["final"]["bias"]; assert min(fb[0], fb[1]) - max(fb[2], fb[3]) > 5 * R["final"]["dyn_std"]      # robust to the input-dependent part
    for s in R["subs"]: assert abs(sum(s["read"]) - 1) < 1e-3


def test_llada_same_recipe_no_magnet():
    S = B["llada"]["summary"]
    assert S["worst_z"] > -15 and S["llada_layers_below_z20"] == 0 and S["ling_worst_z"] < -40 and S["ling_layers_below_z20"] >= 1
    assert S["std_last"] > 8 * S["std_first"] and S["cos_last"] > 0.85 > 0.7 > S["cos_first"]
    assert B["llada"]["anatomy"]["experts"] == 512 and B["llada"]["anatomy"]["bidirectional_conv_layers"] == 35


def test_neo_gate_near_init():
    R = B["neo"]["roles"]; assert len(R) == 3
    for r in R: assert abs(r["beta_at_bias"] - 0.5) < 0.03 and r["beta_plus_1sd"] - r["beta_at_bias"] < 0.08
    A = B["neo"]["anatomy"]; assert (A["loop_start"], A["loop_end"], A["loop_passes"], A["effective_layers"]) == (12, 36, 3, 96)
    x = [o for o in B["others"] if o["model"].startswith("XingChen")][0]; assert x["own_indexer_layers"][:3] == [0, 1, 5] and len(x["own_indexer_layers"]) == 13
