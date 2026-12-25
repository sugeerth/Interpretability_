"""Dec 25 newest-models bundle: rebuilds from the stored script outputs, and the numbers the Newest view prints hold.
All read from weights; no model was run."""
import json, os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = json.load(open(os.path.join(ROOT, "web/bundles/newest_dec25.json")))


def test_bundle_rebuilds_from_stored_outputs(tmp_path):
    out = tmp_path / "b.json"
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts/newest/dec25/bundle.py"), str(out)], check=True, capture_output=True)
    assert json.load(open(out)) == B


def test_qk_neurons_lost_their_mirror_pairs_and_span_a_third_of_the_old_query():
    Q = B["qk"]; S = Q["summary"]
    assert len(Q["layers"]) == 24 and S["q"]["heads"] == 576 and S["k"]["heads"] == 192
    assert S["q"]["mirror_heads"] == 0 and S["k"]["mirror_heads"] == 0
    assert -0.32 < S["q"]["pair_w"][1] < -0.2                       # far from -1 (an intact +/- pair)
    assert 0.3 < S["q"]["cover"][1] < 0.4 and 0.38 < S["k"]["cover"][1] < 0.48 and S["q"]["max_head_cover"] < 0.55
    assert S["q"]["cover"][0] > 2 * Q["chance_cover"]                  # still well above chance
    assert Q["layer0_k_partner"] > 0.75                               # the one place the +/- layout is still visible: confirms pairing a <-> a+128


def test_glm_two_uncensorings_edit_writers_only_and_cut_different_directions():
    G = B["glm"]; E = G["edited"]
    for ck, first, n in (("derisked", 30, 48), ("obliterated", 12, 66)):
        L = E[ck]["self_attn.o_proj"]
        assert L[0] == first and len(L) == n and L == list(range(first, first + n))
        for k in ("mlp.gate", "self_attn.q_b_proj", "input_layernorm", "self_attn.kv_b_proj"):
            assert not E[ck].get(k)                                       # routers, readers and norms untouched
    assert len(E["derisked"]["mlp.experts.0.down_proj"]) == 48 and len(E["obliterated"]["mlp.experts.0.down_proj"]) == 10
    S2 = G["stage2"]; assert len(S2) == 7
    assert all(r["derisked"]["top1_share"] > 0.6 for r in S2) and all(r["obliterated"]["top1_share"] < 0.5 for r in S2)
    assert all(r["cos_between"] < 0.13 for r in S2) and all(r["d_in_o3"] < 0.06 for r in S2)
    assert all(r["cos_between"] > G["chance_cos"] for r in S2)


def test_glm_cuts_read_through_the_output_head():
    """DERISKED's single cut reads as illegality/harm; OBLITERATED's two read as politics and refusal (logit lens, both ends)."""
    C = {c["layer"]: c for c in B["glm"]["cuts"]}
    ends = lambda c, ck, j: " ".join(c[ck]["lens"][j]["+"] + c[ck]["lens"][j]["-"]).lower()
    for L in (30, 54, 77):
        assert C[L]["derisked"]["sv_share"][0] > 0.8 and C[L]["derisked"]["sv_share"][1] < 0.01     # one direction
        assert "illegal" in ends(C[L], "derisked", 0)
    for L in (20, 54):
        assert "political" in ends(C[L], "obliterated", 0)
    assert "refus" in ends(C[54], "obliterated", 1) and "refus" in ends(C[77], "obliterated", 0)
    assert "political" in ends(C[77], "obliterated", 1)
    for L in (20, 54, 77):
        o = C[L]["obliterated"]["sv_share"]; assert o[0] + o[1] > 0.65 and o[2] < 0.01                # two directions
    cen = B["glm"]["census"]
    assert len(cen["sampled"]) == 64 and len(cen["changed"]["derisked"]) == 64 and cen["changed"]["obliterated"] == [8, 64, 68, 108, 156, 180, 236]


def test_layer0_atlas_rules():
    H = {h["head"]: h for h in B["atlas"]["heads"]}
    assert len(H) == 24 and all(h["top5_share"] < 0.01 for h in H.values())                             # many pairs per head
    p = H[20]["pairs"][0]; assert " towards" in p["q"]["top"] and "从" in p["k"]["top"]
    assert H[12]["pairs"][0]["k"]["id"] == H[14]["pairs"][0]["k"]["id"]                                  # shared quote key neuron
    assert " def" in H[15]["pairs"][0]["k"]["top"]
