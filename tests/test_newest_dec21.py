"""Dec 21 newest-models bundle: rebuilds from the stored script outputs, and the numbers the Newest view prints hold.
All read from weights; no model was run."""
import json, os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = json.load(open(os.path.join(ROOT, "web/bundles/newest_dec21.json")))


def test_bundle_rebuilds_from_stored_outputs(tmp_path):
    out = tmp_path / "b.json"
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts/newest/dec21/bundle.py"), str(out)], check=True, capture_output=True)
    assert json.load(open(out)) == B


def test_nemochonk_anatomy_and_the_hidden_work_stream():
    nano, flash = B["nemochonk"]["models"]
    assert (nano["blocks"], nano["gated_delta"], nano["sparse_attention"], nano["moe"], nano["dense"]) == (72, 32, 8, 28, 4)
    assert (nano["experts"], nano["top_k"], nano["expert_latent"], nano["streams"]) == (512, 10, 768, 3) and flash["blocks"] == 92
    for k, (n, of) in {"nano": (28, 33), "flash": (35, 43)}.items():
        R = B["nemochonk"]["roles"][k]; w = R["work_stream"]
        assert (R["first_half_dominant_read"][w], R["n_first_half"]) == (n, of)
        assert R["readout_logit"][w] == min(R["readout_logit"]) and R["readout_rank_of_work"] == 0


def test_pack_of_pups_edits_exactly_22_matrices_outside_the_refusal_plane():
    P = B["pups"]
    assert P["n_edited"] == 22 and P["edited"] == [16, 17, 18] + list(range(20, 39))
    assert P["unchanged_ratio"][1] < 1.03 and all(r["rel"] > 1.8 * r["floor_rel"] for r in P["layers"] if r["layer"] in P["edited"])
    assert P["edited_plane"][1] < 5 * P["floor_plane"][1] and P["edited_plane"][1] < P["unbound_plane_max"] / 50


def test_wrobel_merge_schedule_matches_its_card():
    for s in B["wrobel"]["schedule"]:
        assert abs(s["lo"] - s["stated"]) < 0.002 and abs(s["hi"] - s["stated"]) < 0.002
    assert B["wrobel"]["resid"][2] < 0.004


def test_nemochonk_flow_map():
    """The wiring-map flow model is stored, internally consistent and summarised in the bundle."""
    import json, math
    d = json.load(open(os.path.join(ROOT, "web/bundles/newest_dec21.json")))
    for k, nb, nw, half in (("nano", 100, 72, 4), ("flash", 128, 92, 9)):
        F = d["flow"][k]; B = F["blocks"]; S = F["summary"]
        assert len(B) == nb and sum(1 for b in B if b["write"]) == nw
        assert abs(sum(F["readout"]) - 1) < 1e-3 and S["out"] == max(range(3), key=lambda s: F["readout"][s])
        for b in B:
            if b["read"]: assert abs(sum(b["read"]) - 1) < 2e-3
            if b["write"]: assert all(0 <= x <= 1 for x in b["write"]) and all(0.9 <= r <= 1 for r in b["ret"])
        r0 = S["top_relays"][0]; b = B[r0["i"]]
        assert math.isclose(r0["relay"], b["read"][S["work"]] * b["write"][S["out"]] * b["survive"][S["out"]], abs_tol=2e-3)
        assert S["relay_half_blocks"] == half
    assert d["flow"]["nano"]["summary"]["top_relays"][0]["layer"] == 64
    assert d["flow"]["flash"]["summary"]["top_relays"][0]["layer"] == 83
    assert d["census"][0]["streams"] == "3"
