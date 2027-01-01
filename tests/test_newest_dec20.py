"""The Dec 20 weight-forensics bundle: stored numbers agree with the stored script outputs, and the claims the
Newest view prints hold. Everything here is read from weights (no model is run)."""
import json, os, shutil, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = json.load(open(os.path.join(ROOT, "web/bundles/newest_dec20.json")))
U = B["uncensor"]


def test_uncensor_section_rebuilds_from_stored_outputs(tmp_path):
    src = os.path.join(ROOT, "web/bundles/newest_dec20.json"); dst = tmp_path / "b.json"; shutil.copy(src, dst)
    subprocess.run([sys.executable, "uncensor.py", "../out_dec20", str(dst)], cwd=os.path.join(ROOT, "scripts/newest/dec20"), check=True, capture_output=True)
    assert json.load(open(dst))["uncensor"] == U


def test_unbound_edits_the_heretic_plane_in_one_band_and_never_the_router():
    ub = U["unbound"]; L = ub["layers"]
    assert ub["band"] == [10, 28] and ub["router_changed"] == 0
    assert all(x["plane"] < 5 * ub["chance"] for x in L if not 10 <= x["layer"] <= 28)
    assert min(x["plane"] for x in L if 10 <= x["layer"] <= 28) > 50 * ub["chance"]
    assert round(ub["global_in_plane"][0], 2) == 0.47 and ub["global_in_plane"][0] > 100 * ub["chance"]
    assert any(" harmful" in v for v in ub["lens"].values())


def test_deepseek_cut_turns_with_depth_and_reaches_the_router():
    ds = U["deepseek"]; L = ds["layers"]
    assert [x["rel"] for x in L[:2]] == [0, 0] and all(x["rel"] > 0 for x in L[2:])
    assert all(x["bias"] == 0 for x in L) and all(x["router"] > 0 for x in L[2:])
    C = ds["cos"]; n = len(C)
    assert n == 38 and all(C[i][i] == 1.0 for i in range(n)) and all(C[i][j] == C[j][i] for i in range(n) for j in range(n))
    far = [C[i][j] for i in range(n) for j in range(n) if abs(i - j) >= 15]; near = [C[i][i + 1] for i in range(n - 1)]
    assert max(far) < 0.35 < sum(near) / len(near)
    assert sum(x["refusal_in_plane"] >= 0.8 for x in ds["router"]) == 26 and len(ds["router"]) == 38
    assert any(" unethical" in v for v in ds["lens"].values())


def test_kimi_cut_spares_router_and_experts_and_reads_as_refusal():
    km = U["kimi"]
    assert all(s["max_change"] == 0 and s["layers"] >= 9 for s in km["screen"])
    assert km["summary"]["routed_up"]["k50"] == 8 and km["summary"]["routed_up"]["k90"] == 18
    assert km["cross_summary"]["routed_up"]["far"] > 100 * km["chance"]
    assert len(km["layers"]) == 24 and all(any(p in x for p in ("attn_out", "shared_down", "routed_up")) for x in km["layers"])
    assert any(" refused" in v and " refusal" in v for v in km["lens"].values())


def test_earlier_dec20_cards():
    i4 = B["intellect4"]; assert i4["bias_unchanged"] == i4["bias_layers"] == 40
    T = B["abliteration"]["trials"]; assert sum(t["energy_top4"][0] + t["energy_top4"][1] > 0.999 for t in T) == 3 and len(T) == 6
