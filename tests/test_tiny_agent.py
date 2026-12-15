"""The tiny inbox agent: world, grader, model and the stored results."""
import json
import random
from pathlib import Path

import torch

from prism.tiny import world as W
from prism.tiny.model import PL, TinyGPT, decode, encode, pad_prompt

B = Path(__file__).resolve().parents[1] / "web/bundles/tiny_agent.json"


def test_world_is_reproducible_and_teacher_is_wrong_only_on_hard_emails():
    a, b = W.dataset(300, 5), W.dataset(300, 5)
    assert a == b
    for e in a:
        teacher_ok = W.grade_episode(e, e["teacher_subs"], {k: v for k, v in e["teacher"].items() if v})
        assert teacher_ok == (0.0 if e["hard"] else 1.0), e
        assert W.grade_episode(e, e["subs"], e["truth"]) == 1.0
        assert len(W.lead_prompt(e)) <= PL


def test_held_out_split_uses_unseen_names():
    for e in W.dataset(100, 3, "held"):
        assert e["who"].title() in W.HELD_NAMES


def test_grader_rejects_malformed_and_gives_partial_credit():
    assert W.grade_action("calendar", "add thu 15:00 maya", "add thu 15:00 maya") == 1.0
    assert W.grade_action("calendar", "add tue 15:00 maya", "add thu 15:00 maya") == 0.5 * 2 / 3
    assert W.grade_action("calendar", "add thursday 3pm maya", "add thu 15:00 maya") == 0.0
    assert W.grade_action("finance", "pay 240 acme", "pay 240 acme") == 1.0
    assert W.parse_lead(" calendar finance\n") == ["calendar", "finance"]


def test_tomorrow_resolves_from_the_date_line():
    rng = random.Random(0)
    for _ in range(400):
        e = W.make_email(rng)
        if "tomorrow" in e["text"] and "calendar" in e["subs"] and not e["hard"]:
            today = W.DAYS.index(e["today"])
            assert e["truth"]["calendar"].split()[1] == W.DAYS[(today + 1) % 7]


def test_kv_cache_matches_full_forward():
    torch.manual_seed(0)
    m = TinyGPT(n_layer=2, n_head=2, d=32).eval()
    p = "Date: Mon\nFrom: Ana\nPay $40.\n>lead:"
    out = m.generate([p], max_new=6)[0]
    ids = pad_prompt(p)
    with torch.no_grad():
        for ch in out[:6]:
            nxt = m(torch.tensor([ids]))[0, -1].argmax().item()
            assert decode([nxt]) == ch
            ids.append(nxt)
            if ch == "\n":
                break
    assert decode(encode("abc")) == "abc"


def test_stored_results_are_consistent():
    if not B.exists():
        return
    d = json.loads(B.read_text())
    f = d.get("final", {})
    for name, r in f.items():
        if name in ("examples",):
            continue
        for split in r.values():
            assert 0 <= split["episode"] <= 1
    if "teacher" in f:                                   # the teacher is wrong on every hard email, by construction
        assert all(v == 0 for k, v in f["teacher"]["test"]["by_kind"].items() if k != "plain")
        assert f["teacher"]["test"]["by_kind"]["plain"] == 1
    if "export" in d:
        for m in d["export"]["models"].values():
            assert abs(m["check"]["original"] - m["check"]["int8"]) <= 0.02
    if "rl" in d:
        assert all(0 <= r["useful_groups"] <= 1 for r in d["rl"]["curve"] if "useful_groups" in r)


def test_generated_names_fix_unseen_names():
    """v2 trains on generated names; the page claims unseen-name emails go from 13% (v1) to over 60% (v2)."""
    p1, p2 = B.with_name("tiny_agent_v1.json"), B.with_name("tiny_agent_v2cpu.json")
    if not (p1.exists() and p2.exists()):
        return
    v1, v2 = json.loads(p1.read_text())["final"], json.loads(p2.read_text())["final"]
    assert v1["rl"]["held"]["episode"] < 0.2
    assert v2["rl"]["held"]["episode"] > 0.6 and v2["sft"]["held"]["episode"] > 0.6
    assert v2["rl"]["test"]["episode"] < v2["sft"]["test"]["episode"]       # RL lowered v2's known-name score (stated on the page)


def test_xray_engine_matches_checked_engine():
    """The X-ray page's instrumented engine answers exactly like the checked one and splits logit gaps exactly."""
    import shutil
    import subprocess
    if not (shutil.which("node") and B.exists()):
        return
    r = subprocess.run(["node", str(B.parents[2] / "scripts/checks/check_xray_engine.js"), "2"], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr


def test_neuron_atlas_consistent():
    """The page's neuron claims: explanations scored on held-out emails, importance measured against random neurons."""
    p = B.with_name("tiny_neurons.json")
    if not p.exists():
        return
    d = json.loads(p.read_text())
    for name, m in d["models"].items():
        N, s = m["neurons"], m["summary"]
        assert len(N) == 2048 and {(x["l"], x["n"]) for x in N} == {(l, n) for l in range(4) for n in range(512)}
        assert all(-1 <= x["score"] <= 1 and x["fam"] in ("cur", "prev", "cur_where", "role_pos") and 1 <= len(x["set"]) <= 6 for x in N)
        assert abs(s["score_over_half"] - sum(x["score"] > 0.5 for x in N) / 2048) < 1e-3
        meas = [x for x in N if x["meas"] and not x["rand"]]; rand = [x for x in N if x["rand"]]
        assert len(meas) == s["n_measured"] == 128 and len(rand) == s["n_random"] == 32
        assert s["measured_any_exact_drop"] == sum(x["meas"][1] < 0 for x in meas)
        assert s["measured_any_exact_drop"] / len(meas) > 2 * s["measured_random_exact_drop"] / len(rand)   # top neurons matter more than random


def test_transcoder_features_consistent():
    """The page's feature claims: features scored like neurons, the rewritten model's accuracy, measured switch-offs."""
    p = B.with_name("tiny_features.json")
    if not p.exists():
        return
    d = json.loads(p.read_text()); s, F = d["summary"], d["features"]
    live = [x for x in F if x]
    assert len(F) == 4 * s["features_per_layer"] and len(live) == s["alive"]
    assert all(-1 <= x["score"] <= 1 and x["fam"] in ("cur", "prev", "cur_where", "role_pos") for x in live)
    assert abs(s["score_over_half"] - sum(x["score"] > 0.5 for x in live) / len(live)) < 1e-3
    n = json.loads(B.with_name("tiny_neurons.json").read_text())["models"][s["model"]]["summary"]
    assert s["neuron_score_over_half"] == n["score_over_half"]
    assert sum(s["hist"]["features"]) == len(live) and sum(s["hist"]["neurons"]) == 2048
    meas = [x for x in live if x["meas"] and not x["rand"]]; rand = [x for x in live if x["rand"]]
    assert len(meas) == s["n_measured"] and len(rand) == s["n_random"]
    assert s["measured_any_exact_drop"] == sum(x["meas"][1] < 0 for x in meas)
    assert 0 < s["replaced_all"]["exact"] <= 1 and all(0 <= v < 1 for v in s["fvu_B"])
    assert len(d["weights"]) == 4 and all(w["enc"]["shape"] == [s["features_per_layer"], 128] for w in d["weights"])


def test_circuit_check_stored():
    """The circuit's stated trust level: right direction, overstated size (web/bundles/tiny_circuit_check.json)."""
    p = B.with_name("tiny_circuit_check.json")
    if not p.exists():
        return
    d = json.loads(p.read_text())
    assert d["n"] >= 100 and d["same_sign"] / d["n"] > 0.9 and d["r_pred_meas"] > 0.5 and 0 < d["median_measured_over_predicted"] < 1


def test_attribution_check_stored():
    """Whole-run attribution: exact accounting; the norms' true gradient predicts real switch-offs better than frozen scales."""
    p = B.with_name("tiny_attribution_check.json")
    if not p.exists():
        return
    d = json.loads(p.read_text())
    assert d["switch_offs"] >= 300 and d["max_completeness_error"] < 1e-3 and d["max_frozen_vs_attribution_error"] < 1e-2
    t, f = d["true_norm_gradient"], d["frozen_scale"]
    assert t["r"] > f["r"] and t["mean_abs_error"] < f["mean_abs_error"] and f["median_real_over_pred"] < 0.5
    w = d["share_kept_when_one_part_unfrozen"]
    assert w["final"] < w["ln"] < w["mlp"] <= w["attn"]          # the final norm explains most of the shortfall, attention least


def test_word_deletion_stored():
    """Word deletion on held-out emails: the trace's top word matters more than a random word."""
    p = B.with_name("tiny_word_deletion.json")
    if not p.exists():
        return
    d = json.loads(p.read_text())
    assert d["emails"] == len(d["inputs"]) == 150 and 0 <= d["flip_rate_any_word"] <= d["flip_rate_top_traced_word"] <= 1
    assert d["mean_gap_drop_top_traced_word"] > d["mean_gap_drop_random_word"]
    assert sum(w["flips"] for w in d["flip_words"]) <= d["flips"]


def test_world_phrasing_switch_keeps_old_draws():
    """The phrasing switch must not change a single email drawn in the original mode."""
    import hashlib
    from prism.tiny import world as W
    old = W.PHRASES
    try:
        W.PHRASES = "old"
        a = json.dumps(W.dataset(300, 7, "train") + W.dataset(100, 1001, "test"))
        W.PHRASES = "new"
        b = json.dumps(W.dataset(300, 7, "train"))
    finally:
        W.PHRASES = old
    assert hashlib.md5(a.encode()).hexdigest() == hashlib.md5(json.dumps(W.dataset(300, 7, "train") + W.dataset(100, 1001, "test")).encode()).hexdigest()
    assert a[:len(b)] != b


def test_shortcut_fix_stored():
    """The fix: same recipe, only the wording differs; less reliance on "this", no cost on the original wording."""
    p = B.with_name("tiny_shortcut_fix.json")
    if not p.exists():
        return
    M = json.loads(p.read_text())["models"]
    o, m = M["trained_old"], M["trained_mix"]
    assert m["deletion"]["this"]["rate"] < o["deletion"]["this"]["rate"] < M["deployed_rl"]["deletion"]["this"]["rate"]
    assert m["test"]["episode"] >= o["test"]["episode"] - 0.01 and m["trap"]["episode"] > o["trap"]["episode"]
    if "held" in m:
        assert m["held"]["episode"] > o["held"]["episode"]
