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
