"""The core interface: stories, the study registry, agent traces, and the Ask agent (Python and in-browser)."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from prism.core import KINDS, BundleStore, Story, Study, get, load_traces, register, studies
from prism.core.ask import Index, ask
from prism.core.trace import from_agentmap

ROOT = Path(__file__).resolve().parents[1]
STORE = BundleStore()


def test_story_claim_takes_weakest_evidence_kind():
    s = Story(study="x", subject="m", question="q?", headline="h")
    a = s.add("an identity", "exact")
    b = s.add("a lens readout", "read")
    s.claim("both", a, b)
    s.claim("only exact", a)
    assert s.claims[0].kind == "read" and s.claims[1].kind == "exact" and s.kind == "exact"
    with pytest.raises(ValueError):
        s.claim("cites nothing real", "E9")
    with pytest.raises(ValueError):
        s.add("bad kind", "vibes")


def test_register_rejects_duplicates_and_bad_levels():
    studies()                                            # load the registry
    with pytest.raises(AssertionError):
        @register
        class Dup(Study):
            name, question, level, kind = "logit_lens", "q?", "model", "read"
    with pytest.raises(AssertionError):
        @register
        class Bad(Study):
            name, question, level, kind = "new_one", "q?", "planet", "read"


def test_every_study_tells_valid_stories_and_its_checks_hold():
    names = [s.name for s in studies()]
    assert len(names) == len(set(names)) >= 18
    for s in studies():
        rs = s.results(STORE)
        if s.name != "tool_geometry" or STORE.get("geometry_tools"):
            assert rs, f"{s.name}: no stored results"
        for r in rs:
            st = s.story(r)
            assert st.headline and st.claims, s.name
            ids = {e.id for e in st.evidence}
            for c in st.claims:
                assert set(c.evidence) <= ids and c.kind in KINDS
            for e in st.evidence:
                assert e.kind in KINDS
            for ch in s.checks(r):
                assert ch.ok, f"{s.name}: {ch.name} ({ch.detail})"


def _raw_runs():
    for f in ("agent_map", "agent_map_big"):
        for m in STORE.get(f)["models"]:
            for run in m["runs"]:
                yield m, run


def test_traces_match_the_stored_runs():
    ts = load_traces(STORE)
    raw = list(_raw_runs())
    assert len(ts) == len(raw)
    for t, (m, run) in zip(ts, raw):
        calls = [s for s in run["steps"] if s["kind"] == "call"]
        assert len(t.decisions) == len(calls)
        assert len([s for s in t.spans if s.kind == "execute_tool"]) == len(calls)
        assert t.score("task_correct") == run["correct"] and t.score("plan_correct") == run["plan_correct"]
        ids = {s.id for s in t.spans}
        assert all(s.parent in ids for s in t.spans if s.parent)
        for o in t.to_otel():
            op = o["attributes"]["gen_ai.operation.name"]
            assert o["name"].startswith(op)
            if op == "execute_tool":
                assert o["attributes"]["gen_ai.tool.name"] == o["name"].split(" ", 1)[1]


def test_agent_story_numbers_follow_from_the_raw_runs():
    by_model = {}
    for m, run in _raw_runs():
        by_model.setdefault(m["model"].split("/")[-1], []).append(run)
    for st in get("plan_vs_action").stories(STORE):
        runs = by_model[st.subject]
        assert st.evidence[0].value == sum(r["acted_correct"] for r in runs)
        assert st.evidence[1].value == sum(r["plan_correct"] for r in runs)
    for st in get("argument_provenance").stories(STORE):
        runs = by_model[st.subject]
        assert st.evidence[0].value == sum(len(s.get("arguments", [])) for r in runs for s in r["steps"])


def test_stored_story_and_trace_bundles_are_current(tmp_path):
    ix = Index(STORE)
    fresh = ix.export(tmp_path / "stories.json")
    stored = json.loads((ROOT / "web/bundles/stories.json").read_text())
    assert stored == json.loads(json.dumps(fresh)), "web/bundles/stories.json is stale: run  prism stories --export"
    traces = json.loads((ROOT / "web/bundles/traces.json").read_text())["traces"]
    assert [t["id"] for t in traces] == [t.id for t in load_traces(STORE)]


QUESTIONS = {
    "where do the agent's argument values come from?": "argument_provenance",
    "does the tuned lens beat the logit lens?": "tuned_lens",
    "is AtP a good shortcut?": "atp_star",
    "is calling a tool a single direction in the residual stream?": "tool_geometry",
    "does the agent know what to do but not do it?": None,       # several studies answer this; only parity is checked
    "at which layer does gemma know the answer is Paris?": "logit_lens",
    "how confident is the model when it picks the wrong tool?": "hesitancy",
    "what's new in the latest models?": "newest_models",
}


def test_ask_routes_questions_to_the_right_study():
    ix = Index(STORE)
    for q, want in QUESTIONS.items():
        a = ix.route(q)
        assert a.stories, q
        if want:
            assert a.studies[0][0] == want, (q, a.studies)
    assert ask("zzzz qqqq", index=ix).stories == []


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_browser_ask_routes_like_python(tmp_path):
    html = (ROOT / "web/agents.html").read_text()
    a, b = html.index("const FAMILY_WORDS"), html.index("function storyCard")
    js = html[a:b].replace("let STOP = new Set();", "")
    harness = tmp_path / "h.js"
    harness.write_text("const fs=require('fs');const ST=JSON.parse(fs.readFileSync(process.argv[2]));let STOP=new Set(ST.stop);\n" + js
                       + "\nconst qs=JSON.parse(process.argv[3]);console.log(JSON.stringify(qs.map(q=>{const r=route(q);return [r.studies.map(x=>x[0]),r.stories.map(s=>s.subject+'|'+s.headline)]})));")
    qs = list(QUESTIONS)
    out = json.loads(subprocess.run(["node", str(harness), str(ROOT / "web/bundles/stories.json"), json.dumps(qs)], capture_output=True, text=True, check=True).stdout)
    ix = Index(STORE)
    for q, (st, so) in zip(qs, out):
        p = ix.route(q)
        assert st == [n for n, _ in p.studies], q
        assert so == [s["subject"] + "|" + s["headline"] for s in p.stories], q


def test_dashboard_tile_counts_follow_from_the_stored_traces():
    """The six filter tiles on web/agents.html, recomputed here from the bundle the page reads."""
    from statistics import median

    traces = json.loads((ROOT / "web/bundles/traces.json").read_text())["traces"]
    n = dict(all=0, wrong=0, narrated=0, flip=0, late=0, carried=0, invented=0)
    right, wrong = [], []
    for t in traces:
        tools = t["spans"][0]["attributes"]["prism.tools"]
        ds = [s for s in t["spans"] if s["kind"] == "chat" and s.get("inside") and s["inside"].get("tool")]
        for i, s in enumerate(ds):
            ins, L = s["inside"], len(s["inside"]["shares"])
            ci = tools.index(ins["tool"])
            leaders = [r.index(max(r)) for r in ins["shares"]]
            others = [x for x in leaders if x != ci]
            rival = max((others.count(x) for x in set(others)), default=0)
            ok = t["metadata"]["expected"][i] == ins["tool"]
            args = ins["arguments"]
            n["all"] += 1
            n["wrong"] += not ok
            n["narrated"] += bool(ins["forced"])
            n["flip"] += any(ins["margin"] - w["effect"] < 0 for w in ins["why"])
            n["late"] += rival / L >= 0.5
            n["carried"] += any((a.get("source") or "").startswith("result") and a["value"] not in t["input"] for a in args)
            n["invented"] += any((a.get("source") or "").startswith("system") for a in args)
            (right if ok else wrong).append(ins["margin"])
    assert n == dict(all=72, wrong=7, narrated=12, flip=29, late=26, carried=20, invented=10)
    assert (len(right), round(median(right), 1), len(wrong), round(median(wrong), 1)) == (65, 16.2, 7, 1.7)


def test_models_dashboard_summary_follows_from_the_stored_stories():
    """The statline on the Models view of web/agents.html, recomputed from stories.json."""
    from statistics import median

    st = json.loads((ROOT / "web/bundles/stories.json").read_text())["stories"]
    by = lambda n: [s for s in st if s["study"] == n]  # noqa: E731
    ev = lambda s, i: next((e["value"] for e in s["evidence"] if e["id"] == i), None)  # noqa: E731
    depth = median(v for s in by("logit_lens") if (v := ev(s, "E2")) is not None)
    sign = [tuple(map(int, re.search(r"sign right for (\d+) of (\d+)", s["headline"]).groups())) for s in by("attribution_check")]
    tl = [re.search(r"at (\d+) of (\d+) layers", s["headline"]).groups() for s in by("tuned_lens")]
    atp = [tuple(map(int, re.search(r"after (\d+) checks, AtP\* after (\d+)", s["headline"]).groups())) for s in by("atp_star")]
    assert round(100 * depth) == 89
    assert (sum(a for a, _ in sign), sum(b for _, b in sign)) == (100, 110)
    assert (sum(a == b for a, b in tl), len(tl)) == (9, 11)
    assert (median(a for a, _ in atp), median(b for _, b in atp)) == (27.5, 23.5)
