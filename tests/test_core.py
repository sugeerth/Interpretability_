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
