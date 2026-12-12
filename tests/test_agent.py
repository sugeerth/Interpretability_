import json

from prism.agent.loop import Investigation, build_tools, investigate_offline
from prism.neuronpedia import Neuronpedia
from prism.workspace import Workspace, summarize


def ws_with(model, tmp_path):
    ws = Workspace(neuronpedia=Neuronpedia(cache_dir=str(tmp_path), offline=True))
    ws.register(model)
    return ws


def test_sweep_bundle_and_summary(model, tmp_path):
    ws = ws_with(model, tmp_path)
    b = ws.sweep("hello world", model="tiny", target="a", contrast="b", corrupt="jello world")
    for key in ("predictions", "logit_lens", "input_attribution", "dla", "attention", "patching", "head_patching", "verification", "findings"):
        assert key in b
    json.dumps(b)                                                # bundle must be plain JSON
    assert len(b["logit_lens"]["grid"]) == model.n_layers + 1
    assert summarize(b)[0]["title"] == "Prediction"
    bad = ws.sweep("hello world", model="tiny", corrupt="much longer corrupted prompt")
    assert "error" in bad["patching"]


def test_offline_investigation(model, tmp_path):
    steps = []
    res = investigate_offline("hello world", ws_with(model, tmp_path), "tiny", "a", "b", on_step=steps.append)
    assert res["mode"] == "offline" and res["report"] and steps[0]["tool"] == "sweep"


def test_agent_tools_execute(model, tmp_path):
    inv = Investigation(ws_with(model, tmp_path), "tiny")
    tools = {t.name: t for t in build_tools(inv)}
    assert set(tools) == {"sweep", "get_section", "intervene", "dose_response", "head_roles", "concept_direction", "lookup_feature",
                          "search_features", "blackbox_occlusion", "record_finding"}
    out = json.loads(tools["sweep"].call(dict(prompt="hello world", target="a", contrast="b")))
    assert out["tokens"][0] == "<bos>"
    res = json.loads(tools["intervene"].call(dict(kind="head", layer=1, index=0)))
    assert "metric_after" in res
    err = json.loads(tools["intervene"].call(dict(kind="feature", layer=1, index=0)))
    assert "error" in err                                         # no SAE registered for the tiny model: reported, not raised
    curve = json.loads(tools["dose_response"].call(dict(kind="head", layer=1, index=0, values=[0, 1, 2])))["curve"]
    assert len(curve) == 3
    assert "top" in json.loads(tools["head_roles"].call({}))
    con = json.loads(tools["concept_direction"].call(dict(positive=["abca", "bbba", "ccca"], negative=["abcz", "bbbz", "cccz"])))
    assert "layers" in con and "_direction" not in con
    tools["record_finding"].call(dict(claim="c", evidence="e", confidence="low"))
    assert inv.findings[0]["claim"] == "c" and [s["tool"] for s in inv.steps] == [
        "sweep", "intervene", "intervene", "dose_response", "head_roles", "concept_direction", "record_finding"]


def test_fleet_is_resumable(tmp_path, model, monkeypatch):
    """The fleet runner writes one report per model and reuses it on the next run."""
    from prism import scan as S
    from prism.workspace import Workspace
    calls = []

    def fake_model(self, name="gpt2"):
        calls.append(name)
        return model
    monkeypatch.setattr(Workspace, "model", fake_model)
    t = S.fleet(["tiny-a", "tiny-b"], str(tmp_path), say=lambda *_: None)
    assert len(t["models"]) == 2 and all(r["ok"] and len(r["bypass_profile"]) == 12 for r in t["models"])
    n = len(calls)
    S.fleet(["tiny-a", "tiny-b"], str(tmp_path), say=lambda *_: None)
    assert len(calls) == n and (tmp_path / "fleet.json").exists()


def test_analyst_agent_architecture(tmp_path, model):
    """Planner, tools, loop, gateway, memory, trace and evaluation gate, on a tiny model."""
    import json
    from prism.agent.analyst import Gateway, Memory, analyse
    from prism.workspace import Workspace
    ws = Workspace(); ws.register(model)
    mem = Memory(str(tmp_path / "memory.json"))
    out = analyse(model.name, "hello world", "a", "b", ws=ws, memory=mem, health=True)
    json.dumps(out, allow_nan=False)
    tools = [s["tool"] for s in out["trace"]]
    assert tools[0] == "self_check" and "sweep" in tools and "switch_off" in tools and tools[-1] == "health_probe"
    assert all(s["gateway"]["allowed"] for s in out["trace"]) and out["gate"]["total"] == len(out["findings"]) > 0
    assert all(f["status"] in ("confirmed", "weaker than predicted", "refuted") for f in out["findings"])
    assert out["memory"]["stored"] > 0 and out["memory"]["recalled"] == 0
    # second run recalls what the first one stored, and a tight budget is enforced by the gateway, not by the planner
    again = analyse(model.name, "hello world", "a", "b", ws=ws, memory=mem, gateway=Gateway(max_calls=3), health=False)
    assert again["memory"]["recalled"] == out["memory"]["stored"] and again["gateway"]["calls"] == 3
    assert again["trace"][-1]["gateway"]["allowed"] is False and "budget" in again["trace"][-1]["gateway"]["reason"]
    # an allow-list refusal is recorded and the run carries on
    lim = analyse(model.name, "hello world", "a", "b", ws=ws, gateway=Gateway(allow={"self_check", "recall", "sweep", "switch_off"}), health=True)
    assert any(r["tool"] == "health_probe" for r in lim["gateway"]["refused"]) and lim["findings"]


def test_mcp_server_speaks_the_protocol(model, monkeypatch):
    """initialize, tools/list and tools/call over the stdio transport, with a tool run on a tiny model."""
    import io
    import json
    from prism import mcp_server as S
    from prism.workspace import Workspace
    ws = Workspace(); ws.register(model)
    monkeypatch.setattr(S, "_ws", ws)
    msgs = [dict(jsonrpc="2.0", id=1, method="initialize", params=dict(protocolVersion="2025-06-18", capabilities={}, clientInfo=dict(name="test", version="0"))),
            dict(jsonrpc="2.0", method="notifications/initialized"),
            dict(jsonrpc="2.0", id=2, method="tools/list"),
            dict(jsonrpc="2.0", id=3, method="tools/call", params=dict(name="prism_check", arguments=dict(model=model.name))),
            dict(jsonrpc="2.0", id=4, method="tools/call", params=dict(name="prism_analyst", arguments=dict(model=model.name, prompt="hello world", target="a", contrast="b", max_calls=6))),
            dict(jsonrpc="2.0", id=5, method="tools/call", params=dict(name="no_such_tool", arguments={})),
            dict(jsonrpc="2.0", id=6, method="tools/call", params=dict(name="prism_sweep", arguments=dict(model="no-such-org/no-such-model", prompt="x")))]
    out = io.StringIO()
    S.serve(io.StringIO("\n".join(json.dumps(m) for m in msgs) + "\n"), out)
    replies = [json.loads(x) for x in out.getvalue().splitlines()]
    assert [r["id"] for r in replies] == [1, 2, 3, 4, 5, 6]                    # the notification gets no reply
    assert replies[0]["result"]["serverInfo"]["name"] == "prism" and "tools" in replies[0]["result"]["capabilities"]
    tools = {t["name"]: t for t in replies[1]["result"]["tools"]}
    assert {"prism_check", "prism_health", "prism_sweep", "prism_analyst", "prism_tool_calls", "prism_scan"} <= set(tools)
    assert tools["prism_sweep"]["inputSchema"]["required"] == ["model", "prompt"]
    chk = json.loads(replies[2]["result"]["content"][0]["text"])
    assert chk["ok"] and replies[2]["result"]["isError"] is False
    an = json.loads(replies[3]["result"]["content"][0]["text"])
    assert an["findings"] and an["steps"][0]["tool"] == "self_check"
    assert replies[4]["error"]["code"] == -32602
    assert replies[5]["result"]["isError"] is True                             # a failed measurement is readable, not a crash
