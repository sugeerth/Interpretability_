"""Prism as tools for coding agents: a Model Context Protocol server over stdio.

Claude Code, Codex and any other MCP client can then call Prism directly ("check whether this model's pieces add
up", "why does it pick this tool", "which layers are critical") and get compact JSON back.

    prism mcp                      # speaks JSON-RPC 2.0 over stdin/stdout, one message per line

Claude Code:  the repository's ``.mcp.json`` registers it; or ``claude mcp add prism -- prism mcp``
Codex:        add to ``~/.codex/config.toml``:   [mcp_servers.prism]  command = "prism"  args = ["mcp"]

The server is written against the protocol directly, with no extra dependency. Results are summaries sized for a
model's context; ``out`` on a tool writes the full JSON to a file instead.
"""
from __future__ import annotations

import json
import sys
import traceback

PROTOCOL = "2025-06-18"
_ws = None


def _workspace():
    global _ws
    if _ws is None:
        from .workspace import Workspace
        _ws = Workspace(max_models=1)
    return _ws


def _save(res: dict, out: str | None) -> dict:
    if out:
        with open(out, "w") as f:
            json.dump(res, f)
        return dict(saved_to=out)
    return {}


# ------------------------------------------------------------------------------------ tools
def t_check(model: str, layout_only: bool = False) -> dict:
    from .compat import check_model, check_structure
    r = check_structure(model) if layout_only else check_model(model, model=_workspace().model(model))
    return dict(model=model, ok=r["ok"], layout_only=layout_only, info=r.get("info"), error=r.get("error"), note=r.get("note"),
                checks=[dict(name=c["name"], ok=c["ok"], error=c["error"]) for c in r.get("checks", [])])


def t_health(model: str, out: str | None = None) -> dict:
    from .health import health_scan
    h = health_scan(_workspace().model(model))
    return dict(model=model, loss=h["loss"], units_never_active=h["dead_units"], of_units=h["total_units"], counts=h["counts"],
                findings=[dict(severity=f["severity"], layer=f["layer"], what=f["what"], meaning=f["meaning"], action=f["action"]) for f in h["flags"][:20]], **_save(h, out))


def t_sweep(model: str, prompt: str, target: str | None = None, contrast: str | None = None, corrupt: str | None = None, out: str | None = None) -> dict:
    b = _workspace().sweep(prompt, model, target or None, contrast or None, corrupt or None)
    return dict(model=model, prompt=prompt, findings=[dict(title=f["title"], text=f["text"]) for f in b["findings"]], seconds=b["timings"].get("total"), **_save(b, out))


def t_analyst(model: str, prompt: str, target: str | None = None, contrast: str | None = None, max_calls: int = 12, out: str | None = None) -> dict:
    from .agent.analyst import Gateway, analyse
    r = analyse(model, prompt, target or None, contrast or None, ws=_workspace(), gateway=Gateway(max_calls=max_calls))
    return dict(model=model, summary=r["summary"], findings=[dict(status=f["status"], claim=f["claim"], evidence=f["evidence"]) for f in r["findings"]],
                steps=[dict(n=s["n"], tool=s["tool"], why=s["why"], allowed=s["gateway"]["allowed"]) for s in r["trace"]], **_save(r, out))


def t_tool_calls(model: str, out: str | None = None) -> dict:
    from .toolmap import tool_chains, tool_map
    m = _workspace().model(model)
    t = dict(tool_map(m), multi_step=tool_chains(m))
    wrong = [c for c in t["calls"] if c["diagnosis"]] + [s for ch in t["multi_step"]["chains"] for s in ch["steps"] if s["diagnosis"]]
    return dict(model=model, right=t["n_correct"], of=t["n_calls"], multi_step_right=t["multi_step"]["n_correct"], multi_step_of=t["multi_step"]["n_steps"],
                equations_exact=t["all_exact"], choice_readable_at_depth=t["mean_readable_depth"],
                wrong_calls=[dict(request=c["user"][:160], chose=c["chosen"], expected=c["expected"], single_part_that_repairs_it=c["diagnosis"]["single_fix"],
                                  pushed_by=[p["name"] for p in c["diagnosis"]["culprits"][:3]]) for c in wrong], **_save(t, out))


def t_experts(model: str, prompt: str, target: str | None = None, contrast: str | None = None, out: str | None = None) -> dict:
    from . import methods as M
    from .moe import expert_profiles, moe_analysis
    m = _workspace().model(model)
    if not m.is_moe:
        return dict(model=model, mixture_of_experts=False, note="This model has no expert layers Prism reads unit by unit" + (" (its feed-forward layers are read through output coordinates)." if m.coarse_mlp else "."))
    task = M.make_task(m, prompt, target or None, contrast or None)
    a = moe_analysis(m, task)
    cells = sorted(((v, l, e) for l, row in enumerate(a["effect"]) for e, v in enumerate(row)), key=lambda x: -abs(x[0]))[:6]
    prof = expert_profiles(m, sorted({l for _, l, _ in cells}))
    by = {(lay["layer"], x["expert"]): x for lay in prof["layers"] for x in lay["experts"]}
    res = dict(model=model, mixture_of_experts=True, experts_per_layer=a["n_experts"], used_per_token=a["top_k"], rebuild_error=a["reconstruction_error"],
               top_experts=[dict(layer=l, expert=e, writes=round(v, 3), receives_share_of_ordinary_tokens=by[(l, e)]["share"],
                                 top_tokens=[t["token"] for t in by[(l, e)]["tokens"][:6]], over_represented=[o["kind"] for o in by[(l, e)]["over"]]) for v, l, e in cells],
               removal_checks=[dict(layer=v["layer"], expert=v["expert"], predicted=v["predicted"], measured=v["measured"]) for v in a["verification"]])
    return dict(res, **_save(dict(analysis=a, profiles=prof), out))


def t_scan(model: str, prompt: str | None = None, out: str | None = None) -> dict:
    from .scan import scan, summary
    r = scan(model, prompt, ws=_workspace(), say=lambda *_: None)
    return dict(model=model, stages=r["stages"], report=summary(r), **_save(r, out))


def t_frontier(model: str, prompt: str, target: str | None = None, contrast: str | None = None, budget: int = 8, chat: bool = False, donor: str | None = None, out: str | None = None) -> dict:
    import torch
    from .agent.frontier import investigate
    from .stream import StreamedModel
    sm = StreamedModel(model, dtype=torch.bfloat16, say=lambda *_: None)
    r = investigate(sm, prompt, target or None, contrast or None, budget=budget, chat=chat, donor=donor or None, say=lambda *_: None)
    b = r["baseline"]
    return dict(model=model, card=r["card"], next_token=b["top"][:3], target=b["target"], contrast=b["contrast"], gap=b["gap"],
                split_error=b["split_error"], answer_leads_from_layer=b["readable_from"],
                tests=[dict(parts=t["parts"], credited_change=t["predicted"], measured_change=t["measured"], verdict=t["verdict"]) for t in r["tests"]],
                summary=r["summary"], fetched_gb=r["fetched_gb"], seconds=r["seconds"],
                **({"trace": next((f["text"] for f in r["board"]["facts"] if "Traced against" in f["text"]), None)} if donor else {}),
                **({"head_paths": [dict(heads=t["heads"], attention_to_changed_word=t["att_city"], credited_share=t["predicted"], measured_share=t["measured"], verdict=t["verdict"])
                                   for t in r["head_paths"]["tests"]]} if r.get("head_paths", {}).get("tests") else {}), **_save(r, out))


def t_edit(model: str, prompt: str, edits: list, target: str | None = None, contrast: str | None = None, out: str | None = None) -> dict:
    from . import edit as E
    r = E.run(_workspace().model(model), prompt, edits, target or None, contrast or None)
    return dict(model=model, edits=r["edits"], target=r["target"], kl=r["kl"], kind=r["kind"],
                before={k: r["before"][k] for k in ("target_prob", "metric", "continuation")} | dict(top=[t["token"] for t in r["before"]["top"][:5]]),
                after={k: r["after"][k] for k in ("target_prob", "metric", "continuation")} | dict(top=[t["token"] for t in r["after"]["top"][:5]]), **_save(r, out))


def t_ask(question: str, out: str | None = None) -> dict:
    from .core.ask import ask
    a = ask(question)
    return dict(question=question, studies=a.studies,
                stories=[dict(study=s["study"], subject=s["subject"], headline=s["headline"], kind=s["kind"],
                              claims=[dict(text=c["text"], kind=c["kind"], evidence=c["evidence"]) for c in s["claims"]],
                              evidence=[dict(id=e["id"], kind=e["kind"], text=e["text"]) for e in s["evidence"]], caveats=s["caveats"]) for s in a.stories],
                **_save(a.to_dict(), out))


S = lambda **props: {"type": "object", "properties": props, "required": [k for k, v in props.items() if not v.pop("optional", False)], "additionalProperties": False}
MODEL = {"type": "string", "description": "Hugging Face model id, e.g. Qwen/Qwen3.5-0.8B"}
OUT = {"type": "string", "description": "Optional path: write the full JSON result here instead of returning only the summary", "optional": True}
TOOLS = {
    "prism_check": (t_check, "Verify that a model's heads, units and layers add up to its own output, so attributions on it can be trusted. Run this before any other Prism tool on a new model. With layout_only=true, checks the architecture from the config with toy random weights (for models too large to load); a repository's own code is never run.",
                    S(model=dict(MODEL), layout_only={"type": "boolean", "optional": True})),
    "prism_health": (t_health, "Health probe: per-layer telemetry for a model, with flagged findings (idle units, critical layers, nearly redundant layers), what each means and what to do. Takes minutes on a 1B model.", S(model=dict(MODEL), out=dict(OUT))),
    "prism_sweep": (t_sweep, "Explain one prediction: which input tokens matter (graded attribution), which heads, experts and units write the answer (exact sum), and causal checks. The target is the answer token to explain; default is the model's top prediction.",
                    S(model=dict(MODEL), prompt={"type": "string"}, target={"type": "string", "optional": True}, contrast={"type": "string", "optional": True}, corrupt={"type": "string", "optional": True}, out=dict(OUT))),
    "prism_analyst": (t_analyst, "Agentic analysis: turns each explanation from a sweep into a switch-it-off test, runs it within a budget, and labels every claim confirmed, weaker than predicted, or refuted.",
                      S(model=dict(MODEL), prompt={"type": "string"}, target={"type": "string", "optional": True}, contrast={"type": "string", "optional": True}, max_calls={"type": "integer", "optional": True}, out=dict(OUT))),
    "prism_tool_calls": (t_tool_calls, "For a chat model: put standard tool-choice requests to it (single and multi-step), write each call as an exact sum over the model's parts, and for every wrong call say which parts pushed it and whether switching one off repairs it.",
                         S(model=dict(MODEL), out=dict(OUT))),
    "prism_experts": (t_experts, "Mixture-of-experts models: which experts the deciding token is routed to, each expert's exact share of the answer, what kinds of tokens each top expert usually receives, and whether removing an expert changes the answer as predicted.",
                      S(model=dict(MODEL), prompt={"type": "string"}, target={"type": "string", "optional": True}, contrast={"type": "string", "optional": True}, out=dict(OUT))),
    "prism_frontier": (t_frontier, "Run a model far larger than memory (e.g. openai/gpt-oss-120b) on the CPU by streaming its weights layer by layer, fetching only the experts the prompt is routed to; split the answer's logit gap exactly over attention, feed-forward blocks and experts; then switch the largest parts off at the answer position and label each credited share confirmed, weaker than predicted, or refuted. Slow: minutes to an hour depending on model size and bandwidth.",
                       S(model=dict(MODEL), prompt={"type": "string"}, target={"type": "string", "optional": True}, contrast={"type": "string", "optional": True},
                         budget={"type": "integer", "optional": True}, chat={"type": "boolean", "optional": True},
                         donor={"type": "string", "optional": True, "description": "Optional: the same prompt with one word changed (same token count). The agent first traces where that word's information travels to the answer, then swaps the heads that carry it for the donor's."}, out=dict(OUT))),
    "prism_edit": (t_edit, "Edit the model and re-run: scale or set a neuron's activation, scale a head's output, or edit the weights themselves (scale a neuron's output or input weights, a head's out-projection, or add / remove a token's direction in what a neuron writes). Returns the top tokens, target probability, metric and a greedy continuation before and after (measured). Syntax: act:neuron:L.I*s | act:neuron:L.I=v | act:head:L.H*s | w:neuron_out:L.I*s | w:neuron_in:L.I*s | w:head_out:L.H*s | w:neuron_out:L.I+TOKEN*a | w:neuron_out:L.I-TOKEN.",
                   S(model=dict(MODEL), prompt={"type": "string"}, edits={"type": "array", "items": {"type": "string"}}, target={"type": "string", "optional": True}, contrast={"type": "string", "optional": True}, out=dict(OUT))),
    "prism_ask": (t_ask, "Answer an interpretability question about models or agents from Prism's stored studies (no model is loaded): where answers form, which parts carry them, why an agent chose a tool, where its arguments came from, the geometry of tool decisions, how good the shortcuts are. Every number comes labelled exact, measured, read or estimate.",
                  S(question={"type": "string"}, out=dict(OUT))),
    "prism_scan": (t_scan, "Everything on one model in one call: self-check, health probe, sweep, and tool calls if it is a chat model. Slow (about ten minutes on a 1B model on CPU).", S(model=dict(MODEL), prompt={"type": "string", "optional": True}, out=dict(OUT))),
}


def handle(msg: dict) -> dict | None:
    mid, method, params = msg.get("id"), msg.get("method"), msg.get("params") or {}
    ok = lambda result: dict(jsonrpc="2.0", id=mid, result=result)
    if method == "initialize":
        return ok(dict(protocolVersion=params.get("protocolVersion") or PROTOCOL, capabilities=dict(tools={}),
                       serverInfo=dict(name="prism", version="1.0"),
                       instructions="Interpretability measurements for open-weights language models. Call prism_check on a model first; results from other tools are only meaningful if it passes."))
    if method == "ping":
        return ok({})
    if method == "tools/list":
        return ok(dict(tools=[dict(name=n, description=d, inputSchema=s) for n, (_, d, s) in TOOLS.items()]))
    if method == "tools/call":
        name, args = params.get("name"), params.get("arguments") or {}
        if name not in TOOLS:
            return dict(jsonrpc="2.0", id=mid, error=dict(code=-32602, message=f"unknown tool {name!r}"))
        try:
            res = TOOLS[name][0](**args)
            return ok(dict(content=[dict(type="text", text=json.dumps(res, ensure_ascii=False))], isError=False))
        except Exception as e:                   # a failed measurement is a result the agent can read, not a protocol error
            return ok(dict(content=[dict(type="text", text=f"{type(e).__name__}: {str(e)[:500]}")], isError=True))
    if mid is None:                              # notifications (e.g. notifications/initialized) get no reply
        return None
    return dict(jsonrpc="2.0", id=mid, error=dict(code=-32601, message=f"method not found: {method}"))


def serve(stdin=None, stdout=None) -> None:
    stdin, stdout = stdin or sys.stdin, stdout or sys.stdout
    real_out, sys.stdout = sys.stdout, sys.stderr      # nothing but protocol messages may reach stdout
    try:
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                reply = handle(json.loads(line))
            except Exception:
                traceback.print_exc(file=sys.stderr)
                reply = dict(jsonrpc="2.0", id=None, error=dict(code=-32700, message="parse error"))
            if reply is not None:
                stdout.write(json.dumps(reply) + "\n")
                stdout.flush()
    finally:
        sys.stdout = real_out
