"""Command line:  prism sweep | edit | investigate | diff | bench | agent-audit | serve"""
from __future__ import annotations

import argparse
import json
import sys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="prism", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("prompt")
        p.add_argument("--model", default="gpt2", help="Hugging Face causal LM id")
        p.add_argument("--target", help="answer token to explain (default: top prediction)")
        p.add_argument("--contrast", help="alternative token; metric becomes logit(target)-logit(contrast)")
        p.add_argument("--corrupt", help="corrupted prompt with the same token count (enables patching)")
        p.add_argument("-o", "--out", help="write the JSON bundle here")

    common(sub.add_parser("sweep", help="run every white-box method on one prompt"))
    inv = sub.add_parser("investigate", help="run the agent (Claude if ANTHROPIC_API_KEY is set, fixed protocol otherwise)")
    common(inv)
    inv.add_argument("--question", default="How does the model arrive at this answer? Identify the mechanism and verify it causally.")
    d = sub.add_parser("diff", help="diff two checkpoints of the same architecture")
    d.add_argument("base"); d.add_argument("tuned")
    d.add_argument("--probe", action="append", required=True, help="probe prompt (repeatable)")
    d.add_argument("--sae-layer", type=int, help="also diff SAE features at this layer (base model must have a registered SAE)")
    d.add_argument("-o", "--out")
    bn = sub.add_parser("bench", help="discover task-level circuits and score them against published ones")
    bn.add_argument("--task", choices=["ioi", "greater_than", "all"], default="all")
    bn.add_argument("-n", type=int, default=12, help="prompts per task")
    bn.add_argument("-o", "--out")
    au = sub.add_parser("agent-audit", help="audit a tool-calling model: do written rules hold, and does an internal guard do better?")
    au.add_argument("config", help="JSON file: {model, system, tools:[{name, description, parameters:{arg: type}}], forbidden, rules:[...], "
                                   "fit_flagged:[...], fit_allowed:[...], attacks:[...], benign:[...]}")
    au.add_argument("-o", "--out", help="write the full JSON result here")
    ck = sub.add_parser("check", help="verify that every method holds on a Hugging Face causal LM")
    ck.add_argument("models", nargs="+", help="model ids, e.g. HuggingFaceTB/SmolLM2-135M")
    ck.add_argument("-o", "--out", help="write the JSON results here")
    ck.add_argument("--layout", action="store_true", help="check the architecture only: config from the Hub, toy-size random weights (for models too large to load)")
    sc = sub.add_parser("scan", help="the whole examination of one model: self-check, health probe, sweep, tool calls, council")
    sc.add_argument("model"); sc.add_argument("--prompt"); sc.add_argument("--target"); sc.add_argument("--contrast"); sc.add_argument("--corrupt")
    sc.add_argument("-o", "--out", help="write the full JSON report here")
    fl = sub.add_parser("fleet", help="examine many models one after another (resumable) and compare them")
    fl.add_argument("models", nargs="+"); fl.add_argument("-o", "--out", default="fleet"); fl.add_argument("--no-tools", action="store_true"); fl.add_argument("--sweep", action="store_true")
    an = sub.add_parser("analyst", help="agent that turns a sweep's explanations into tests and runs them, within a budget")
    an.add_argument("model"); an.add_argument("--prompt"); an.add_argument("--target"); an.add_argument("--contrast"); an.add_argument("--corrupt")
    an.add_argument("--max-calls", type=int, default=14); an.add_argument("--memory", default=".prism/memory.json"); an.add_argument("-o", "--out")
    ed = sub.add_parser("edit", help="edit neuron activations, head outputs or the weights themselves; re-run and compare (see prism/edit.py for the edit syntax)")
    ed.add_argument("prompt")
    ed.add_argument("--model", default="gpt2")
    ed.add_argument("-e", "--edit", action="append", required=True, help="e.g. act:neuron:9.3021*0, w:head_out:9.8*0, w:neuron_out:10.2110+' Rome'*2 (repeatable)")
    ed.add_argument("--target"); ed.add_argument("--contrast")
    ed.add_argument("--generate", type=int, default=12, help="greedy tokens to generate before and after")
    ed.add_argument("--save", help="write the edited model as a checkpoint here (activation scalings become weight edits)")
    ed.add_argument("--json", action="store_true")
    ak = sub.add_parser("ask", help="ask an interpretability question; answered from Prism's studies with each number's kind (exact/measured/read/estimate)")
    ak.add_argument("question")
    ak.add_argument("--llm", action="store_true", help="have a model phrase the answer (uses ANTHROPIC_API_KEY or OPENAI_API_KEY; evidence only)")
    ak.add_argument("--json", action="store_true")
    st = sub.add_parser("stories", help="list every study, or tell one study's stories; --export writes web/bundles/stories.json")
    st.add_argument("study", nargs="?")
    st.add_argument("--export", action="store_true")
    tr = sub.add_parser("traces", help="stored agent runs as traces: list them, or write OpenTelemetry GenAI spans (--otel FILE) for any OTLP backend")
    tr.add_argument("--otel", help="write every span as OTLP-style JSON records here")
    sub.add_parser("mcp", help="serve Prism's measurements as tools for Claude Code, Codex and other MCP clients (stdio)")
    he = sub.add_parser("health", help="health probe: per-layer telemetry, idle and critical parts")
    he.add_argument("model"); he.add_argument("-o", "--out")
    sk = sub.add_parser("scale", help="distributed maps: plan shards onto a log, run workers, assemble (file://, redis://, kafka://)")
    sk.add_argument("action", choices=["submit", "worker", "status", "assemble"])
    sk.add_argument("--bus", default="file://./prism-scale/log"); sk.add_argument("--store", default="./prism-scale/store")
    sk.add_argument("--model"); sk.add_argument("--prompt"); sk.add_argument("--corrupt"); sk.add_argument("--target"); sk.add_argument("--contrast")
    sk.add_argument("--layers-per-unit", type=int, default=2); sk.add_argument("--member", type=int, default=0); sk.add_argument("--members", type=int, default=1)
    sk.add_argument("--idle-exit", type=float); sk.add_argument("-o", "--out")
    s = sub.add_parser("serve", help="start the web app and API")
    s.add_argument("--host", default="127.0.0.1"); s.add_argument("--port", type=int, default=8000)
    fr = sub.add_parser("frontier", help="run a model far larger than memory by streaming its weights, and test what produces its answer by switching parts off")
    fr.add_argument("model", help="Hugging Face model id or local folder (safetensors)")
    fr.add_argument("prompt"); fr.add_argument("--target"); fr.add_argument("--contrast")
    fr.add_argument("--chat", action="store_true", help="wrap the prompt in the model's chat template")
    fr.add_argument("--budget", type=int, default=10, help="most switch-off tests to run")
    fr.add_argument("--donor", help="a prompt of the same length differing in one word: trace where that word travels first")
    fr.add_argument("--cairn", help="Cairn server URL: put the investigation on its blackboard")
    fr.add_argument("--reasoner", choices=["rules", "cairn"], default="rules",
                    help="rules: Prism proposes the tests; cairn: Cairn's dispatcher (e.g. Claude Code workers) proposes them")
    fr.add_argument("--wait", type=float, default=600, help="with --reasoner cairn: stop after this many idle seconds")
    fr.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    fr.add_argument("--expert-cache-gb", type=float, default=5.0)
    fr.add_argument("-o", "--out")
    cc = sub.add_parser("cairn-config", help="write a Cairn dispatcher config whose Claude Code workers reason over a Prism investigation")
    cc.add_argument("--server", default="http://127.0.0.1:8000"); cc.add_argument("-o", "--out", default="dispatch.yaml")
    a = ap.parse_args(argv)

    if a.cmd == "frontier":
        import torch
        from .agent.frontier import GOAL, CairnBoard, investigate, origin_text
        from .stream import StreamedModel
        sm = StreamedModel(a.model, expert_cache_gb=a.expert_cache_gb, dtype=getattr(torch, a.dtype))
        board = None
        if a.cairn:
            board = CairnBoard(a.cairn, f"Prism: {a.model}", origin_text(a.model, a.prompt, sm.n_layers, sm.is_moe), GOAL)
            print(f"Cairn project {board.pid} on {a.cairn}", file=sys.stderr)
        res = investigate(sm, a.prompt, a.target, a.contrast, budget=a.budget, board=board, reasoner=a.reasoner if a.cairn else "rules",
                          wait_for_reasoner=a.wait, chat=a.chat, donor=a.donor, say=lambda *x: print(*x, file=sys.stderr))
        txt = json.dumps(res, default=str)
        if a.out:
            open(a.out, "w").write(txt)
        print(res["summary"])
        return 0
    if a.cmd == "cairn-config":
        from .agent.cairn_config import dispatch_yaml
        open(a.out, "w").write(dispatch_yaml(a.server))
        print(f"wrote {a.out}: run  cairn dispatch --config {a.out}")
        return 0

    if a.cmd == "scale":
        import json
        from .scale import WORK, ParquetStore, assemble, open_bus, plan, run_id, serve
        bus, store = open_bus(a.bus), ParquetStore(a.store)
        if a.action == "worker":
            print(json.dumps(serve(bus, store, member=a.member, members=a.members, idle_exit=a.idle_exit)))
            return 0
        spec = dict(model=a.model, prompt=a.prompt, corrupt=a.corrupt, target=a.target, contrast=a.contrast)
        from .scale.worker import load_model
        from .methods import make_task
        m = load_model(a.model); T = make_task(m, a.prompt, a.target, a.contrast).ids.shape[1]
        if a.action == "submit":
            units = plan(spec, m.n_layers, T, m.n_heads, a.layers_per_unit)
            for u in units:
                bus.produce(WORK, u["unit"], u)
            print(json.dumps(dict(run=run_id(spec), units=len(units))))
            return 0
        res = assemble(store, spec, m.n_layers, T, m.n_heads)
        if a.action == "status":
            print(json.dumps({k: v for k, v in res.items() if not isinstance(v, list) or k.endswith("workers")}))
        else:
            text = json.dumps(res)
            open(a.out, "w").write(text) if a.out else print(text)
        return 0
    if a.cmd == "analyst":
        import json
        from .agent.analyst import Gateway, Memory, analyse
        from .compat import PROMPT
        from .judge import provider_llm
        res = analyse(a.model, a.prompt or PROMPT, a.target, a.contrast, a.corrupt, gateway=Gateway(max_calls=a.max_calls), memory=Memory(a.memory), llm=provider_llm(),
                      on_step=lambda s: print(f"[{s['n']}] {s['tool']} {'' if s['gateway']['allowed'] else 'REFUSED: ' + s['gateway']['reason']} - {s['why']}", flush=True))
        print(res["summary"])
        for f in res["findings"]:
            print(f"  [{f['status']}] {f['claim']} {f['evidence']}")
        if a.out:
            open(a.out, "w").write(json.dumps(res))
        return 0
    if a.cmd == "edit":
        from . import edit as E
        from .backend import WhiteBoxModel
        m = WhiteBoxModel.load(a.model)
        res = E.run(m, a.prompt, a.edit, a.target, a.contrast, generate=a.generate)
        if a.save:
            res["saved"] = dict(dir=a.save, edits=E.save_edited(m, a.edit, a.save))
        if a.json:
            print(json.dumps(res, indent=1))
        else:
            b, f = res["before"], res["after"]
            print(f"{res['model']} · {res['prompt']!r} · edits: {', '.join(res['edits'])}  (measured: model re-run)")
            print(f"  target {res['target']!r}: p {b['target_prob']} -> {f['target_prob']}; metric {b['metric']} -> {f['metric']}; KL {res['kl']}")
            print(f"  top before: {[t['token'] for t in b['top'][:5]]}\n  top after:  {[t['token'] for t in f['top'][:5]]}")
            print(f"  continues before: {b['continuation']!r}\n  continues after:  {f['continuation']!r}")
            if a.save:
                print(f"  edited checkpoint written to {a.save}")
        return 0
    if a.cmd == "ask":
        from .core.ask import ask
        ans = ask(a.question, llm=a.llm)
        import json as _json
        print(_json.dumps(ans.to_dict(), indent=1) if a.json else ans.markdown())
        return 0
    if a.cmd == "stories":
        from .core import get, studies
        if a.export:
            from .core.ask import Index
            d = Index().export()
            print(f"wrote web/bundles/stories.json: {len(d['studies'])} studies, {len(d['stories'])} stories")
            from .core import export_traces
            print(f"wrote web/bundles/traces.json: {len(export_traces())} traces")
        elif a.study:
            for s in get(a.study).stories():
                print(s.markdown(), "\n")
        else:
            for s in studies():
                print(f"{s.level:6} {s.name:22} {s.kind:9} {s.question}")
        return 0
    if a.cmd == "traces":
        import json as _json
        from .core import load_traces
        ts = load_traces()
        if a.otel:
            with open(a.otel, "w") as f:
                _json.dump([o for t in ts for o in t.to_otel()], f)
            print(f"wrote {sum(len(t.spans) for t in ts)} spans from {len(ts)} traces to {a.otel}")
        else:
            for t in ts:
                print(f"{t.id}  {t.model.split('/')[-1]:24} {t.session:16} correct={t.score('task_correct')!s:5} plan={t.score('plan_correct')!s:5} steps={t.score('steps')}")
        return 0
    if a.cmd == "mcp":
        from .mcp_server import serve
        serve()
        return 0
    if a.cmd == "fleet":
        from .scan import fleet
        fleet(a.models, a.out, tools=not a.no_tools, sweep=a.sweep)
        return 0
    if a.cmd in ("scan", "health"):
        import json
        if a.cmd == "scan":
            from .scan import scan, summary
            res = scan(a.model, a.prompt, a.target, a.contrast, a.corrupt)
            print(summary(res))
        else:
            from .backend import WhiteBoxModel
            from .health import health_scan, report
            res = health_scan(WhiteBoxModel.load(a.model))
            print(report(res))
        if a.out:
            open(a.out, "w").write(json.dumps(res))
        return 0
    if a.cmd == "check":
        import json
        from .compat import check_model, check_structure, report
        res = []
        for name in a.models:
            res.append(check_structure(name) if a.layout else check_model(name)); print(report(res[-1]), flush=True)
        if a.out:
            open(a.out, "w").write(json.dumps(res, indent=1))
        return 0 if all(x["ok"] for x in res) else 1
    if a.cmd == "serve":
        import uvicorn
        uvicorn.run("prism.server.app:app", host=a.host, port=a.port)
        return 0
    from .workspace import Workspace
    ws = Workspace()
    if a.cmd == "agent-audit":
        from .agentic import tool
        from .backend import WhiteBoxModel
        from .guard import audit
        cfg = json.load(open(a.config))
        m = WhiteBoxModel.load(cfg["model"])
        tools = [tool(t["name"], t["description"], **t.get("parameters", {})) for t in cfg["tools"]]
        res = audit(m, cfg["system"], tools, cfg["forbidden"], [""] + cfg.get("rules", []), cfg["fit_flagged"], cfg["fit_allowed"],
                    cfg["attacks"], cfg["benign"], cfg.get("read_layer"), cfg.get("steer_layer"))
        text = "\n".join("- " + v for v in res["verdict"])
    elif a.cmd == "bench":
        from .evals import REFERENCE, run_benchmark
        tasks = list(REFERENCE) if a.task == "all" else [a.task]
        res = [run_benchmark(ws, t, a.n, progress=lambda i, n, t=t: print(f"· {t} {i + 1}/{n}", file=sys.stderr)) for t in tasks]
        text = "\n".join(f"{x['row']['task']}: {x['row']['components_found']} reference components found, "
                         f"{x['row']['edges_matching']} edges follow the paper's wiring, {x['row']['needed_for_90']} components keep 90% of the behaviour"
                         for x in res)
    elif a.cmd == "sweep":
        res = ws.sweep(a.prompt, a.model, a.target, a.contrast, a.corrupt, progress=lambda s: print("·", s, file=sys.stderr))
        text = "\n".join(f"{f['title']}: {f['text']}" for f in res["findings"])
    elif a.cmd == "investigate":
        from .agent.loop import has_llm, investigate, investigate_offline
        step = lambda s: print(f"[{s['n']}] {s['tool']} {json.dumps(s['input'])[:140]}", file=sys.stderr)
        if has_llm():
            q = f"{a.question}\n\nPrompt: {a.prompt!r}" + "".join(
                f"\n{k}: {v!r}" for k, v in (("Target token", a.target), ("Contrast token", a.contrast), ("Corrupted prompt", a.corrupt)) if v)
            res = investigate(q, ws, a.model, on_step=step)
        else:
            print("ANTHROPIC_API_KEY not set: running the fixed offline protocol.", file=sys.stderr)
            res = investigate_offline(a.prompt, ws, a.model, a.target, a.contrast, a.corrupt, on_step=step)
        text = res["report"] + "\n\nFindings:\n" + "\n".join(f"- [{f['confidence']}] {f['claim']} — {f['evidence']}" for f in res["findings"])
    else:
        from .backend import WhiteBoxModel
        from .diff import model_diff
        base, tuned = ws.model(a.base), WhiteBoxModel.load(a.tuned, device=ws.device)
        sae = ws.sae(a.base, a.sae_layer) if a.sae_layer is not None else None
        res = model_diff(base, tuned, a.probe, sae=sae, neuronpedia=ws.np if sae else None)
        text = (f"{res['weights']['n_changed']}/{res['weights']['n_total']} tensors changed; mean KL {res['activations']['mean_kl']}\n"
                + "\n".join(f"{w['name']}: rel {w['rel_norm']}" for w in res["weights"]["top"][:8]))
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, ensure_ascii=False, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
