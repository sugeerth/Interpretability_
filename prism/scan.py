"""One command, the whole examination: ``prism scan MODEL``.

Runs, in order, everything Prism can measure on a model and returns one report:

1. **self-check** - do heads, neurons and layers add up to the model's output? (stops here if not)
2. **health probe** - per-layer telemetry: idle units, overloaded units, redundant and critical layers
3. **sweep** on a prompt - prediction, attribution (graded), components, experts, circuit, neuron-to-prediction
4. **tool calls** - if the model has a chat template: every tool call as an equation, single and multi-step,
   with a diagnosis of each wrong call
5. **council** - if an API key is set: three LLM judges and a chair explain the sweep from its measurements

Each stage's failure is recorded and the scan carries on, so a partial report is still a report.
"""
from __future__ import annotations

import time

from .compat import PROMPT, check_model
from .workspace import Workspace


def scan(model: str, prompt: str | None = None, target: str | None = None, contrast: str | None = None, corrupt: str | None = None,
         ws: Workspace | None = None, tools: bool = True, council: bool = True, say=print) -> dict:
    ws = ws or Workspace(max_models=1)
    out, t0 = dict(kind="scan", model=model, stages=[]), time.time()

    def stage(name, fn):
        t = time.time()
        say(f"[{name}] ...")
        try:
            out[name] = fn()
            out["stages"].append(dict(name=name, ok=True, seconds=round(time.time() - t, 1)))
        except Exception as e:
            out["stages"].append(dict(name=name, ok=False, seconds=round(time.time() - t, 1), error=f"{type(e).__name__}: {str(e)[:200]}"))
            say(f"[{name}] failed: {type(e).__name__}: {str(e)[:200]}")
        return out.get(name)

    m = ws.model(model)
    chk = stage("self_check", lambda: check_model(model, model=m))
    if not chk or not chk["ok"]:
        say("self-check failed: per-component results would not add up on this model, so the scan stops here")
        return out
    from .health import health_scan
    stage("health", lambda: health_scan(m, self_check=False))
    if prompt is None:                                   # the model's own top two continuations of a neutral prompt
        prompt = PROMPT
        top = m.forward(m.encode(prompt)).logits[0, -1].topk(2).indices.tolist()
        target, contrast = m.tok.decode([top[0]]), m.tok.decode([top[1]])
    b = stage("sweep", lambda: ws.sweep(prompt, model, target, contrast, corrupt))
    if tools and getattr(m.tok, "chat_template", None):
        from .toolmap import tool_chains, tool_map
        stage("tool_calls", lambda: dict(tool_map(m), multi_step=tool_chains(m)))
    if council and b:
        from .judge import council as convene, provider_llm
        llm = provider_llm()
        if llm is not None:
            stage("council", lambda: convene(b, llm))
    out["seconds"] = round(time.time() - t0, 1)
    return out


def summary(s: dict) -> str:
    lines = [f"Scan of {s['model']} ({s.get('seconds', '?')} s)"]
    for st in s["stages"]:
        lines.append(f"  {'ok  ' if st['ok'] else 'FAIL'} {st['name']} ({st['seconds']} s)" + (f" - {st['error']}" if not st["ok"] else ""))
    if "health" in s:
        from .health import report
        lines += ["", report(s["health"])]
    if "sweep" in s:
        lines += [""] + [f"  {f['title']}: {f['text']}" for f in s["sweep"]["findings"]]
    if "tool_calls" in s:
        t = s["tool_calls"]
        lines += ["", f"  Tool calls: {t['n_correct']} of {t['n_calls']} right; {t['n_wrong']} wrong, of which {t['n_single_fix']} are repaired by switching off one part. "
                      f"Multi-step: {t['multi_step']['n_correct']} of {t['multi_step']['n_steps']} steps right."]
    if "council" in s:
        lines += ["", "  Council: " + s["council"]["verdict"]["explanation"]]
    return "\n".join(lines)
