"""The analyst: Prism's measurements driven by an agent architecture rather than a fixed script.

The pieces follow the usual agent blueprint, each kept as small as it can be:

* **Model / planner** - decides the next step from the current state. A rule planner ships and needs no API
  key; an LLM planner can replace it (``llm=`` from ``prism.judge.provider_llm``) and may only choose among the
  actions the rule planner proposes.
* **Tools** - Prism's own functions (self-check, sweep, switch a head / unit / expert off, health probe), each
  declared with what it costs and whether it changes the model during the call.
* **Loop** - plan, ask the gateway, act, observe, repeat until nothing is left to test or the budget is spent.
* **Gateway** - the rules live in code, not in a prompt: a budget of calls and seconds, an allow-list, and argument
  checks. Every verdict is recorded, refusals included.
* **Memory** - findings are kept per model in a small JSON file and recalled at the start of the next run.
* **Trace** - one record per step: what was planned and why, what the gateway said, how long it took, what came back.
* **Evaluation gate** - a finding counts only if an intervention confirmed it. The report says how many did.

The analyst does not explain by narration. It turns each candidate explanation from a sweep into a test
("if head 22.9 really writes the answer, switching it off must lower the score"), runs the test, and labels the
claim confirmed, weaker than predicted, or refuted.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Optional

from .. import methods as M
from ..compat import check_model
from ..workspace import Workspace

BLUEPRINT = [("planner", "decides the next test from what is known so far"), ("tools", "Prism's measurements, each with a cost"),
             ("loop", "plan, check, act, observe, repeat"), ("gateway", "budget and allow-list enforced in code"),
             ("memory", "findings recalled from earlier runs on the same model"), ("trace", "one record per step"),
             ("evaluation gate", "a claim counts only if an intervention confirmed it")]


class Gateway:
    """Policy in code. ``check`` returns (allowed, reason) and records the verdict."""

    def __init__(self, max_calls: int = 14, max_seconds: float = 900.0, allow: Optional[set] = None):
        self.max_calls, self.max_seconds, self.allow = max_calls, max_seconds, allow
        self.calls, self.refused, self.t0 = 0, [], time.time()

    def check(self, tool: str, args: dict, cost: str) -> tuple:
        why = None
        if self.allow is not None and tool not in self.allow:
            why = f"{tool} is not on the allow-list"
        elif self.calls >= self.max_calls:
            why = f"budget of {self.max_calls} tool calls is spent"
        elif time.time() - self.t0 > self.max_seconds and cost != "cheap":
            why = f"time budget of {self.max_seconds:.0f} s is spent; only cheap tools remain allowed"
        elif any(isinstance(v, int) and v < 0 for k, v in args.items() if k in ("layer", "index", "expert")):
            why = "negative layer or index"
        if why:
            self.refused.append(dict(tool=tool, args=args, reason=why))
            return False, why
        self.calls += 1
        return True, "within budget"


class Memory:
    def __init__(self, path: Optional[str] = None):
        self.path = Path(path) if path else None

    def _all(self) -> dict:
        if self.path and self.path.exists():
            try:
                return json.loads(self.path.read_text())
            except Exception:
                return {}
        return {}

    def recall(self, model: str) -> list:
        return self._all().get(model, [])

    def remember(self, model: str, findings: list) -> int:
        if not self.path:
            return 0
        d = self._all()
        known = {f["claim"] for f in d.get(model, [])}
        new = [dict(claim=f["claim"], status=f["status"], when=time.strftime("%Y-%m-%d")) for f in findings if f["claim"] not in known]
        d[model] = d.get(model, []) + new
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(d, indent=1))
        return len(new)


def _verdict(predicted: float, measured: float) -> str:
    if predicted * measured <= 0:
        return "refuted"
    return "confirmed" if abs(measured) >= 0.5 * abs(predicted) else "weaker than predicted"


def analyse(model: str, prompt: Optional[str] = None, target: Optional[str] = None, contrast: Optional[str] = None, corrupt: Optional[str] = None,
            ws: Optional[Workspace] = None, bundle: Optional[dict] = None, gateway: Optional[Gateway] = None, memory: Optional[Memory] = None,
            llm: Optional[Callable[[str], str]] = None, health: bool = True, on_step=None, depth: int = 1) -> dict:
    """``depth`` sets how many parts are tested: depth 1 tests the 3 strongest heads, 2 units and 1 feed-forward layer;
    depth 2 tests 4 heads, 3 units and 2 layers."""
    ws = ws or Workspace(max_models=1)
    gw, mem = gateway or Gateway(), memory or Memory()
    m = ws.model(model)
    state = dict(bundle=bundle, checked=None, task=None, tested=set(), health=None, recalled=None)
    trace, findings = [], []

    # ------------------------------------------------------------------ tools
    def t_self_check():
        res = check_model(model, model=m)
        state["checked"] = res["ok"]
        return dict(ok=res["ok"], passed=sum(c["ok"] for c in res["checks"]), of=len(res["checks"]))

    def t_recall():
        state["recalled"] = mem.recall(model)
        return dict(findings_from_earlier_runs=len(state["recalled"]), claims=[f["claim"] for f in state["recalled"]][:5])

    def t_sweep():
        if state["bundle"] is None:
            state["bundle"] = ws.sweep(prompt, model, target, contrast, corrupt)
        b = state["bundle"]
        rq = b.get("request") or dict(prompt=b["prompt"], target=target, contrast=contrast)
        state["task"] = M.make_task(m, rq["prompt"], rq.get("target"), rq.get("contrast"))
        p = b["predictions"]
        return dict(predicts=p["top"][0]["token"] if p.get("top") else None, metric=p["metric"], stages=len(b.get("timings", {})), reused_stored_sweep=bundle is not None)

    def t_switch_off(kind: str, layer: int, index: int, predicted: float, label: str):
        if kind == "layer":                       # a whole feed-forward (or expert) layer, at the position that writes the answer
            from ..backend import Hook

            def zero_last(t):
                t = t.clone(); t[:, -1] = 0; return t
            hook = Hook("mlp_out", layer, zero_last)
        elif kind == "head":
            hook = M.head_hook(m, layer, index, 0.0)
        elif kind == "unit":
            hook = M.neuron_hook(layer, index, 0.0, pos=state["task"].ids.shape[1] - 1)
        else:
            from ..moe import expert_hook
            hook = expert_hook(layer, index)
        task = state["task"]                      # measured directly so that answers made of several tokens work too
        base, new = m.forward(task.ids).logits, m.forward(task.ids, hooks=[hook]).logits
        tg = list(task.targets)
        res = dict(metric_before=float(task.metric(base)), metric_after=float(task.metric(new)),
                   target_prob_before=round(float(base[0, -1].softmax(-1)[tg].sum()), 4), target_prob_after=round(float(new[0, -1].softmax(-1)[tg].sum()), 4))
        measured = res["metric_after"] - res["metric_before"]
        v = _verdict(predicted, measured)
        findings.append(dict(claim=f"{label} {'supports' if predicted < 0 else 'works against'} the answer.",
                             evidence=f"Switching it off was predicted to change the answer score by {predicted:+.2f}; measured {measured:+.2f}. "
                                      f"The answer's probability went from {res['target_prob_before']:.2f} to {res['target_prob_after']:.2f}.",
                             status=v, step=len(trace) + 1, kind=kind))
        return dict(predicted=round(predicted, 3), measured=round(measured, 3), verdict=v, p_before=res["target_prob_before"], p_after=res["target_prob_after"])

    def t_health():
        from ..health import health_scan
        h = health_scan(m, self_check=False)
        state["health"] = h
        crit = [f for f in h["flags"] if f["severity"] == "warn" and "switching this layer off" in f["what"]]
        for f in crit[:2]:
            findings.append(dict(claim=f"Layer {f['layer']} is a single point of failure for this model.", evidence=f["what"].capitalize() + ", measured on the probe corpus.",
                                 status="confirmed", step=len(trace) + 1, kind="layer"))
        return dict(loss=h["loss"], warnings=h["counts"]["warn"], notes=h["counts"]["note"], critical_layers=[f["layer"] for f in crit])

    # a head's switch-off acts on every position, a unit's or layer's only on the last: both are stated in the claim
    TOOLS = dict(self_check=(t_self_check, "cheap"), recall=(t_recall, "cheap"), sweep=(t_sweep, "expensive"), switch_off=(t_switch_off, "cheap"), health_probe=(t_health, "moderate"))

    # ---------------------------------------------------------------- planner
    def proposals() -> list:
        """Every action worth taking now, best first, each with the reason for it."""
        out = []
        if state["checked"] is None:
            return [dict(tool="self_check", args={}, why="Nothing can be trusted until the pieces are known to add up on this model.")]
        if not state["checked"]:
            return []
        if state["recalled"] is None:
            out.append(dict(tool="recall", args={}, why="See what earlier runs on this model already established."))
        if state["task"] is None:
            return out + [dict(tool="sweep", args={}, why="Get candidate explanations: which parts write the answer, according to the exact sum.")]
        b = state["bundle"]
        d = b["dla"]
        cands = []
        heads = sorted(((v, l, h) for l, row in enumerate(d["heads"]) for h, v in enumerate(row)), key=lambda x: -abs(x[0]))[:depth + 2]
        for l, v in sorted(enumerate(d["mlp"]), key=lambda x: -abs(x[1]))[:depth]:
            what = "expert" if b["model"].get("moe") else "feed-forward"
            cands.append((abs(v), dict(kind="layer", layer=l, index=0, predicted=-v, label=f"The {what} layer {l}"), f"The {what} layer {l} as a whole is credited with {v:+.2f}. Silence it at the last word and see."))
        for v, l, h in heads:
            cands.append((abs(v), dict(kind="head", layer=l, index=h, predicted=-v, label=f"Head {l}.{h}"), f"The sum credits head {l}.{h} with {v:+.2f}. If that is causal, switching it off must move the score by about {-v:+.2f}."))
        de = (b["model"].get("moe") or {}).get("d_expert")
        for n in d["neurons"][:depth + 1]:
            lab = f"Unit {n['index'] % de} of expert {n['index'] // de} in layer {n['layer']}" if de else f"Unit {n['index']} in layer {n['layer']}"
            cands.append((abs(n["dla"]), dict(kind="unit", layer=n["layer"], index=n["index"], predicted=-n["dla"], label=lab), f"{lab} alone is credited with {n['dla']:+.2f}; a single unit that large is worth testing on its own."))
        mo = b.get("moe")
        if mo:
            v, l, e = max(((v, l, e) for l, row in enumerate(mo["effect"]) for e, v in enumerate(row)), key=lambda x: abs(x[0]))
            cands.append((abs(v), dict(kind="expert", layer=l, index=e, predicted=-v, label=f"Expert {e} in layer {l}"), f"Expert {e} in layer {l} writes {v:+.2f}. Remove it from the routing and see whether the other experts cover for it."))
        for _, args, why in sorted(cands, key=lambda c: -c[0]):
            key = (args["kind"], args["layer"], args["index"])
            if key not in state["tested"]:
                out.append(dict(tool="switch_off", args=args, why=why, key=key))
        if health and state["health"] is None:
            out.append(dict(tool="health_probe", args={}, why="Put the local findings in context: which layers does the whole model depend on?"))
        return out

    def choose(props: list) -> dict:
        if llm is None or len(props) < 2:
            return props[0]
        try:                                         # an LLM planner may reorder, never invent
            ask = ("You are planning an interpretability investigation. Findings so far:\n" + "\n".join(f"- {f['claim']} [{f['status']}]" for f in findings)
                   + "\n\nPossible next steps:\n" + "\n".join(f"{i}. {p['tool']} {json.dumps({k: v for k, v in p['args'].items() if k != 'label'})} - {p['why']}" for i, p in enumerate(props))
                   + '\n\nReply with JSON only: {"choice": <number>, "why": "<one sentence>"}')
            reply = llm(ask)
            got = json.loads(reply[reply.find("{"):reply.rfind("}") + 1])
            p = dict(props[int(got["choice"])])
            p["why"] = str(got.get("why") or p["why"]) + " (chosen by the LLM planner)"
            return p
        except Exception:
            return props[0]

    # ------------------------------------------------------------------- loop
    while True:
        props = proposals()
        if not props:
            break
        step = choose(props)
        fn, cost = TOOLS[step["tool"]]
        ok, reason = gw.check(step["tool"], {k: v for k, v in step["args"].items() if k != "label"}, cost)
        span = dict(n=len(trace) + 1, tool=step["tool"], args={k: v for k, v in step["args"].items()}, why=step["why"], cost=cost, gateway=dict(allowed=ok, reason=reason))
        if "key" in step:
            state["tested"].add(step["key"])
        if not ok:
            trace.append(span)
            if on_step:
                on_step(span)
            if "budget" in reason or step["tool"] in ("self_check", "sweep"):
                break
            if step["tool"] == "health_probe":           # refused once: do not propose it again
                state["health"] = {}
            if step["tool"] == "recall":
                state["recalled"] = []
            continue
        t0 = time.time()
        try:
            span["result"] = fn(**step["args"])
        except Exception as e:
            span["error"] = f"{type(e).__name__}: {str(e)[:200]}"
            if step["tool"] == "self_check":
                state["checked"] = False
            if step["tool"] == "sweep":
                trace.append(dict(span, seconds=round(time.time() - t0, 1)))
                break
            if step["tool"] == "health_probe":
                state["health"] = {}
            if step["tool"] == "recall":
                state["recalled"] = []
        span["seconds"] = round(time.time() - t0, 1)
        trace.append(span)
        if on_step:
            on_step(span)

    tested = [f for f in findings if f["kind"] != "layer"]
    gate = dict(confirmed=sum(f["status"] == "confirmed" for f in findings), weaker=sum(f["status"] == "weaker than predicted" for f in findings),
                refuted=sum(f["status"] == "refuted" for f in findings), total=len(findings),
                note="A claim is confirmed only if the intervention moved the score in the predicted direction by at least half the predicted amount.")
    stored = mem.remember(model, findings)
    summary = (f"{gate['confirmed']} of {gate['total']} claims confirmed by intervention, {gate['weaker']} weaker than the exact sum predicts, {gate['refuted']} refuted."
               if findings else ("The self-check failed, so no explanation was attempted." if state["checked"] is False else "No testable claims were produced."))
    return dict(kind="analyst", model=model, planner="LLM over rule proposals" if llm else "rules", blueprint=[dict(piece=a, role=b2) for a, b2 in BLUEPRINT],
                trace=trace, findings=findings, gate=gate, summary=summary,
                gateway=dict(calls=gw.calls, max_calls=gw.max_calls, refused=gw.refused, seconds=round(time.time() - gw.t0, 1)),
                memory=dict(recalled=len(state["recalled"] or []), stored=stored, path=str(mem.path) if mem.path else None),
                tested=len(tested))
