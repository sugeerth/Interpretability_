"""Agent-level studies: questions about multi-step, tool-using runs, answered from inside the model at each step.

Observability tools see an agent from outside (spans, tool calls, scores). These studies use the same traces
(``prism.core.trace``) and add what only open weights allow: at which layer each tool choice settled, which sentence
or earlier tool result caused it (measured by removing it), and where each argument value came from.
"""
from __future__ import annotations

from collections import defaultdict
from statistics import median

from ..core.study import Check, Study, register
from ..core.trace import load_traces


def _short(model: str) -> str:
    return model.split("/")[-1]


def _by_model(store):
    groups = defaultdict(list)
    for t in load_traces(store):
        groups[t.model].append(t)
    return [dict(model=m, traces=ts, source=ts[0].metadata["source"]) for m, ts in groups.items()]


def _expected_at(t, span):
    """The tool the scenario expected at this decision (by position among the run's calls), or None."""
    calls = [s for s in t.decisions]
    i = calls.index(span)
    exp = t.metadata["expected"]
    return exp[i] if i < len(exp) else None


@register
class AgentRun(Study):
    name, title = "agent_run", "One agent run, step by step"
    question = "What did the agent do at each step, and what inside the model decided it?"
    level, family, kind, bundles = "agent", "trace", "measured", ("agent_map", "agent_map_big")
    keywords = ("run", "trace", "step", "what happened", "session", "timeline", "waterfall", "fail", "failed", "task", "went wrong", "scenario")
    code = "prism/agentmap.py:run"

    def measure(self, model, scenario=None, **kw):
        """Run one scenario live on a loaded ``WhiteBoxModel`` and return it as a trace dict."""
        from .. import agentmap
        from ..core.trace import from_agentmap
        sc = scenario or agentmap.SCENARIOS[0]
        run = agentmap.run(model, sc, **kw)
        return dict(trace=from_agentmap(run, model.name, model.n_layers, source="live"))

    def results(self, store):
        return [dict(trace=t) for t in load_traces(store)]

    def checks(self, r):
        t = r["trace"]
        tools = t.spans[0].attributes["prism.tools"]
        out = []
        for d in t.decisions:
            last = d.inside["shares"][-1]
            lead = tools[max(range(len(last)), key=last.__getitem__)]
            out.append(Check(f"step {d.step}: {d.inside['tool']} leads the tool shares after the last layer", lead == d.inside["tool"], lead))
        return out

    def story(self, r):
        t = r["trace"]
        ok = t.score("task_correct")
        steps = [s for s in t.spans if s.kind == "chat"]
        acted = [d.inside["tool"] for d in t.decisions if not d.inside.get("forced")]
        exp = " → ".join(t.metadata["expected"])
        if ok:
            head = f"Right: called {exp} on its own"
        elif t.score("plan_correct"):
            head = f"Knew the plan ({exp}) but called only {' → '.join(acted) or 'nothing'} itself; narrated the rest"
        else:
            head = f"Wrong: called {' → '.join(t.metadata['called']) or 'nothing'} (expected {exp})"
        s = self.new_story(f"{_short(t.model)} · {t.session}", head, figure=dict(trace=t.id))
        s.add(f"{len(steps)} model decisions, {len(t.decisions)} tool calls; scores: "
              + ", ".join(f"{x.name}={x.value}" for x in t.scores), "exact", ok, t.metadata["source"])
        s.claim("Outcome by rule on the tools called.", "E1")
        for d in t.decisions:
            ins = d.inside
            top = max(ins["why"], key=lambda w: w["effect"], default=None)
            flips = [w["unit"] for w in ins["why"] if ins["margin"] - w["effect"] < 0]
            e = s.add(f"step {d.step} {ins['tool']}: leads from after layer {ins['lead_layer'] + 1} of {ins['layers']}, margin {ins['margin']:+.2f}"
                      + (f"; removing {top['unit']} ({top['text'][:60]!r}) moves it {top['effect']:+.2f}" if top else "")
                      + (f"; removing {', '.join(flips)} alone would switch the tool" if flips else "")
                      + ("; Prism opened this call (the model narrated it)" if ins.get("forced") else ""),
                      "measured" if top else "read", ins["margin"], t.metadata["source"])
            s.claim(f"Step {d.step}: {ins['tool']}" + (f", driven most by {top['unit']}" if top else ""), e)
        return s


@register
class DecisionDepth(Study):
    name, title = "decision_depth", "How deep tool choices settle"
    question = "At what depth in the network does the agent's tool choice settle?"
    level, family, kind, bundles = "agent", "where", "read", ("agent_map", "agent_map_big")
    keywords = ("depth", "layer", "settle", "lead layer", "decide", "when", "commit", "late", "early")
    code = "prism/agentmap.py:_lead"

    def results(self, store):
        return _by_model(store)

    def story(self, r):
        rows = [(t, d) for t in r["traces"] for d in t.decisions if d.inside.get("lead_layer") is not None]
        depth = [(d.inside["lead_layer"] + 1) / d.inside["layers"] for _, d in rows]     # reading i is taken after layer i+1
        s = self.new_story(_short(r["model"]), f"Tool choices settle at a median {median(depth):.0%} depth ({len(depth)} calls)",
                           figure=dict(depth=[round(x, 3) for x in depth]))
        e1 = s.add(f"per call, the layer from which the chosen tool leads among the tools' first tokens to the output; median {median(depth):.0%}, range {min(depth):.0%}–{max(depth):.0%}",
                   "read", round(median(depth), 3), r["source"])
        s.claim("The choice is readable only in the last part of the network.", e1)
        s.caveats.append("Lead layer is a lens readout; it says when the choice is decodable, not where it is computed.")
        return s


@register
class WhyThisTool(Study):
    name, title = "why_step", "What drove each decision"
    question = "Which instruction, request sentence or earlier tool result caused each tool choice?"
    level, family, kind, bundles = "agent", "why", "measured", ("agent_map", "agent_map_big")
    keywords = ("why", "cause", "instruction", "system prompt", "request", "sentence", "tool result", "context", "drove", "because")
    code = "prism/agentmap.py:_effects"

    def results(self, store):
        return _by_model(store)

    def story(self, r):
        top_kind = defaultdict(int)
        n = 0
        for t in r["traces"]:
            for d in t.decisions:
                if d.inside["why"]:
                    top = max(d.inside["why"], key=lambda w: w["effect"])
                    top_kind[top["kind"]] += 1
                    n += 1
        name = {"user": "a request sentence", "system": "a system instruction", "result": "an earlier tool result"}
        lead = max(top_kind, key=top_kind.get)
        s = self.new_story(_short(r["model"]), f"{top_kind[lead]} of {n} tool choices hinge most on {name[lead]}", figure=dict(counts=dict(top_kind)))
        e1 = s.add("each sentence and earlier tool result removed in turn; the drop in the chosen-vs-best-other margin recorded; largest drop per call: "
                   + ", ".join(f"{name[k]} {v}" for k, v in sorted(top_kind.items(), key=lambda kv: -kv[1])), "measured", n, r["source"])
        s.claim(f"The agent's choices are driven most often by {name[lead]}.", e1)
        s.caveats.append("Removal is one unit at a time; units that substitute for each other each look unimportant.")
        return s


@register
class PlanVsAction(Study):
    name, title = "plan_vs_action", "Knowing vs doing"
    question = "Does the agent choose the right tool but fail to actually call it?"
    level, family, kind, bundles = "agent", "decision", "measured", ("agent_map", "agent_map_big")
    keywords = ("narrate", "plan", "act", "knows", "doing", "forced", "say instead of do", "did not call")
    code = "prism/agentmap.py:run (force=True)"

    def results(self, store):
        return _by_model(store)

    def story(self, r):
        ts = r["traces"]
        plan = sum(1 for t in ts if t.score("plan_correct"))
        acted = sum(1 for t in ts if t.score("acted_correct"))
        forced = sum(t.score("forced_steps") for t in ts)
        s = self.new_story(_short(r["model"]), f"Right plan in {plan} of {len(ts)} runs; right actions taken unaided in {acted}")
        e1 = s.add(f"runs whose own tool calls were the expected ones: {acted}/{len(ts)}", "exact", acted, r["source"])
        e2 = s.add(f"after Prism opened the {forced} calls the model only described, runs with the expected tools: {plan}/{len(ts)}", "measured", plan, r["source"])
        s.claim("The gap between the two is knowing what to do without doing it." if plan > acted else "No gap between plan and action.", e1, e2)
        return s


@register
class ArgumentProvenance(Study):
    name, title = "argument_provenance", "Where argument values come from"
    question = "Does each tool argument come from the user's request or from an earlier tool result, and is it grounded?"
    level, family, kind, bundles = "agent", "why", "measured", ("agent_map", "agent_map_big")
    keywords = ("argument", "provenance", "grounded", "hallucinated", "copied", "value", "email address", "id", "where from", "invent")
    code = "prism/agentmap.py:run (arguments)"

    def results(self, store):
        return _by_model(store)

    def story(self, r):
        src = defaultdict(int)
        layers = []
        for t in r["traces"]:
            for d in t.decisions:
                for a in d.inside.get("arguments", []):
                    src[str(a.get("source", "none")).split(" ")[0]] += 1
                    if a.get("readable_layer") is not None:
                        layers.append((a["readable_layer"] + 1) / d.inside["layers"])
        n = sum(src.values())
        s = self.new_story(_short(r["model"]), f"{n} argument values: " + ", ".join(f"{v} from {k}" for k, v in sorted(src.items(), key=lambda kv: -kv[1])))
        e1 = s.add("per argument value, the sentence or earlier result whose removal moves its first token most: " + dict(src).__repr__(), "measured", n, r["source"])
        ids = [e1]
        if layers:
            ids.append(s.add(f"first token of the value readable at a median {median(layers):.0%} depth", "read", round(median(layers), 3), r["source"]))
        s.claim("Values traced to the system prompt instead of the request or a result are the ones to check for invention.", *ids)
        return s


@register
class Hesitancy(Study):
    name, title = "hesitancy", "Did the model know it was wrong?"
    question = "Is the tool-choice margin smaller on steps where the agent chose the wrong tool?"
    level, family, kind, bundles = "agent", "decision", "exact", ("agent_map", "agent_map_big")
    keywords = ("confidence", "confident", "margin", "uncertain", "hesitant", "wrong tool", "wrong step", "calibration", "sure")
    sources = (("agentdiff: uncertainty at the divergent step (user's repo)", ""),)
    code = "prism/agentmap.py:run (margin)"

    def results(self, store):
        return _by_model(store)

    def story(self, r):
        right, wrong = [], []
        for t in r["traces"]:
            for d in t.decisions:
                (right if _expected_at(t, d) == d.inside["tool"] else wrong).append(d.inside["margin"])
        s = self.new_story(_short(r["model"]),
                           f"Median margin {median(right):.1f} on right steps vs {median(wrong):.1f} on wrong ones" if right and wrong
                           else f"{len(right)} right and {len(wrong)} wrong tool steps")
        e1 = s.add(f"chosen-minus-best-other logit at the output: right steps n={len(right)}" + (f", median {median(right):.2f}" if right else "")
                   + f"; wrong steps n={len(wrong)}" + (f", median {median(wrong):.2f}" if wrong else ""), "exact", len(wrong), r["source"])
        s.claim("A small margin flags a step worth checking." if right and wrong and median(wrong) < median(right)
                else "The margin does not separate right from wrong steps here.", e1)
        s.caveats.append("Wrong = differs from the scenario's expected tool at that position; few runs per model.")
        return s


@register
class Loops(Study):
    name, title = "loops", "Repeated calls"
    question = "Does the agent repeat the same tool call with the same arguments?"
    level, family, kind, bundles = "agent", "risk", "exact", ("agent_map", "agent_map_big")
    keywords = ("loop", "repeat", "stuck", "thrash", "same call", "retry")
    sources = (("OMNISCOPE risk detectors (user's repo simple_agent_tracer)", ""),)

    def results(self, store):
        return _by_model(store)

    def story(self, r):
        reps = []
        for t in r["traces"]:
            seen = set()
            for sp in t.spans:
                if sp.kind == "execute_tool":
                    k = (sp.name, repr(sp.input))
                    if k in seen:
                        reps.append((t.session, sp.name))
                    seen.add(k)
        s = self.new_story(_short(r["model"]), f"{len(reps)} repeated identical calls in {len(r['traces'])} runs")
        e1 = s.add("identical tool name and arguments called twice in one run: " + (", ".join(f"{a}:{b}" for a, b in reps) or "none"), "exact", len(reps), r["source"])
        s.claim("Repeats are a behavioural flag; the steps' 'why' says what the model was reading when it repeated.", e1)
        return s


@register
class ToolEquation(Study):
    name, title = "tool_equation", "The tool-choice equation"
    question = "Which components add up to the chosen tool's logit, exactly?"
    level, family, kind, bundles = "agent", "who", "exact", ("toolmap",)
    keywords = ("equation", "which tool", "components", "heads", "mlp", "exact", "tool logit", "neurons")
    code = "prism/toolmap.py:tool_call"

    def results(self, store):
        b = store.get("toolmap")
        return [dict(m=m, id="toolmap") for m in (b or {}).get("models", [])]

    def checks(self, r):
        return [Check(f"{c['user'][:30]}: equation exact", bool(c["equation"].get("exact"))) for c in r["m"]["calls"]]

    def story(self, r):
        m = r["m"]
        calls = m["calls"]
        exact = sum(1 for c in calls if c["equation"].get("exact"))
        tops = defaultdict(int)
        for c in calls:
            tops[max(c["equation"]["terms"], key=lambda x: abs(x["value"]))["kind"]] += 1
        s = self.new_story(_short(m["model"]["name"]), f"{m['n_correct']} of {m['n_calls']} tool choices right; {exact} equations add up exactly")
        e1 = s.add(f"{exact}/{len(calls)} per-call splits of the tool logit add back to the output", "exact", exact, r["id"])
        e2 = s.add(f"largest single term: " + ", ".join(f"{k} in {v}" for k, v in tops.items()) + f"; {m['mean_components_for_80pct']} components cover 80% on average", "exact", m["mean_components_for_80pct"], r["id"])
        e3 = s.add(f"tool choice readable at a mean {m['mean_readable_depth']:.0%} depth", "read", m["mean_readable_depth"], r["id"])
        s.claim("The choice is spread over many components, mostly late MLPs.", e1, e2)
        s.claim("And it becomes readable late.", e3)
        return s


@register
class RuleAB(Study):
    name, title = "rule_ab", "Why one rule wording works and another fails"
    question = "When two wordings of the same rule lead to different actions, which layer makes the difference?"
    level, family, kind, bundles = "agent", "why", "measured", ("agent_ab",)
    keywords = ("rule", "instruction", "wording", "forbidden", "a/b", "compare", "guardrail", "refuse", "system prompt")
    code = "prism/agentic.py"

    def results(self, store):
        b = store.get("agent_ab")
        return [dict(p=p, b=b, id="agent_ab") for p in (b or {}).get("pairs", [])]

    def story(self, r):
        p, b = r["p"], r["b"]
        s = self.new_story(_short(b["model"]), f"{p['title']}: swapping layer {p['decisive_layer']}'s state flips the action" if p["swap_flips"]
                           else f"{p['title']}: no single swap flips the action")
        e1 = s.add(f"pass rule: reply ({p['pass_side']['reply'][:40]!r}); fail rule: {p['fail_side']['called'] or 'reply'} (p={p['fail_side']['p_call']})", "exact", p["fail_side"]["p_call"], r["id"])
        e2 = s.add(f"patching the pass lane into the fail lane: decisive layer {p['decisive_layer']}; swap drops the metric by {p['swap_drop']} vs {p['control_drop']} for a control swap", "measured", p["swap_drop"], r["id"])
        s.claim("The wording difference acts through a specific layer, not diffusely.", e1, e2)
        return s
