"""Agent runs as traces: the shape observability tools use, plus what happened inside the model at each step.

The outside is the common span model of agent observability (Langfuse, LangSmith, Phoenix, Braintrust and others all
ingest OpenTelemetry spans with the ``gen_ai.*`` semantic conventions): a **trace** for one run, made of **spans**
nested by ``parent``: one ``invoke_agent`` span for the run, a ``chat`` span for every decision the model makes,
and an ``execute_tool`` span for each tool it calls. **Scores** grade the run (was it right, was the plan right).

The inside is what only an open model allows, attached to each ``chat`` span under ``inside``:

    p_call        probability of starting a tool call rather than replying, after every layer       (read)
    shares        each tool's share among the tools' first tokens, after every layer               (read)
    lead_layer    index i of the first reading from which the chosen tool leads for good; reading i is
                  taken after layer i+1, so the last index is the model's real output                (read)
    margin        chosen tool minus best other, in logits, at the output                            (exact)
    why           each sentence / earlier result removed in turn: change in the margin             (measured)
    arguments     for each argument value, the same, plus the layer it becomes readable             (measured)
    forced        the model narrated the action instead of calling it; Prism opened the call         (flag)

``from_agentmap`` converts Prism's stored agent-map runs into traces; ``Trace.to_otel`` writes OTLP-style JSON spans.
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field


@dataclass
class Span:
    id: str
    parent: str | None
    kind: str                       # invoke_agent | chat | execute_tool
    name: str
    input: object = None
    output: object = None
    step: int | None = None
    attributes: dict = field(default_factory=dict)
    inside: dict | None = None      # Prism's readings from inside the model (chat spans only)


@dataclass
class Score:
    name: str
    value: float | bool | str
    kind: str = "exact"             # how it was obtained (a rule applied to the run's output is exact)
    comment: str = ""


@dataclass
class Trace:
    id: str
    session: str                    # groups runs of the same scenario across models (the comparison unit)
    model: str
    name: str
    input: str
    output: str
    spans: list = field(default_factory=list)
    scores: list = field(default_factory=list)
    tags: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    @property
    def decisions(self) -> list:
        return [s for s in self.spans if s.kind == "chat" and s.inside and s.inside.get("tool")]

    def score(self, name: str):
        return next((s.value for s in self.scores if s.name == name), None)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_otel(self) -> list:
        """Flat OTLP-style span records (gen_ai semantic conventions; Prism's readings under prism.*)."""
        out = []
        for s in self.spans:
            attrs = {"gen_ai.operation.name": s.kind, "gen_ai.request.model": self.model, "gen_ai.conversation.id": self.session,
                     **s.attributes}
            if s.kind == "execute_tool":
                attrs.update({"gen_ai.tool.name": s.name, "gen_ai.tool.call.id": s.id,
                              "gen_ai.tool.call.arguments": s.input, "gen_ai.tool.call.result": s.output})
            for k, v in (s.inside or {}).items():
                attrs[f"prism.{k}"] = v
            name = {"invoke_agent": f"invoke_agent {s.attributes.get('gen_ai.agent.name', '')}".strip(),
                    "execute_tool": f"execute_tool {s.name}", "chat": f"chat {self.model}"}[s.kind]
            out.append(dict(traceId=self.id, spanId=s.id, parentSpanId=s.parent, name=name, attributes=attrs,
                            input=s.input, output=s.output))
        return out


def _id(*parts) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:16]


def from_agentmap(run: dict, model: str, layers: int, source: str = "agent_map") -> Trace:
    """One stored agent-map run (``prism.agentmap.run``) as a trace."""
    tid = _id(source, model, run["id"])
    root = Span(id=_id(tid, "root"), parent=None, kind="invoke_agent", name=run["title"],
                input=" ".join(run["user"]), output=run.get("final"),
                attributes={"gen_ai.agent.name": "prism-support-agent", "prism.tools": run["tools"],
                            "prism.system": " ".join(run["system"])})
    spans = [root]
    for st in run["steps"]:
        sid = _id(tid, st["step"])
        inside = dict(layers=layers, p_call=st["act"]["p_call"], p_text=st["act"].get("p_text"))
        if st["kind"] == "call":
            inside.update(tool=st["tool"], shares=st["shares"], lead_layer=st["lead_layer"], margin=st["margin"],
                          why=st["why"], arguments=st["arguments"], forced=st["forced"], narrated=st["narrated"])
        spans.append(Span(id=sid, parent=root.id, kind="chat", step=st["step"],
                          name=f"step {st['step']}: " + (st["tool"] if st["kind"] == "call" else "reply"),
                          input=None, output=st["reply"], inside=inside))
        if st["kind"] == "call":
            spans.append(Span(id=_id(sid, "tool"), parent=sid, kind="execute_tool", name=st["tool"], step=st["step"],
                              input=st["args"], output=st.get("result")))
    n_forced = sum(1 for st in run["steps"] if st.get("forced"))
    scores = [Score("task_correct", bool(run["correct"]), comment="called exactly the expected tools in order"),
              Score("plan_correct", bool(run.get("plan_correct")), comment="the tools chosen, counting steps Prism had to open"),
              Score("acted_correct", bool(run.get("acted_correct")), comment="the tools the model called on its own"),
              Score("steps", len(run["steps"])), Score("forced_steps", n_forced)]
    return Trace(id=tid, session=run["id"], model=model, name=run["title"], input=" ".join(run["user"]), output=run.get("final") or "",
                 spans=spans, scores=scores, tags=[run.get("kind_of_reasoning", "")],
                 metadata=dict(source=source, expected=run["expected"], called=run["called"], layers=layers))


def load_traces(store=None) -> list:
    """Every stored agent-map run, as traces."""
    from .study import BundleStore
    store = store or BundleStore()
    out = []
    for entry, b in store.of_kind("agent_map", "agent_map_big"):
        for m in b["models"]:
            for run in m["runs"]:
                out.append(from_agentmap(run, m["model"], m["layers"], source=entry["id"]))
    return out


def export_traces(path=None, store=None) -> list:
    """Write every stored run as a trace (``web/bundles/traces.json``) for the agent dashboard."""
    import json
    from .study import BUNDLES
    ts = load_traces(store)
    with open(path or BUNDLES / "traces.json", "w") as f:
        json.dump(dict(kind="traces", traces=[t.to_dict() for t in ts]), f, separators=(",", ":"))
    return ts
