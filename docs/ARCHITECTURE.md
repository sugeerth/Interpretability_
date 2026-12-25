# Architecture: one interface, many studies

Every method in Prism answers one question. `prism.core` gives all of them a single shape, so each one can be run,
stored, graded, asked about and drawn in the same way.

```
prism/core/
  story.py    Story, Claim, Evidence: a headline, claims, and evidence labelled exact / measured / read / estimate
  study.py    Study (the parent interface), BundleStore (stored results), register / studies / get
  trace.py    Trace, Span, Score: an agent run as spans, with Prism's readings from inside the model on each step
  ask.py      Index, ask: answer a question by routing it to studies and quoting their stories
prism/studies/
  model.py    studies of a network's internals
  agent.py    studies of multi-step, tool-using agent runs
  geometry.py the geometry of the tool decision
```

## The parent interface

```python
class Study:
    name, title, question     # what it answers
    level                     # "model" or "agent"
    family                    # where / who / why / estimate / decision / geometry / risk / survey / trace
    kind                      # the strongest kind of evidence it produces
    bundles                   # stored bundle kinds it reads
    keywords, sources, code   # for Ask, for citation, and where the live code is

    def measure(self, subject, **kw) -> dict   # run live on a loaded model or agent
    def results(self, store) -> list[dict]     # the same result dicts, read back from web/bundles/
    def story(self, result) -> Story           # numbers -> headline, claims, evidence
    def checks(self, result) -> list[Check]    # what must hold for the result to be trusted
```

A subclass fills in the class attributes and `results` and `story`; `measure` and `checks` where it has them. It
registers itself with `@register`. Nothing else in Prism needs to know it exists: the CLI (`prism stories`,
`prism ask`), the MCP tool (`prism_ask`), the Ask box in the browser and the test that every stored story is valid all
work from the registry.

## Evidence kinds

| kind | means | example |
|---|---|---|
| exact | an identity that holds by construction | the tool logit split over heads and MLPs adds back to the output |
| measured | the model was changed and re-run | remove a sentence, record the drop in the tool margin |
| read | a readout with no intervention | the logit lens, a probe, a weight statistic |
| estimate | a cheap stand-in for a measurement | a gradient attribution, graded elsewhere against patching |

A claim's kind is the weakest kind among the evidence it cites. A story's kind is its strongest claim.

## Studies

| level | study | question | kind |
|---|---|---|---|
| model | `logit_lens` | At which layer does the answer first become readable? | read |
| model | `activation_patching` | Which layer and position carry the deciding information? | measured |
| model | `dla` | Which components add the answer's logit, and does the split add up? | exact |
| model | `attribution_check` | Do gradient attributions predict what switching a part off does? | measured |
| model | `atp_star` | How many exact checks do AtP and AtP* need to find every important head? | measured |
| model | `patchscope` | Does a patchscope read the answer earlier than the logit lens? | read |
| model | `tuned_lens` | Does a trained translator read intermediate layers better? | read |
| model | `newest_models` | What did the latest cycle find in newly released models? | measured |
| agent | `agent_run` | What did the agent do at each step, and what inside the model decided it? | measured |
| agent | `decision_depth` | At what depth does the tool choice settle? | read |
| agent | `why_step` | Which instruction, request sentence or earlier result caused each tool choice? | measured |
| agent | `plan_vs_action` | Does the agent choose the right tool but fail to call it? | measured |
| agent | `argument_provenance` | Does each argument come from the request or an earlier result? | measured |
| agent | `hesitancy` | Is the margin smaller on steps where the agent chose wrongly? | exact |
| agent | `loops` | Does the agent repeat identical calls? | exact |
| agent | `tool_equation` | Which components add up to the chosen tool's logit? | exact |
| agent | `rule_ab` | When two wordings of a rule lead to different actions, which layer decides? | measured |
| agent | `tool_geometry` | Is "call a tool" one direction, separate from "which tool", and does removing it change behaviour? | measured |

## Agent traces

`prism.core.trace` uses the span model that agent observability tools share (the OpenTelemetry GenAI conventions):
an `invoke_agent` span per run, a `chat` span per model decision, an `execute_tool` span per tool call, and scores on
the run. `Trace.to_otel()` writes the spans with `gen_ai.*` attributes, so a run can be sent to any OTLP backend.

What a tracing product cannot record is attached to each `chat` span under `inside` (and as `prism.*` attributes):
the probability of calling after every layer, each tool's share after every layer, the layer the choice settles at,
the margin, the measured effect of removing each sentence or earlier result, and for each argument value the
sentence it came from and the layer it becomes readable at.

`web/agents.html` draws these: a run list with outcome facets, a waterfall whose bars are the network's depth, an
inside-the-step panel (which tool leads layer by layer, the sentence-removal heat map with a "fork here" view of each
removal, argument provenance), a model-by-model comparison of the same task, the tool-decision geometry, and the Ask
box. Views are addressable: `#run-<trace id>-<step>`, `#compare-<scenario>`, `#geometry`, `#ask`.

## Adding a study

```python
from prism.core import Study, register

@register
class MyStudy(Study):
    name, title = "my_study", "One line"
    question = "The question it answers?"
    level, family, kind, bundles = "agent", "why", "measured", ("my_bundle",)
    keywords = ("words", "people", "ask")

    def results(self, store):
        b = store.get("my_bundle")
        return [dict(x=x) for x in b["rows"]] if b else []

    def story(self, r):
        s = self.new_story(r["x"]["model"], "Headline from the numbers")
        e = s.add("what was done and what it gave", "measured", r["x"]["value"], "my_bundle")
        s.claim("What it means.", e)
        return s
```

Put it in `prism/studies/`, then `prism stories --export` to refresh `web/bundles/stories.json`;
`tests/test_core.py` checks that every story cites real evidence and every check holds.
