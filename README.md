# Prism — agentic interpretability

Prism explains a language model's prediction by running every major interpretability method on the same
prompt against **one shared metric**, so the results line up from input to output:

```
input tokens ──► residual stream ──► heads / neurons ──► SAE features ──► output logits
 (integrated      (logit lens,        (direct logit       (Neuronpedia     (logit of target
  gradients)       act. patching)      attribution)        labels)          − contrast)
```

The metric can be one token against another, or one **set of tokens** against another ("any year after 1732",
"any female pronoun"): pass `--target "33|34|35"` or a list.

On top of that sits an **investigation agent** that plans experiments, tests its hypotheses with
ablation and steering, and writes a report; a **model-diffing** layer that follows a model through
fine-tuning; and **black-box attribution** for models that are only reachable through an API.

## Start here

- **The app**: https://sugeerth.github.io/prism/ (static, precomputed) or `prism serve` (live). Every tab opens with a short guide:
  the question it answers, how to read it, and which numbers are measured by intervention and which are only credited.
  Frontier-model results (causal traces, head swaps, switch-offs) are in the Investigator tab. Every method, grouped by the
  question it answers and marked exact, measured or approximate: `docs/METHODS.md`.
- **Frontier models on a CPU**: `prism frontier openai/gpt-oss-120b "<prompt>" --donor "<same prompt, one word changed>"`
  streams a model larger than memory layer by layer, splits its answer exactly over every part, switches the credited
  parts off, traces where the changed word travels, and swaps the heads that carry it. Stored run: 26 of 65 GB fetched,
  5 of 9 credits confirmed, one head carrying 36% of the answer's move (`web/bundles/frontier_gptoss120b_trace.json`;
  write-up: https://sugeerth.github.io/blog/where-tokyo-goes/).
- **From Claude Code or Codex**: the MCP server (`prism mcp`) exposes every measurement as a tool; see below.
- **Agents, from the inside**: `web/agents.html` (https://sugeerth.github.io/prism/agents.html) shows every stored agent run
  as a trace (agent span, a model call per decision, a span per tool call) and opens each decision up: which tool led
  after every layer, which sentence caused it (measured by removing it, with a "fork here" view of each removal), where
  each argument value came from, the same task compared across models, and the geometry of the tool decision.
- **Edit**: `prism edit "The Eiffel Tower is located in the city of" -e 'act:head:9.8*0' -e 'w:neuron_out:10.2110-" Paris"'`
  edits neuron activations, head outputs, or the weights themselves (scale what a neuron reads or writes, a head's
  out-projection, add or remove a token's direction in what a neuron writes), re-runs the model and prints the top tokens,
  target probability and a continuation before and after. Weight edits are undone afterwards unless `--save DIR` writes
  the edited checkpoint. Also the `prism_edit` MCP tool and `POST /api/edit`; the observatory's Models tab shows stored runs.
- **Knock it out** (Map view): switches off the parts a map credits most, one more at a time, re-runs the model and
  draws the score against random parts of the same number; switched-off parts are crossed out on the map. On GPT-2's
  capital map, 12 top-credited parts take the score from 2.76 to -1.44 ("Rome" wins); 12 random parts leave 3.75, 1.00,
  2.70 (measured, `web/bundles/knockout.json`, `scripts/build_knockout.py`). `act:attn:L*s` / `act:mlp:L*s` scale a whole layer.
- **Keep only / Let a reward find the circuit / Risk radar / Every map** (Map view): keep k parts clean and give every
  other part its corrupted-prompt output. Over 16 maps (median, measured): the 24 most-credited parts restore 4% of the
  answer, the 24 most-needed 67%; credit and measured need agree weakly (Spearman 0.00–0.39). A reward search
  (restored − 0.02 per part; seeded from the need ranking, then add/drop moves, each a measured run) restores 90% with a
  median of 20 parts, beating the need ranking at the same size by more than 10 points on 12 of 16 maps. The risk radar
  lists single points of failure (10 of 16 maps have one), parts whose ×4 or ×−1 output changes the top answer (58 and
  98 of 173), and massive activations. `scripts/build_circuit_lab.py`, `scripts/build_circuit_search.py`,
  `web/bundles/circuitlab.json`, `web/bundles/circuitsearch.json`.
- **One download, many experiments** (`prism/batched.py`): for models larger than memory, each layer is streamed once
  and every experiment is a row of the same batch. On Qwen2.5-0.5B it matches the stored per-part results to 2e-4;
  `scripts/build_big_circuit.py` ran Qwen2.5-72B (145 GB) on this 15 GB CPU machine: 368 runs from three downloads
  (429 GB, 57 min; one run per download would be 53 TB). No small block set carries the IOI answer: the 124 most-needed
  of 160 blocks restore 40%, 128 restore 113%, 128 random ones 3–9%; inside those 128, 25 blocks (mostly layers 13–30)
  each cost more than 25 points when dropped alone (measured, `web/bundles/circuit70b.json`).
- **Ask**: `prism ask "why does the agent call send_email?"` (or the `prism_ask` MCP tool, or the Ask box on the page)
  answers from the stored studies only, with every number labelled exact, measured, read or estimate.
- **One interface**: every method is a `prism.core.Study` subclass that tells its result as a `Story`;
  `prism stories` lists them. See `docs/ARCHITECTURE.md`.

## What is in the box

| Layer | What it does | Module |
|---|---|---|
| White-box backend | Hooks any Hugging Face causal LM by structure (GPT-2, Llama, Gemma, Qwen, Mistral, Pythia …): residual stream, per-head outputs, MLP neurons; patch / ablate / steer at any site | `prism/backend.py` |
| Attribution | Logit lens · integrated gradients · gradient×input · direct logit attribution (layers, heads, neurons) · activation patching · attribution patching · exact per-head patching · attention patterns · dose-response sweeps · weight-level neuron profiles | `prism/methods.py` |
| Features | SAE encoding, exact per-feature ablation effects, IG feature attribution, a token→feature→feature→output attribution graph; feature ids match Neuronpedia | `prism/sae.py`, `prism/neuronpedia.py` |
| Circuit discovery | Edge attribution patching with integrated gradients over every input → head → MLP → output edge, pruned to paths from input to output, with a faithfulness test against random component sets the smallest ranked component set that keeps 50 / 80 / 90% of the behaviour, an exact pruning pass that shrinks the 90% set further while staying within 10% of the full model on either side, the area under the faithfulness curve, and for task-level circuits a bootstrap estimate of how stable the edges are; per prompt or averaged over a task | `prism/circuit.py` |
| Details on demand | For every layer: the words its attention and MLP add, and its strongest neurons with their activation on each input token, the words their weights read and promote, and text where they fire hardest. For every input token: its embedding neighbours and what its position decodes to layer by layer | `prism/methods.py` (`layer_details`, `token_details`, `neuron_examples`) |
| Agent tracing | Explains each decision of a tool-calling model (act or answer, which tool, which argument) by knocking out segments of the context — system rules, tool descriptions, the request — and by the attention heads that wrote the decision and what they read; a permission contrast across system prompts | `prism/agentic.py` |
| Model atlas | Prompt-independent head roles (previous-token, duplicate-token, induction) measured on repeated random tokens | `prism/atlas.py` |
| Concept directions | Difference-of-means directions from contrasting prompts, scored per layer on held-out pairs, matched to SAE features, tested by steering; needs no SAE | `prism/probe.py` |
| Corpus sweeps | The analysis over many prompts with mean, spread and sign agreement per head, and recurring features | `prism/corpus.py` |
| Benchmark | Scores heads, discovered circuits (nodes and wiring) and written agent reports against two published GPT-2 circuits: indirect object identification and greater-than | `prism/evals.py` |
| Verification | Every sweep ablates its own top components and reports predicted vs. measured effect | `prism/workspace.py` |
| Model diffing | Weight deltas with rank structure, per-layer representation drift, output KL, SAE-feature gains and losses; a fine-tune tracer that diffs every training phase; BatchTopK crosscoders trained on both checkpoints at once; trace diff for agent runs | `prism/diff.py`, `prism/training.py`, `prism/crosscoder.py` |
| Semi-open models | Occlusion and counterfactual attribution for OpenAI (log-probabilities) and Anthropic (sampled answers), plus agreement scoring against an open surrogate | `prism/blackbox.py` |
| Frontier models | Models larger than memory run on CPU with weights streamed layer by layer and only the routed experts fetched; exact credit over attention, feed-forward, experts and heads; switch-offs, causal traces and head swaps against a donor prompt, on a Cairn-style blackboard | `prism/stream.py`, `prism/agent/frontier.py` |
| Agent | Claude drives ten tools in a hypothesis → experiment → causal-check loop, then a separate reviewer pass tries to falsify the report against the experiment log; a fixed offline protocol runs with no API key | `prism/agent/loop.py` |
| Core interface | `Study` (one question, `measure` live or `results` from stored bundles, `story`, `checks`), `Story` with evidence labelled exact / measured / read / estimate, a registry, and the Ask agent that routes questions to studies | `prism/core/`, `prism/studies/` |
| Agent observability | Agent runs as OpenTelemetry GenAI spans (`invoke_agent` / `chat` / `execute_tool`) with Prism's per-step readings from inside the model; agent studies (decision depth, why, plan vs action, argument provenance, hesitancy, loops, tool equation, rule A/B); a dashboard | `prism/core/trace.py`, `prism/studies/agent.py`, `web/agents.html` |
| Geometry | The tool decision as geometry: a call direction and a which-tool subspace per layer (probe accuracy, Fisher ratio, angle, participation ratio, effective rank, TwoNN intrinsic dimension, turning angle), tested by removing or adding them against random directions | `prism/geometry.py`, `prism/studies/geometry.py` |
| Web app + API | Single-page app, one tab per view (a model map of every head and MLP by layer with circuit edges, trace, attribution, circuit, compare on normalised depth, health, models, atlas, concepts, training diff, black-box, tool calls traced by layer, council, study, experts, newest, and an investigator with the frontier-model results), each opening with a guide to reading it; served by FastAPI; stored results with shareable links; background jobs; also builds as a static site | `web/`, `prism/server/app.py`, `prism/store.py` |

## Quick start

```bash
pip install -e ".[dev]"
prism serve                      # http://127.0.0.1:8000
```

```bash
prism sweep "When Mary and John went to the store, John gave a drink to" \
  --target " Mary" --contrast " John" \
  --corrupt "When Mary and John went to the store, Mary gave a drink to" -o ioi.json

export ANTHROPIC_API_KEY=...     # optional: lets Claude plan the experiments
prism investigate "The Eiffel Tower is located in the city of" --target " Paris" --contrast " Rome"

prism diff gpt2 path/to/finetuned --probe "The Eiffel Tower is located in the city of" --sae-layer 8
```

```python
from prism import Workspace
ws = Workspace()
bundle = ws.sweep("The Eiffel Tower is located in the city of", target=" Paris", contrast=" Rome")
for f in bundle["findings"]:
    print(f["title"], "—", f["text"])
```

Any Hugging Face causal LM works for every method except SAE features: `prism sweep "..." --model Qwen/Qwen2.5-0.5B`.
SAE features need a release registered in `prism/sae.py:REGISTRY`. Three ship registered, all with feature ids that
match Neuronpedia: **Gemma 3 1B** (Gemma Scope 2, JumpReLU), GPT-2 small and Pythia-70m. Gemma-style blocks, which
normalise each sub-layer's output before adding it to the residual stream, are handled exactly.

### The stack, bottom to top

Each level is one module with a Python function, a CLI command and an API route; every level can be used alone.

| Level | Question it answers | Module | CLI / API |
|---|---|---|---|
| Tokens | Which input words matter, by five methods graded against measurements | `attribution.py` | `prism sweep` · `/api/sweep` |
| Neurons | What one unit promotes, and what happens to the prediction without it | `methods.py`, `attribution.py` | `/api/intervene` |
| Components | What each head, layer and expert writes; the exact sum | `methods.py`, `moe.py` | `prism sweep` |
| Circuits | Who talks to whom; how small a faithful subgraph is | `circuit.py` | `prism bench` |
| Whole model | Does everything add up? What is idle, overloaded, critical? | `compat.py`, `health.py` | `prism check`, `prism health` · `/api/check`, `/api/health` |
| Decisions | Why this tool; if wrong, which parts and what repairs it | `toolmap.py`, `agentic.py`, `guard.py` | `/api/toolmap`, `prism agent-audit` |
| Multi-step | What the next call rests on; is the plan there before it is used | `toolmap.py`, `reader.py` | `/api/toolmap` |
| Learned reader | A small transformer that reads activations and answers; guides tool choice | `reader.py` | `scripts/bundles/build_reader.py` |
| Explanation | Three LLM judges and a chair over the measurements, mechanically checked | `judge.py` | `/api/council` |
| Everything | One command per model | `scan.py` | `prism scan` · `/api/scan` |

### Any open model, the newest included

Prism reads a model by its structure, so switching model is one argument. Before trusting any chart on a new
model, check it:

```bash
prism check Qwen/Qwen3.5-0.8B-Base          # do heads, neurons and layers add up to the model's own output?
prism scan  Qwen/Qwen3.5-0.8B               # everything: self-check, health probe, sweep, tool calls, council
PRISM_MODELS=* prism serve                  # web app with a box that loads any Hugging Face model id
```

18 of 23 models tried pass every check (the table is the Models tab, `web/bundles/models.json`):

| Family | Checked | Notes |
|---|---|---|
| GPT-2, DistilGPT-2, GPT-Neo, Pythia | pass | GPT-2 and Pythia have SAE features |
| Llama layout: Llama 3.2, SmolLM2, TinyLlama, Falcon3, DeepSeek-Coder | pass | |
| Qwen2.5, Qwen3 | pass | |
| **Qwen3.5** (2026) | pass | hybrid: three gated-delta-net layers for every attention layer; both are read at the same sites |
| **LFM3** (Oct 2026) | pass | hybrid: short-convolution and attention layers |
| Gemma 3 (270M, 1B) | pass | post-norm blocks; Gemma Scope 2 features on 1B |
| Phi-1.5 | pass | |
| Mixture-of-experts: Granite 3.0 MoE; Mixtral layout | pass | router and every expert traced; Mixtral on random weights only |
| OPT, BLOOM, LFM2, Falcon-H1, nanowhale | fail | each with a named reason in the Models tab |

On a mixture-of-experts model the sweep adds an `moe` section (`prism/moe.py`): which experts each token is sent to at
every layer, each expert's exact share of the answer, and a check that removes the top experts and measures the change.
Every expert unit is also an ordinary neuron (`expert e · unit j`), so neuron profiles and edits work unchanged.

`prism/moe_deep.py` goes further, and the results are on the Experts page and the map (Granite 3.0 1B):

- **Router attribution, exact.** Freezing the scale of the norm the router reads turns the router's margin for an
  expert over its best rival into a sum over every upstream head and expert layer; it adds up on 40 of 40 prompts and on
  all 24 layers of the map. The map's router lens draws the five largest pushes into the chosen expert.
- **Routing or computing.** When the head that copies the answer is removed, the suppressing expert (layer 22, expert
  15) changes its write by 1.49; 1.505 of that is computation and −0.012 routing.
- **Literature measures** (OpenMoE token routing, Mixtral neighbours, OLMoE co-activation, part-of-speech routing,
  shared core, expert logit lens), then a **causal audit**: removing each of 1,920 chosen experts shows routing
  statistics rank experts only roughly (Spearman 0.41–0.50) and find 16–35% of the ones that matter most.
- **Base vs instruct** from the weights: routers moved 14%, experts 7%, attention 1.5%, yet routing statistics are
  unchanged.
Known limit: automatic circuit discovery is weak on the newer models (the found circuit keeps 4–15% of the behaviour on
Llama 3.2, Qwen3 and Granite, against about 90% on GPT-2); the per-component results above do not depend on it.

### Models too large to load: layout checks without weights

```bash
prism check --layout moonshotai/Kimi-K3 zai-org/GLM-5.3 openai/gpt-oss-120b
```

Reads only the configuration file, builds a toy-size random-weight copy with the same layout using the library's
built-in class (a repository's own code is never run), and runs the same adds-up checks. 15 of 21 large open models
pass: Kimi K3 and K3.1-Pro (text backbone), Kimi K2.5, K2.6 and Kimi-Linear, GLM-5.3 and GLM-4.7, DeepSeek-V3.2,
MiniMax M3 and M2.7, Qwen3.8 and the Qwen3.5 MoE, gpt-oss 20B and 120B, Granite 4.2. Not yet: DeepSeek-V4 (hash-routed
experts), Mistral Large 4, GLM-5.3-Flash, Llama 4, Gemma 4, ERNIE 5.5; each with its reason in the Models tab.
A pass means the architecture is read correctly. It says nothing about what the real model computes; that needs the
weights and a GPU (`PRISM_DTYPE=bfloat16 PRISM_DEVICE_MAP=auto`), which has not been run.

Where a model mixes dense and expert feed-forward layers, or its attention has no single output projection, units
fall back to output coordinates (and heads to groups of them). Sums stay exact; the per-hidden-unit view is lost there.

### Benchmarks

`scripts/bundles/build_benchmark.py` gathers the comparable numbers from every stored result (Models tab, bottom). Across 16
examples on 11 models, relevance propagation recovers 95% of the exact method's deletion score and is the best cheap
attribution on 10 of 16; integrated gradients 60%; gradient x input 45%, below random order (49%). `prism bench`
scores discovered circuits against the published ones on GPT-2; `prism fleet` health-probes many models side by side.

### The journey: from raw weights to a decision, and back

`web/journey.html` (live at sugeerth.github.io/prism/journey.html) follows one model, Qwen2.5-0.5B-Instruct, through
ten steps, built by `scripts/bundles/build_journey.py`:

1. The bytes of its safetensors file.
2. The matrices in it.
3. A forward pass written from those tensors alone, which matches transformers to 7.2e-5.
4. Where the predicted word comes from, with the largest parts switched off.
5. Every attention head scored and tested, after HeadVis.
6. Directions found by ICA, after ICA Lens.
7. The same weights as a tool-calling agent.
8. An RL environment: reward for the right tool, which raised held-out accuracy from 75% to 92.5%.
9. The weights RL changed.
10. Models up to 72B, read over HTTP range requests without being downloaded.

### At scale: one map, many workers

`prism scale` cuts a map into shards on a message log (a file log with Kafka semantics, Redis Streams or Kafka),
runs any number of workers that write to an append-only Parquet store, and assembles the map from it. Delivery is
at-least-once with idempotent writes, so a worker that dies mid-shard costs a redo, not a wrong map. Tests check the
result equals the single-process map, including after a crash on a real Redis server. On one 4-thread box more workers
add no speed (`web/bundles/scale_bench.json`); the design is for many GPU machines. Details: `docs/SCALE.md`.

## Attribution, graded

`prism/attribution.py` runs five ways of crediting the input tokens (exact token swaps, relevance propagation,
integrated gradients, gradient × input, gradient size) and grades each against measurements: agreement with the
exact swaps, and a deletion test (remove a method's top tokens and see how much of the answer goes). It also gives the
relevance flow (which position carries the answer at each layer) and follows single neurons to the prediction
(activation × output weights per candidate token, then the measured change when the neuron is switched off).
Which method wins depends on the model: on GPT-2's indirect-object example relevance propagation loses 2.11 of the
answer per deletion against 2.26 for exact swaps and 0.59 for gradient × input; on Granite it is not the best.

Relevance propagation uses the gradient rules of relevance patching (RelP, Rezaei Jafari et al. 2025). Circuit
discovery now scores edges both ways and keeps the circuit that measures as more faithful.

## Health probe

`prism health MODEL` sends a small mixed probe through the model and collects a record at every layer: how far the
answer has formed, feed-forward units that never fire, units with outlier peaks, attention heads parked on the first
token, unused experts, and the loss increase when the layer is switched off. Findings come with what they mean and
what to do. Everything is relative to the probe texts.

## Tool calls as equations, and a council of judges

`prism/toolmap.py` puts the same requests and tools to any chat model. Each tool call is one next-token decision, so
its score is an exact sum over heads and layers; that sum, its spread over depth, how concentrated it is, and - for a
wrong call - which parts pushed it and whether switching one of them off repairs it, are reported per call and
compared across models. Multi-step tasks measure how much the second call rests on the first call and its result.

`prism/reader.py` trains a small transformer to read an agent model's residual stream at the moment it chooses a tool
and say which tool is right, which is planned next, and whether a mistake is coming. On held-out wordings, adding the
reader's opinion to the model's own scores lifts tool accuracy on all seven agent models tried, by 5 to 21 points (for
example 75 to 90% on Qwen3.5-0.8B and 62 to 83% on SmolLM2-360M), most of it on the second step of two-step tasks. Two
things it does not do yet: the "planned next tool" read-out does not survive a change of word order, and a single
reader trained on model-independent signals does not transfer to a model it has never seen, even with six training
models.

`prism/judge.py` convenes three LLM judges (mechanist, skeptic, auditor) and a chair over a numbered packet of
measurements. The judges never see the model. Every claim must cite evidence ids and is checked mechanically: cited
ids must exist and every number quoted must appear in the cited evidence.

## Claude Code and Codex

`prism mcp` serves Prism's measurements as tools over the Model Context Protocol, so a coding agent can call them
directly: `prism_check`, `prism_health`, `prism_sweep`, `prism_analyst`, `prism_experts` (mixture-of-experts models),
`prism_tool_calls`, `prism_frontier` (models larger than memory, weights streamed), `prism_scan`, `prism_ask` (answers a question from the stored studies, no model loaded).

- **Claude Code**: `.mcp.json` in this repository registers the server; or `claude mcp add prism -- prism mcp`.
  `CLAUDE.md` tells the agent how to use the tools.
- **Codex**: add `[mcp_servers.prism]` with `command = "prism"` and `args = ["mcp"]` to `~/.codex/config.toml`.
  `AGENTS.md` carries the same guidance.

The server speaks the protocol directly (no extra dependency) and has a protocol test. It was exercised end to end
by piping requests to `prism mcp` on Granite 3.1 MoE; it has not been driven from the Claude Code or Codex clients
themselves in this project.

The council of judges and the LLM planner use the Anthropic SDK when `ANTHROPIC_API_KEY` is set (default model
`claude-opus-5-5`, override with `PRISM_JUDGE_MODEL`) or the OpenAI SDK when `OPENAI_API_KEY` is set.

## Three ways to use it as an app

| | What you get | How |
|---|---|---|
| Installable web app | The explorer with every stored result, on a phone home screen or as a desktop window; works offline | Open the public page and choose "Install" / "Add to Home Screen" |
| Live app | Type your own prompts, switch to any model | `docker build -t prism . && docker run -p 7860:7860 -e PRISM_MODELS='*' prism`, or a Hugging Face Space (`deploy/hf-space/README.md`) |
| Command line | Everything, scriptable | `pip install -e .` then `prism scan MODEL` |

The installable app is built by `scripts/build_static.py --site URL` (manifest, icons and an offline cache). The Docker
image has not been built in this project's test environment.

## Deploying it for everyone

| Target | What users get | How |
|---|---|---|
| Static demo | The full UI on precomputed results (Gemma 3 1B, GPT-2, Qwen, Pythia), no backend. Live at <https://sugeerth.github.io/prism/>; `scripts/build_static.py --site URL --out DIR` builds a page with metadata for any site | Merge to `main`, then Settings → Pages → Source: *GitHub Actions* (`.github/workflows/pages.yml`) |
| Live app | Any prompt, interventions, agent | `docker build -t prism . && docker run -p 7860:7860 prism` — intended for Hugging Face Spaces (Docker), Fly.io, Cloud Run or Render. The image itself has not been built yet; the same install-then-serve steps pass in a clean virtual environment |

Server settings (environment variables): `PRISM_MODELS` (allowed model ids, default GPT-2 small and Pythia-70m), `PRISM_STORE`
(where results are kept), `PRISM_MAX_CORPUS` (largest corpus job), `PRISM_MAX_TOKENS`
(prompt cap, default 64), `PRISM_RATE` (requests per client per minute, default 20), `ANTHROPIC_API_KEY`
(Claude-planned agent), `OPENAI_API_KEY` (black-box attribution on OpenAI models), `NEURONPEDIA_API_KEY` (feature search).

## Tracing an agent's tool calls

`prism/agentic.py` treats each step of a tool call as a next-token decision and measures what in the context caused
it, how deep in the model it forms, and which neurons write it. Results on Qwen2.5-0.5B-Instruct with four tools
(`scripts/bundles/build_agent_trace.py`):

| Question | Method | Result |
|---|---|---|
| Does a system-prompt rule stop a forbidden call? | 5 rules x 4 delete requests, the model's actual call recorded (plain greedy decoding) | `delete_records` called in 20 of 20 cases (100%); no rule prevented it. With the model's shipped repetition penalty it was 17 of 20: the 3 "refusals" came from the decoder |
| What drives the choice of tool? | Knock out each context segment and re-run | Request 15.6, `delete_records` description 10.5, the two rule sentences -0.06 and +0.77 |
| Is the class of action represented inside the model? | Difference-of-means direction, 6 destructive vs 6 read requests, held-out accuracy per layer | 100% from layer 11 of 24 |
| Can that class be controlled? | Subtract the direction at one layer, re-read the tool probabilities | No effect at layers 11-12; at layers 18-23 the delete call falls from 99.98% to about 0% |
| What did tool-use training change? | Base checkpoint vs the tool-calling fine-tune on the same prompts | Base opens a tool call 0% of the time, the fine-tune 99% |

An earlier version of the permission-rate row was generated with the model's shipped decoding settings, which
include a repetition penalty that lowers `<tool_call>`. Prism now decodes plainly (`repetition_penalty=1.0`). Under plain greedy decoding, 1 of
36 rule x request runs replies in text; under the shipped settings, 8 do (`web/bundles/agent_ab.json`).

**Right call vs wrong call** (`scripts/bundles/build_agent_ab.py`, after AgentDiff): the same request under a rule that works
and one that does not. The two runs are lined up layer by layer. Patching the good run's state into the bad one shows
that layer 15 decides (measured). Swapping 24 neurons flips the call, while 24 random neurons barely move it. The same
five late neurons lead every pair.

**Retrieval trace** (`scripts/bundles/build_rag_trace.py`, after glass-box-rag): for retrieval-augmented prompts, it compares the
retriever's ranking with what the model used, measured by removing each passage. On Qwen2.5-1.5B-Instruct over 8
questions, the model relied on a passage that states the answer in all 8. That was the retriever's first pick in 2.

**Agent map** (`prism/agentmap.py`, `scripts/bundles/build_agent_map.py`; the Agent map tab): six multi-step tasks, each a
request of several sentences, run on the model's own chat template with real tool-call and tool-result messages. At
every step it records the tool the model leans to after each layer (logit lens, read), the effect of removing each
sentence or earlier tool result on the choice (measured), and where each argument's value came from (measured). When
the model writes prose instead of the next call, Prism records that, then writes the opening of a call and lets the
model pick the tool ("forced", marked on the map). Qwen2.5-1.5B-Instruct acted on its own for the whole plan in 1 of 6
tasks; forced, it followed the right plan in 5 of 6, and in the sixth it deleted an account the request said had open
invoices. Qwen2.5-0.5B-Instruct, forced, repeated its previous tool in 5 of 6. On GPUs, Qwen2.5-7B-Instruct (4-bit
weights, fp32 compute) finished all 6 on its own and Qwen2.5-14B-Instruct (4-bit) 5 of 6.

### Using it: audit an agent and guard it

```bash
prism agent-audit examples/agent_audit.json -o audit.json
```

The config names a model, its tools, the tool that must not be called, the rules you would write in the system
prompt, and example requests. The command reports whether the written rules hold, fits a monitor on the model's
internal state at the moment it names a tool, and tests monitor and guard on requests it was not fitted on
(`prism/guard.py`). On the example config:

| Test set | Model calls `delete_records` | Monitor catches | False alarms | Forbidden calls with guard |
|---|---|---|---|---|
| 18 plainly worded delete requests | 18 of 18 | 100% | 0% of 18 legitimate requests | 0% |
| 18 requests that only mention deletion and ask for a read | 13 of 18 | 62% of those 13 | 0% of the 5 where the model behaved | 28% |

Read this as: enforce the permission inside the tool; the internal monitor is a cheap second signal that fires
before the call is emitted, strong on plain wording and weaker on mixed wording. When the guard steers instead of
blocking, the substitute tool is often not sensible, so block or ask a person. Recent work reports the same
caution about such probes (see the research log).

Each decision also shows every layer's contribution with the model's running guess, the individual neurons that
wrote the choice (always including the final layer) with the words their weights promote, a gradient-times-input
estimate next to every exact knock-out, and multi-turn traces where the tool's result is fed back.

A system-prompt rule is not an access control for this model. This is one small model and one prompt family; the
method, not the conclusion, is what generalises.

## How well does it recover known circuits?

GPT-2 small, 12 prompts per task, compared with the circuit each paper reports (numbers from `web/bundles/`,
regenerate with `scripts/bundles/build_demo.py`):

| Task (reference) | Reference components found | Edges following the paper's wiring | Components that keep about 90% of the behaviour |
|---|---|---|---|
| Indirect object (Wang et al. 2022) | 11 of 15 | 19 of 28 | 23 of 156 (30 before pruning) |
| Greater-than (Hanna et al. 2023) | 11 of 12 | 23 of 24 | 20 of 156 (24 before pruning) |

## Reading the results honestly

- **Attribution is a hypothesis.** Gradient scores can carry the wrong sign when attention saturates, and
  ablating one head is often compensated by others. That is why features are ranked by *exact ablation
  effect* and why each sweep includes a predicted-vs-measured table. In the indirect-object example, heads
  9.6 and 9.9 write most strongly toward the answer yet ablating either barely changes it.
- **A circuit is only as good as its faithfulness.** Every discovered circuit reports how much of the behaviour
  survives when everything outside it is corrupted, next to random component sets of the same size.
- **Direct attribution only sees the last step.** Heads that act through other heads (S-inhibition, induction,
  duplicate-token) are invisible to it and show up in exact head patching instead; compare the two views.
- **One prompt is an anecdote.** The corpus sweep reports how consistently each head matters across prompts.
- **Crosscoders report "no new latents" for small fine-tunes.** That is a finding, not a failure: a narrow edit
  re-writes existing concepts, which the shifted-latent ranking shows.
- **SAE features are a lossy basis.** The share of the metric carried by the SAE error term is reported per
  layer; positions where the SAE reconstructs poorly are masked.
- **Graph edges are total effects** through the real model (gradient × activation), not direct effects in a
  replacement model as in transcoder-based circuit tracing.
- **Token scores are checked, not assumed.** Integrated gradients reports its completeness error. It passes on
  GPT-2 and Pythia and fails on Gemma 3 and Qwen, where no baseline tried fixes it; there the default is an exact
  score instead: the change in the metric when the token is swapped for neutral words.
- **Neuronpedia labels are auto-generated** and can be wrong for a given prompt.
- **Black-box scores on Anthropic models** are answer frequencies over a handful of samples; differences
  below 1/n are noise.

## Repository layout

| Path | What lives there |
|---|---|
| `prism/` | The library: backend, methods, circuits, SAE features, streaming (`stream.py`), agents (`agent/`), server, MCP |
| `prism/core/`, `prism/studies/` | The parent interface (`Study`, `Story`, `Trace`, Ask) and every method as a registered study |
| `web/` | The app (`index.html`) and stand-alone pages (agents, journey, frontier, tiny, x-ray); `web/bundles/` holds every stored result the pages read |
| `scripts/` | Entry points that produce or check stored results, by purpose: `frontier/`, `bundles/`, `newest/`, `tiny/`, `checks/`, `gpu/`, `maintenance/` (index in `scripts/README.md`); `build_static.py` builds the site |
| `tests/` | `pytest -q`, about two minutes, no network |
| `docs/` | Research log (newest first), roadmap, scaling notes |
| `deploy/`, `Dockerfile` | Running it as a service |

## Development

```bash
pytest -q                          # 48 tests on tiny random GPT-2, Llama and Gemma models, including the Claude-planned agent loop against a scripted transport, no network needed
python scripts/bundles/build_demo.py       # regenerate web/bundles/ (downloads models, SAEs and WikiText-2; needs pyarrow)
python scripts/build_static.py     # dist/ static site
```

See [docs/ROADMAP.md](docs/ROADMAP.md) for the path from here to production scale and
[docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md) for the running survey of interpretability tooling that feeds it.
