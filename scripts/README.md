# scripts

Entry points that produce or check the stored results. Run from the repository root, e.g.
`python scripts/frontier/frontier_runs.py ...`. The site itself is built by `scripts/build_static.py`.

## frontier/

Models larger than memory, streamed layer by layer: investigations, causal traces, head paths.

| Script | What it does |
|---|---|
| `frontier_runs.py` | Frontier investigations stored as bundles |
| `head_paths_run.py` | Add a head-path test to a stored frontier run |

## bundles/

Build the stored results the app reads (web/bundles/*.json): sweeps, maps, studies, benchmarks.

| Script | What it does |
|---|---|
| `build_agent_ab.py` | Right call vs wrong call, side by side (web/bundles/agent_ab.json). |
| `build_agent_map.py` | Agent map bundle (web/bundles/agent_map.json) |
| `build_agent_trace.py` | Trace a small tool-calling model through a set of scenarios (web/bundles/agent-trace.json). |
| `build_analyst.py` | Run the analyst agent on stored examples and keep its trace with them. |
| `build_benchmark.py` | Gather the comparable numbers from every stored result into one benchmark table. |
| `build_claims.py` | Claims from the author's other transformer work, tested on real models here (web/bundles/claims.json). |
| `build_demo.py` | Precompute the demo bundles served by the static site (web/bundles/). |
| `build_depth_atlas.py` | Depth atlas |
| `build_fleet.py` | Health-probe every model that passes the self-check and store the side-by-side table. |
| `build_heads_ica.py` | Head finder (after HeadVis) and ICA lens (after ICA Lens), the two Neuronpedia features of 2026, on GPT-2 and… |
| `build_health.py` | Health-probe several models and store one bundle. |
| `build_journey.py` | From raw weights to a prediction to an RL environment, on one model (web/bundles/journey.json). |
| `build_layouts.py` | Layout-check large open models without their weights and store the table. |
| `build_models.py` | Check a list of open-weights models and store a result bundle (and optionally one example sweep each). |
| `build_moe_causal.py` | Causal audit and expert steering on Granite MoE; merged into moe_deep.json. |
| `build_moe_deep.py` | MoE deep dive on Granite |
| `build_rag_trace.py` | Retrieval trace |
| `build_raw_big.py` | Raw weights of models too big to load here, read over HTTP range requests (web/bundles/raw_big.json). |
| `build_reader.py` | Train an activation reader on agent models and store one bundle. |
| `build_router_map.py` | Router lens for the map |
| `build_routing.py` | Router measures from the MoE literature on every MoE model that fits; merged into moe_deep.json. |
| `build_study.py` | Run the head-role study on several models and store one bundle. |
| `build_toolmap.py` | Map every tool call to its equation on several chat models and store one bundle. |
| `build_tuning.py` | Trace LoRA fine-tuning and reinforcement learning on a tool-choice task and store one bundle. |

## newest/

Raw-weight reads of newly released models (HTTP range reads of checkpoint headers and tensors).

| Script | What it does |
|---|---|
| `build_qwen35b.py` | Two 35B mixtures of experts read from their raw weights |
| `newest_big_routers.py` | Router anatomy of the largest new mixture-of-experts models, read from the weights by HTTP range requests. |
| `newest_census.py` | Newest models |
| `newest_dec04.py` | Newest models, 2026-12-04 |
| `newest_flung.py` | Newest models, Dec 5 2026 |
| `newest_infix_twins.py` | InfiX-V1 (211B, 288 experts) |
| `newest_looped.py` | Newest models, Dec 2026 |
| `newest_looped_control.py` | Control for the looped-LFM3 finding |
| `newest_olmicro.py` | Newest models, Dec 2026 |
| `newest_olmicro_bound.py` | Olmicro |
| `qwen35b_routers.py` | Follow-up to build_qwen35b.py |
| `validate_router_read.py` | Does reading a router through the embedding predict real routing? (web/bundles/router_read_check.json) |

## tiny/

The tiny agent trained from scratch, its neuron atlas and transcoders.

| Script | What it does |
|---|---|
| `build_neuron_atlas.py` | Neuron atlas for the tiny agent |
| `build_tiny_agent.py` | Build the tiny inbox agent end to end and store every number in web/bundles/tiny_agent.json. |
| `build_tiny_transcoders.py` | Transcoders for the tiny agent |
| `tiny_agent_baselines.py` | Existing small open models on the same inbox world, prompted with instructions and worked examples (no training). |
| `tiny_shortcut_fix.py` | Fixing a shortcut the X-ray found, and checking the fix by measurement. |

## checks/

Node scripts that re-run the in-browser engines against stored results.

| Script | What it does |
|---|---|
| `check_attribution.js` | Whole-run attribution on the X-ray page (XrayEngine.attribute), tested by switching single features off at single… |
| `check_feature_circuits.js` | Does the feature circuit on the X-ray page predict what switching features off does? Writes… |
| `check_tiny_engine.js` | Check that web/tiny_engine.js answers exactly like the 8-bit Python model on stored test prompts. |
| `check_xray_engine.js` | The X-ray engine must answer exactly like the checked engine, and its split of a logit gap must add up exactly. |
| `word_deletion_study.js` | Which words does the tiny agent's routing decision rest on, and does the X-ray trace know? For each held-out email (the… |

## gpu/

Launch and collect Kaggle GPU jobs (jobs/ holds the job bodies).

| Script | What it does |
|---|---|
| `gpu_kaggle.py` | Run a Prism job on a free Kaggle GPU notebook and bring the results back. |
| `gpu_launch.py` | Start a Kaggle GPU job without waiting, or collect finished ones. |

## maintenance/

One-off migrations of stored bundles, and the scale benchmark.

| Script | What it does |
|---|---|
| `bench_scale.py` | Prism at scale, measured |
| `patch_attribution.py` | Add the attribution suite to stored sweep bundles that lack it (one model in memory at a time). |
| `patch_bundles.py` | Add fields introduced after a bundle was computed, without recomputing the whole sweep. |
| `patch_internals.py` | Add head internals and residual geometry to stored sweep bundles (one model in memory at a time). |
