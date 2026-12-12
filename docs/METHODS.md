# Prism's methods, grouped by the question they answer

Every method belongs to one of three kinds:

- **Exact**: a split that adds up to the model's own number.
- **Measured**: something in the model is changed and the effect is observed.
- **Approximate**: a fast estimate. Each approximation is graded against a measured counterpart where Prism has one.

The App tab column names the tab where each method appears.

## 1. Where does the answer form? (reading the residual stream)

| Method | Code | Kind | App tab |
|---|---|---|---|
| Logit lens | `methods.logit_lens` | approximate (a readout, no intervention) | Trace, Views |
| **Tuned lens** (Belrose et al. 2023) | `tunedlens` | approximate (a readout through a trained per-layer translator) | Trace |
| **Patchscope**, token identity (Ghandeharioun et al. 2024) | `newer.patchscope` | measured (the state is moved into another prompt), read as an interpretation | Trace |
| Residual geometry, head internals | `internals` | exact | Map |
| Depth reader across models | `reader` | approximate (a trained probe) | Compare |

## 2. Who wrote the answer? (exact splits)

| Method | Code | Kind | App tab |
|---|---|---|---|
| Direct logit attribution: every head, MLP and neuron | `methods.direct_logit_attribution` | exact, given the frozen final norm | Map, Views (waterfall) |
| Router margin split (mixture of experts) | `moe`, `moe_deep` | exact | Experts |
| Streamed split on models larger than memory | `stream.StreamedModel.credit` | exact, given the frozen final norm | Investigator |

## 3. Which input words matter?

| Method | Code | Kind | App tab |
|---|---|---|---|
| Token replacement | `methods.token_replacement` | measured | Trace |
| Integrated gradients | `methods.input_attribution` | approximate (completeness checked) | Trace |
| Five attribution methods plus a deletion test | `attribution.attribution_suite` | approximate, graded by measured swaps | Attribution |
| Occlusion on hosted models | `blackbox.occlusion` | measured, from outside the model | Black-box |

## 4. Does a part cause the answer? (interventions)

| Method | Code | Kind | App tab |
|---|---|---|---|
| Activation patching, per position and layer | `methods.activation_patching` | measured | Trace |
| Exact head patching | `methods.head_patching` | measured | Trace |
| Switch-offs, dose-response | `methods.intervene`, `methods.dose_response` | measured | Investigator |
| Causal trace and head swaps on frontier models | `agent.frontier` | measured | Investigator |
| Steering along a concept direction | `probe.concept_direction` | measured | Concepts |

## 5. Fast estimates of interventions

| Method | Code | Kind | App tab |
|---|---|---|---|
| Attribution patching (AtP) | `methods.activation_patching` | approximate, graded by exact head patching | Trace |
| **AtP\* with GradDrop** (Kramár et al. 2024) | `newer.atp_star` | approximate, graded by exact head patching | Trace |
| Edge attribution patching with integrated gradients | `circuit.edge_attribution` | approximate, checked by faithfulness | Circuit |

## 6. Circuits

| Method | Code | Kind | App tab |
|---|---|---|---|
| Circuit discovery, faithfulness, stability | `circuit` | measured faithfulness | Circuit |
| Task-level circuits against published ones | `circuit.corpus_circuit`, `prism bench` | measured | Models |

## 7. Features, directions and roles

| Method | Code | Kind | App tab |
|---|---|---|---|
| Sparse autoencoder feature attribution | `sae.feature_attribution` | approximate (integrated gradients over features) | Trace |
| Independent component lens | `icalens` | unsupervised | Concepts |
| Concept directions | `probe` | measured on held-out prompts | Concepts |
| Head roles on random repeated tokens | `atlas` | measured attention | Atlas |
| Roles and credits across 40 prompts | `study` | measured with intervals | Study |

## 8. Is the model sound, and what changed in training?

| Method | Code | Kind | App tab |
|---|---|---|---|
| Self-check: do the pieces add up? | `prism check`, `compat` | exact | Models |
| Health probe | `health` | measured | Health |
| Weight, activation and feature diffs | `diff`, `crosscoder` | exact differences; cause not shown | Training diff |
| LoRA and RL, step by step | `tuning` | measured on held-out requests | Training diff |

## 9. Agents and tool calls

| Method | Code | Kind | App tab |
|---|---|---|---|
| Tool-call decision traced by layer | `toolmap` | measured knock-outs | Agent trace |
| Multi-step runs | `agentmap` | recorded | Agent map |
| Analyst and investigator agents | `agent.analyst`, `agent.loop` | each claim tested by switch-off | Investigator |
| Council of judges | `judge` | citations checked | Council |
| Runs as traces (OpenTelemetry GenAI spans) with per-step readings from inside the model | `core.trace` | recorded; readings as labelled per field | agents.html |
| Agent studies: decision depth, why, plan vs action, argument provenance, hesitancy, loops, rule A/B | `studies.agent` | measured (removal of each sentence or earlier result) or read, as labelled per study | agents.html, Ask |
| **Tool-decision geometry**: call direction, which-tool subspace, angle between them, probes, participation ratio, effective rank, TwoNN, turning angle | `geometry` | read; then measured by removing or adding the direction against random directions of the same size | agents.html (Geometry) |

Every method above is also a `prism.core.Study` that tells its result as a story (`docs/ARCHITECTURE.md`); `prism ask` routes a question to them.

## What the three newest methods showed

Results are stored in `web/bundles/newer_methods.json`. Rebuild them with `python scripts/bundles/build_newer_methods.py`.

- **AtP\*, graded against exact patching of every head.** On all 16 stored examples (11 models, 104 to 512 heads), rank the heads by the estimate, check them exactly in that order, and count the checks until every head that moves at least 5% of the gap has been checked.
  - With GradDrop that count is smaller on 11 examples, larger on 1 (Pythia-70m: 27 → 34) and the same on 4.
  - The largest savings: Llama 3.2 1B 322 → 78 of 512, Granite MoE recall 143 → 44 of 384, gemma-3-270m 59 → 34 of 72, GPT-2 recall 34 → 22 of 144.
  - Overall rank agreement barely moves (Spearman 0.67 to 0.97 for AtP, about the same with GradDrop). The gain is in finding the large heads, not the ranking as a whole.
  - Cost: one extra backward pass per layer.
- **Patchscope.** The token-identity patchscope reads the word at the position (what the state is about), not the next word.
  - It reads back the current word in the first 38–54% of the layers on the 12 examples from models other than GPT-2 and Pythia. On GPT-2 it does so in only the first 1–3 layers, or not at all.
  - On Gemma 3 1B the logit lens then finds the answer on top from layer 17 of 26; the current word stopped being readable at layer 11 or 12.
  - It brings the answer into its top 10 only once (Gemma 1B, opposites, layer 14).
  - On GPT-2 and Pythia-70m it mostly repeats the last example in its prompt, so it is not informative on models that small.
- **Tuned lens, graded against the logit lens and against activation patching.** One translator per layer (`h + hW + b`, starting at zero so it begins as the logit lens), trained for 200 steps on 4,096 tokens of WikiText-2 and graded on 1,024 held-out tokens. Stored in `web/bundles/tuned_lens.json`; rebuild with `python scripts/bundles/build_tuned_lens.py`.
  - It is closer to the model's final distribution (lower KL) at 230 of 232 layers across 11 models. The two exceptions are the last layer of each Gemma model.
  - Agreement with the final top word at the last layer rises on 9 models and falls on the two Gemma models (0.584 → 0.575 and 0.65 → 0.605).
  - Its depth curve follows the measured activation-patching curve more closely on 14 of 16 examples (median Pearson r 0.76 → 0.87). The two where it does worse: Pythia-70m indirect object (0.28 → 0.20) and Gemma 1B capital (0.96 → 0.92).
  - It is still a readout: it says what the state looks like, not what the model uses. Patching is the measurement it is graded against.
