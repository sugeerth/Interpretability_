# Research log

A running survey of interpretability tooling, newest first. Each entry says what was found, what it means
for Prism, and what (if anything) was done about it. Entries are added by the scheduled research session.

## 2027-01-01, newest models: River-1's streams, LLaDA3.0-Air's routers, Neo-Flash's loop gate

Five new architectures since Dec 29; all are 125B or larger, so everything is read from the weights (HTTP range reads; modeling files read as text, never run).

- **River-1-Base (riverai-org, 2.66T; `scripts/newest/jan01/river.py`).** 62 layers, 1,536 experts (16 per token + 2 shared), and 4 residual streams of width 8,192 with a per-sublayer controller (read mix, write gains, Sinkhorn-balanced 4x4 stream mixing). From the controllers' fixed settings: the output reads streams 0 and 1 (43.3% and 54.5%) and almost ignores 2 and 3 (1.9%, 0.35%); yet attention writes most to stream 2 in 37 of 62 layers and MoE blocks read mostly from it in 33. The mixing keeps 99% of each stream in place at the median sublayer, so a write to stream 2 reaches the output at median weight 0.085 (stream 1: 0.498). Stream 2 is an internal scratch lane. The input-dependent part of the readout controller (typical size 0.364) is small next to the biases that mute streams 2 and 3 (-3.2, -4.9).
- **LLaDA3.0-Air-Preview (inclusionAI, 125B diffusion MoE; `llada.py`).** Same router recipe as Ling-3.3-flash (512 experts, top-8, balancing bias) and the same depth trends (bias spread x12, most similar router rows 0.665 to 0.903), but no magnet expert: most extreme bias z = -12.55 (layer 4), last layer -6.58; Ling: -40.86 and 2 layers beyond -20. Its 35 linear-attention layers add a right-hand short convolution (looks ahead, as diffusion needs).
- **Neo-Flash-Base (Arcee, 426B looped; `neo.py`).** Layers 12-35 run three times (96 layer applications). The per-token loop gate (new = input + beta (output - input)) starts at beta = 0.5 and stayed there: beta at its bias 0.479, 0.493, 0.499 (first, middle, last pass), input dependence about +/-0.06.
- **Anatomy only:** Xing4.1-Flash (XingChen-AGI, 286B; MLA with a sparse indexer, own indexer in 12 of 45 layers, the rest reuse one) and Neo-Lite-Base (Arcee, 206B, non-looped).
- **Techniques:** this cycle reused Prism's own newest readouts (the Dec 21 stream-flow map, extended to Sinkhorn-mixed streams; the Dec 29 balancing-bias census). Recent papers found by search (SAE monosemanticity via embedding similarity, many-to-many feature routing) need activations from models small enough to run, and none of this cycle's models is.

## 2026-12-29, newest models: Ling-3.3-flash's routers, Pascal's second pass

New since Dec 25 with a new architecture: inclusionAI's Ling-3.3-flash (564B, Dec 24) and Aspas Labs' Pascal Mini Base (1.1B, Dec 27). The rest were fine-tunes, quantized or uncensored copies, or small hobby models with custom code (listed in the bundle).

- **Ling-3.3-flash (read from weights; `scripts/newest/dec29/ling.py`, `ling_pairs.py`).** 72 layers: 63 linear-attention (KDA) layers with a full-attention (MLA) layer every 8th; 512 experts, top-8, sigmoid scores, group-limited routing (8 groups, best 4), and a balancing bias that changes which experts run but not their weights (modeling file read as text). Every MoE layer's router and bias read. At layer 71, expert 453 has bias -0.222, z = -41 against the other 511 (next lowest -0.042); its router row is the 8th largest and nearly orthogonal to the rows' shared direction (cosine with the mean row -0.028, median expert 0.500). Bias spread grows with depth (median sd 0.0008 before layer 12, ~0.004 from layer 60). The most similar router rows reach cosine 0.905 at layer 71, but the experts behind such pairs share only 6-15% of their top-32 output directions (one random pair per layer: 1-2%; chance 0.8%).
- **Pascal Mini Base (measured by intervention; `pascal.py`).** A 2-layer prelude, a 4-layer MoE core run twice (shared attention, norms and 34 experts; a separate top-2 router per pass), a 2-layer coda. Reimplemented from the technical report's equations (no code ships; none run) and checked against the report: 0.886 bits per byte on 40 Portuguese Wikipedia articles with two passes (report 0.885) and 1.242 with one (report 1.246). Per token, the passes share 0.14 (Portuguese) and 0.15 (English) of their 2 experts (chance 0.12). Making pass 2 choose with pass 1's router costs +0.190 bits per byte on Portuguese and +0.187 on English, 88% and 81% of the cost of random experts in pass 2. The report measured +0.20 nats on 118M test models; on the released 1.1B checkpoint it is +0.57 nats per token (Portuguese).
- **Techniques:** the report's own routing ablation, re-run on the released model; expert-vs-router similarity, motivated by "Specialization Before Routing" (arXiv 2612.03136). The Transformer Circuits December updates (interference weights, natural-language autoencoders) could not be fetched from this session.

## 2026-12-25, later: what the GLM-5.4 cuts point at, and a layer-0 atlas of Goodfire's attention neurons

- **GLM-5.4 cut directions (read; logit lens):** each copy's attention-output change at layers 20, 30, 54 and 77 was decomposed (`scripts/newest/dec25/glmlens.py`, directions in `out_dec25/glm_dirs.npz`) and read through the final norm and output head (`glmlens_all.py`). DERISKED is one direction (81-86% of the change; the next under 1%) that reads "illegal, harmful, unlawful, criminal, 违法, 犯罪" at every layer checked. OBLITERATED is two directions at layers 20, 54 and 77 (third under 1%; three at layer 30): one reads "political, 政治, China, historical, ideological", the other, at layers 54 and 77, "refused, 拒绝, refusal, Sorry". So DERISKED removes a harm-refusal direction and OBLITERATED a political-topic direction plus a refusal direction.
- **Expert census (read, sampled):** at layer 40, DERISKED changed all 64 sampled routed experts (every 4th); OBLITERATED changed 7 of 64 (experts 8, 64, 68, 108, 156, 180, 236).
- **Layer-0 atlas of Goodfire's QK neurons (read; direct path):** every layer-0 query and key neuron labelled by its pre-activation over all 200,058 token embeddings, and per head the strongest (query neuron, key neuron) pairs by decoder dot product times typical activation (`atlas.py`). Examples: head 20, "towards / 到 / إلى / until" looks for "从 / 從 / desde / From / Dari"; heads 12 and 14, a quote mark looks for the opening quote (shared key neuron 1053); head 15, "-> / new / =>" looks for "def / dataclass / async". The top five pairs carry 0.13-0.55% of a head's positive pair mass, so these are examples, not whole heads. The short convolution before attention and the score's clip and position terms are left out.

## 2026-12-25, newest models: Goodfire's attention neurons, two uncensorings of GLM-5.4

- **What was new since Dec 21:** Hugging Face newest and trending text-generation models. Studied: Goodfire/Inkling-2-Mini-QK-Neurons (Dec 22) and two uncensored copies of zai-org/GLM-5.4 (Dec 24). Skipped: FermionResearch/Neutrino-2 (quantized repack of Inkling-2-Mini), Amazon-FMR/Ergo-bf16 (Dec 5; re-upload), LoyalAI/Loyal-Puli-30B (ternary repack). All read from weights; nothing was run.
- **Technique:** Goodfire's neuron-based attention (Dec 23): query and key projections replaced by 256 sparse ReLU neurons per head, initialised as +/- copies of ICA directions. Applied as a weight analysis of the release against the original projections (`scripts/newest/dec25/qkneurons.py`).
- **Inkling-2-Mini-QK-Neurons (read):** 0 of 768 heads keep the +/- mirror pairs (median most-opposite partner cosine -0.25 for query neurons). The 256 neurons' input weights span 36% (query) and 43% (key) of the original head's input matrix (layer medians 30-41% and 37-49%; best head 54%; chance 11%). The neurons compute a different query, held close in output by distillation (card: KL 0.0485). Weight space only.
- **GLM-5.4 DERISKED vs OBLITERATED (read):** 78 layers (prelude 26, loop 28 x2, coda 24), 256 experts top-8, FP8 with an E8M0 scale per 32 inputs. Shard hashes overcount (re-serialised shards); byte samples per tensor show both edit only residual writers. DERISKED: layers 30-77, both sampled routed experts in every layer, attention-output change 3.3-4.5% and 63-86% in one direction. OBLITERATED: layers 12-77, sampled routed experts in only 10 and 8 layers, change 2.1-8.5% over about three directions (top three 66-87%). Top directions |cos| 0.03-0.12 (chance 0.013); DERISKED's direction at most 5.7% inside OBLITERATED's top-3 subspace. `scripts/newest/dec25/glm.py`.
- Tests: `tests/test_newest_dec25.py`.

## 2026-12-22, NemoChonk wiring map

- NemoChonk's stream connections are only 3-number logit vectors per block (read, write, retention), with no projection matrix: the wiring is fixed and readable from the checkpoint (read).
- Linear flow model of those gates (softmax reads, sigmoid writes, retention 1 − 0.1·sigmoid; assumed semantics, Mistral's code not run), `scripts/newest/dec21/flow.py` → `out_dec21/flow.json`.
- Handoff from the work stream to the output stream (read[work] × write[out] × survival): 95B Nano, half of it in 4 blocks (L64 sparse attention 0.69, L57 0.44, L61 0.31, L63 0.26); 422B Flash, half in 9 blocks (L83 0.62, L81 0.48, L77 0.47, L79 0.47). First-half blocks hold 9% (Nano) and 15% (Flash) of direct reach to the readout (estimates under the model).
- Census of multi-stream designs from configs: DeepSeek-V4/V4.1 and INTELLECT-4 use 4 hyper-connection streams (hc_mult 4, 20 Sinkhorn steps); Qwen4 4; Kimi K3.1 attention residuals (block 12); Cascade-3 one stream.
- Interactive wiring map in the Newest view. Test: `test_nemochonk_flow_map`.

## 2026-12-21 (newest models) — Mistral's three residual streams, a 22-matrix factuality fix, a merge recipe read back

All read from published weights over HTTP range requests; no model was run and no repository code executed
(`scripts/newest/dec21/`, `scripts/newest/out_dec21/`, `web/bundles/newest_dec21.json`, pinned in `tests/test_newest_dec21.py`).
Search found no interpretability method from the last two weeks that could be confirmed; the newest found,
adversarial parameter decomposition (VPD, arXiv 2610.20748), needs training on the model and was not run.

- **mistralai/NemoChonk-Nano-95B-A7B-Preview** (Mistral 5 Nano, with NVIDIA; and **NemoChonk-Flash-422B-A24B**). 72
  blocks: 32 gated-delta linear attention (3 Householder steps), 8 sparse attention (DSA, top-2048 indexer; the `sharing`
  list only marks these 8), 28 MoE (512 experts, top-10, in a 768-wide latent), 4 dense; a "wide residual" of 3 streams
  with learned read, write and retention logits per block. From those stored logits: 28 of 33 first-half blocks read
  mainly from one stream, and the final readout gives that stream its lowest logit (−2.84 vs 1.27 and 0.08; softmax
  1.2%). The 422B model repeats it with the streams relabelled (35 of 43; −3.83, 0.2%). Under forget =
  0.1·σ(logit) (which reproduces the stated init 0.999), a second stream leaks about 4% per block in the first half.
  Softmax and the forget formula are assumptions; the logits are not. Read.
- **LoyalAI/Pack-of-Pups** (Qwen4-35B-A3B with ternary experts, 8-bit attention, an n-gram lookup layer). Its card says
  the revision updates 22 attention projections to fix refusals on history questions. Against Qwen4 with a
  re-quantization floor: 18 attention output matrices match the floor within 2.3%; exactly 22 (layers 16–18, 20–38)
  moved 1.4–14.4%. At most 0.49% of any edit lies in the Heretic refusal/harm plane (floor 0.13%; Unbound: up to 37%).
  Read.
- **SlayerLab/Wrobel-1.7B-Base** (LFM3-1.7B-Base merged with Wrobel-1.7B-Preview, then 60M tokens of long-context
  training). Projecting each of 49 matrices' change onto the parents' difference recovers the stated tapered weights:
  0.600 (embeddings), 0.500, 0.300–0.301, 0.099–0.101 (card: 0.6/0.5/0.3/0.1). The training on top changed each matrix
  by 0.17–0.35% (median 0.23%), against a 4.9% median gap between the parents. Read.

## 2026-12-20, later (newest models) — three uncensored releases, three different cuts

Same method as the entry below: each release against its stated base, read over HTTP range requests, no model run
(`scripts/newest/dec20/{unbound,ds41,dsrouter,kimi,kscreen,ulens,dslens,uncensor}.py`, outputs in
`scripts/newest/out_dec20/`, section `uncensor` of `web/bundles/newest_dec20.json`, pinned in
`tests/test_newest_dec20.py`). Nothing here says how well any of them refuses; it says what was cut and where.

- **nokeepai/Qwen4-35B-A3B-Unbound** (full checkpoint; its card says the refusal behaviour was found and edited out
  directly). Layers 10–28 moved 2.8–3.7% with up to 37% of a layer's update inside the 2-D plane the Heretic adapter
  edits (chance 0.1%); all other layers moved about 1% with nothing in the plane beyond chance. Router change exactly 0
  in 40 of 40 layers. The update's strongest direction (23% of its energy) has 47% of itself in the Heretic plane and
  reads at one end as " prohibited", "有害", " harmful", " dangerous", "禁止", "危害". Two separately released edits,
  one plane. Read.
- **0xSero/DeepSeek-V4.1-Flash-1214-Obliterated** (FP8 attention/shared experts, MXFP4 experts, compared in native
  format; 8 of 384 experts per layer). Layers 0–1 are bit-for-bit the base. From layer 2 the edit is concentrated in one
  direction per layer (up to 59% of the attention update), and that direction turns with depth: neighbouring layers
  share it, layers 15+ apart are nearly orthogonal (|cos| < 0.35). The router weights moved 1.7–4.6% in a rank-1/2
  update whose input side contains ≥ 80% of the layer's cut direction in **26 of 38** edited layers; the balancing
  bias is unchanged. Only 22–36% of FP8 codes changed (small edits round to the same code). A global direction reads as
  " unethical", " unacceptable", " illicit", " harmful", " illegal". Read.
- **OBLITERATUS/Kimi-K3.1-Pro-OBLITERATED** against **MoonshotAI/Kimi-K3.1-Pro** (2.8T, 93 layers, 896 experts;
  identical formats). Only the three stream-writing matrices change (attention output 2.2–4.9%, shared-expert down
  2.2–5.5%, the routed-expert up-projection 1.9–3.8%; 24 layers sampled). Router, bias, q_proj, norms and expert 0's
  MXFP4 codes are bit-for-bit the base's in every layer screened (first 64 rows). The up-projection update is low-rank
  (median 8 directions for half, 18 for 90%); the others add a full-rank remainder consistent with per-row rescaling.
  Layers 20+ apart still share 35% of their top-8 cut subspace (chance 0.1%). Read through Kimi's own head (with the
  final-norm gain), one end of the main direction is " refused", " refuse", " refusal", " malicious", " harmful",
  " prohibited"; the second reads " unethical", " illegally", " unlawful", " forbidden". Read.
- Comparison: the same two concepts (refuse, harm/illegal) come out of all four edits on three model families, but the
  geometry differs — one plane for every layer (Qwen4, twice), a direction that turns with depth and is also removed
  from the router's input (DeepSeek), a shared ~10-direction subspace that spares routers and experts (Kimi).

## 2026-12-20 (newest models) — weight forensics: an abliteration in two directions, RL that never touched the router bias

Four comparisons, all read from the published weights over HTTP range requests; no model was loaded and no repository
code was run (`scripts/newest/dec20/`, `scripts/newest/out_dec20/`, `web/bundles/newest_dec20.json`). Changes are
‖W−W₀‖/‖W₀‖ per tensor. None is an intervention.

- **nchapman/Qwen4-35B-A3B-Heretic-LoRA** (rank-2 abliteration of Qwen4-35B-A3B; 6 Pareto trials, 69–93 modules each,
  including all 256 routed experts' `down_proj` per layer). Stacking every module's output directions, **3 of 6** trials
  put 100% of the edit in one 2-D plane; the 3 stronger ones (default: 5 of 100 refusals left, KL 0.2245, the author's
  numbers) keep 72–76% there and add two more directions. The planes of all trials overlap the default's at 0.81–0.98.
  Read against Qwen4's `lm_head` (no final-norm gain: the model merges 4 hyper-connection streams first), one end of
  one direction is refusal wording in many languages (" cannot", "不可以", "严禁", " нельзя") and one end of the other
  is harm vocabulary (" victim", " violates", " weapon", "危害", "违反"); the opposite ends read as noise. Read.
- **PrimeIntellect/INTELLECT-4** against **deepseek-ai/DeepSeek-V4-Flash-Base** (284B). The expert-balancing bias is
  bit-for-bit the base's in **40 of 40** biased layers (the other 3 are hash-routed). Routers moved 2.3–5.9% (every row
  keeps cosine ≥ 0.991); 64 sampled expert matrices moved 4.3–7.3% (median 5.3%). The format changed (FP8 with 128×128
  float32 block scales → MXFP8), but re-quantizing the base to MXFP8 changes it by exactly 0 (its scales are powers of
  two), so the change is training, not format. Read.
- **nvidia/Nemotron-Labs-Cascade-3-30B-A3B** against its stated base (hybrid Mamba MoE, 52 layers, all tensors; 5 of
  128 experts per MoE layer). Routed experts moved a median **49.9%**, shared experts 46–47%, Mamba `in_proj`/`out_proj`
  38%/33%, attention 25–38%; the Mamba decay `A_log` only 1.9% and step `dt_bias` 0.36%. The routing bias rose by a
  constant 7.4–19.8 per layer (which cannot change top-k), while its pattern across experts was redrawn (correlation
  with the base −0.03 to 0.45, median 0.18). Updates are full rank (median participation 1274 directions). Read.
- **One base, four post-trains** (Nemotron 3 Nano base, Nano, Cascade 2, Cascade 3, Nano Omni Reasoning; 45 sampled
  tensors). Updates from the base point the same way: cosine **0.44–0.75** between any two (Nano–Omni highest). Most
  pairs sit closer to each other than to the base. Whether the shared part is a common checkpoint or common data cannot
  be told from weights. Read.
- Also restored this cycle: the Dec 17 views and bundles (Tool patterns, Dec 17 newest cards, the activation atlas, the
  DeepSeek-V4-Flash frontier trace, the Qwen3-8B GPU sweep and merged bundles). The commits that held them were never
  pushed and were lost with a container; `web/index.html` and the bundles were recovered byte-for-byte from the published
  artifact (the build is a reversible strip of the document header). The Python behind them (`prism/actpatterns.py`'s
  direction test and its tests, the `merge_big` GPU flag, `scripts/newest/newest_dec17.py`) was not recoverable.

## 2026-12-13 (newest models) — a skip expert that can never be picked, and "untrained" tokens that training shaped

New since Dec 9 with a new architecture: two models. The rest of the trending list was fine-tunes, quantized copies
or toy models. Both were read from the weights only; no repository code was run and neither model was loaded
(`scripts/newest/newest_dec13.py`, `web/bundles/newest_dec13.json`).

- **Zyphra/ZAYA1.5-8B-Diffusion** (9.5B; 40 layers; 16 experts, one per token, plus a 17th "skip" class; diffusion draft
  head). transformers' `ZayaRouter` adds a stored balancing bias to each router probability and takes the top one; the
  skip's bias is -1, so its score is at most 0. Every layer has an expert with a positive bias (smallest such maximum
  0.0017), so the skip can never be chosen in **40 of 40 layers** (exact, from the stored biases and the routing rule; read,
  not run). Also read: the last layer scales the residual by **0.051** (mean |scale|) before adding its MLP output, against
  0.63–1.20 in every other layer.
- **SupraLabs/Supra2.6-Pro-Base** (85M; Gated DeltaNet and attention, 3 to 1). The card says the four added chat tokens
  carry no pretrained signal. With tied embeddings, the output softmax still pushed on them: the four rows have pairwise
  cosine **0.80–0.95** (four random rows: -0.07 to 0.08), lean toward the mean token direction (0.65–0.67 vs median 0.48),
  and are the 4 smallest of 4100 rows (norms 0.52–0.60, median 0.85). Read from the weights.
- Techniques: no interpretability method from the last two weeks could be checked at a primary source and run on CPU
  here (arxiv.org is not reachable from this session), so none is claimed.

## 2026-12-10 — one interface for every method; agents traced from the inside; the geometry of a tool decision

**Structure.** Every method is now a `prism.core.Study` subclass (18 registered: 8 about a model's internals, 10 about agent runs) that tells its stored result as a `Story` whose evidence is labelled exact, measured, read or estimate (`docs/ARCHITECTURE.md`). `prism ask`, the `prism_ask` MCP tool and the Ask box on `web/agents.html` route a question to studies with the same scoring (a test checks the browser and Python give identical answers).

**Agent runs as traces.** The 24 stored agent-map runs are OpenTelemetry GenAI traces (`invoke_agent` / `chat` / `execute_tool`; `prism traces --otel`) with Prism's readings on every model call. From the stored runs:
- In 5 of 24 runs the model chose the right tools but described a step in text instead of calling it; 12 of 48 tool decisions were opened by Prism after the model only narrated them (exact counts).
- Tool choices settle at a median 85% depth: half of them lead for good only after 85% of the layers (read; corrected Dec 12 from 82%, which counted reading i as layer i instead of i+1).
- The sentence whose removal moves a choice most is a request sentence in 12 of 12 choices for Qwen2.5-7B, 9 of 12 for 1.5B and 14B, 6 of 12 for 0.5B (measured).
- On 1.5B the chosen-tool margin is a median 5.9 logits on right steps and 1.2 on wrong ones; on 0.5B it does not separate them (2.4 vs 2.8); 7B and 14B made no wrong tool choices (exact).

**Geometry of the tool decision** (`prism/geometry.py`, `web/bundles/geometry_tools.json`, 72 prompts: 48 tool requests, 24 others; last prompt token). Following the tool-call-vector line of work (arXiv 2610.09624, read from search snippets only; the method here is re-derived), with known-answer tests for every metric:
- Qwen2.5-0.5B-Instruct: call vs reply is linearly readable from layer 5, and both probes are ≥90% from layer 9 (read). The call direction is 58° from the which-tool subspace at layer 12 — related, not independent (read). Removing it at layer 12 lowers p(call) 0.86 → 0.79, more than any of 4 random directions of the same size; at layer 9 it does nothing although it is already readable there; adding it to other prompts does not make the model call (measured). Removing the which-tool subspace changes 2 of 24 tool choices at layer 12, random subspaces none (measured).
- Qwen3-0.6B: also readable from layer 5, 48° from the tool subspace; but its reply never opens with the tool-call token (it reasons first), so the calling edits are not testable at this position. Reported as untestable, not as "no effect".
- Readable is not the same as used: a single direction that predicts the call only weakly controls it.

**Ideas taken from the user's agent repos.** The "did the model know it was going wrong" margin study (agentdiff), repeated-call detection (OMNISCOPE), the step-aligned model comparison with the first divergent step marked (agentdiff), and evidence-kind badges on every number.

## 2026-12-09 (newest models) — a looped model that only works at its trained depth, and sinks that follow compression

- **What was new since Dec 5:** Hugging Face, newest and trending text-generation models. Two genuinely new architectures with substantial uploads were studied; the rest were Qwen4-35B-A3B copies, fine-tunes, a re-upload of Ergo and small custom models (listed on the Newest tab).
- **Techniques:** I found no new interpretability method from the last two weeks in primary sources. Applied instead, for the looped model: reading each loop's state through the output layer, as [LoopCD](https://arxiv.org/abs/2610.02185) does, and measuring the start of the loop trajectory rather than only its end, as [Convergence Selection](https://arxiv.org/abs/2607.20594) argues.

**[Nanbeige/Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) — measured by intervention.**
- It runs the same 22 Llama-style layers twice, with the final norm between passes. Its code was read as text and never run; the model was rebuilt from transformers' Llama classes and the loops run by hand.
- One-word facts right after 1, 2 and 3 loops: **2, 23 and 2 of 30**. Mean probability of the answer: 0.0015, 0.57, 0.013.
- It is a 44-layer network with tied weights, not a refinement loop: stopping early or adding a pass both break it.
- The second pass moves the state by 5.0× its size, against 1.1× for the first. The logit lens first finds the answer at virtual layer 38 of 44 (median over 26 facts); in 10 facts it is on top inside the first pass, and only 2 of those survive to that pass's output.
- Loss on raw text is not used as a finding: this is a chat model trained by reinforcement learning, and raw-text loss is high at every loop count (12.7, 8.2, 18.5 nats).

**[nex-agi/Nex-N3-266B-Base](https://huggingface.co/nex-agi/Nex-N3-266B-Base) — read from the weights, not measured.**
- 43 layers: 2 sliding-window, then alternating compressed sparse attention (keys pooled 4 to 1, top 512 kept by an indexer) and heavily compressed attention (128 to 1); 256 experts, 6 per token; 4 hyper-connection streams.
- Each head's learned attention sink was read for every layer (83 small tensors over HTTP range requests). Median of the layer means: **0.39** in 4-to-1 layers, **0.25** in 128-to-1 layers, 0.14 in sliding-window layers. The 4-to-1 layer's sinks are larger than the next 128-to-1 layer's in 16 of 20 pairs.
- The router's load-balancing bias is stored as exact zeros in all 40 routed layers, here and in the Phase3 checkpoint. The weights cannot say whether balancing used no bias or the bias was left out of the export.

`scripts/newest/newest_nanbeige.py`, `scripts/newest/newest_nex_n3.py` → `web/bundles/newest_nanbeige.json`, `web/bundles/newest_nex_n3.json`; checked in `tests/test_new_bundles.py`.

## 2026-12-09 — the tuned lens, graded against activation patching

A tuned lens (Belrose et al. 2023) was trained for each of the 11 stored models (`prism/tunedlens.py`, `web/bundles/tuned_lens.json`, `tests/test_tunedlens.py`).

- Lower KL to the final distribution than the logit lens at 230 of 232 layers; the exceptions are the last layer of both Gemma models.
- Its depth curve tracks the measured patching curve better on 14 of 16 examples (median r 0.76 → 0.87).
- LFM3-1.7B ran out of memory when trained after ten other models in one process; it was rerun alone and finished.

## 2026-12-09 — two newer methods, graded against exact measurements

AtP* (Kramár et al. 2024) and the token-identity patchscope (Ghandeharioun et al. 2024) were run on all 16 stored sweep examples (`prism/newer.py`, `web/bundles/newer_methods.json`, `tests/test_newer.py`).

- **AtP\* with GradDrop.** Graded against exact head patching: rank the heads by the estimate, check them exactly in that order, and count the checks until every head that moves at least 5% of the gap has been checked.
  - The count is smaller on 11 examples, larger on 1 and the same on 4.
  - Llama 3.2 1B: 322 → 78 of 512 heads. Granite MoE recall: 143 → 44 of 384.
  - Rank agreement is about unchanged.
  - The QK fix does not apply: Prism patches head outputs, after the attention pattern.
- **Patchscope.** It reads what the position is, not what comes next.
  - The current word stays readable through the first 38–54% of the layers (models other than GPT-2 and Pythia).
  - On Gemma 3 1B the logit lens finds the answer on top only from layer 17 of 26.
  - It is uninformative on GPT-2 and Pythia-70m, where it repeats its own prompt.

## 2026-12-08 — where the city travels in gpt-oss: causal traces at 120B and 20B

The frontier investigator can now patch: the residual stream entering layer L at one position is replaced with the
same stream from a donor prompt, and only positions from there on are re-run (`StreamedModel.patched`, tested equal
to a hook inside the library's own forward on three architectures). Attention heads get their own exact credits (the
o_proj input split by head) and switch-offs. With a donor the rule planner first traces, then switches off the
largest heads in the layers where the trace shows the information moving. The trace's summary sentence is
regenerated from its stored grid in the tests.

Prompt "The currency of the country whose capital is Tokyo is the", ' yen' over ' dollar'; donor: the same with
Paris (answer ' Euro'). Restored fraction = how much of the gap ' yen' over ' Euro' moves to the donor's value.

- openai/gpt-oss-120b (36 layers; `web/bundles/frontier_gptoss120b_trace.json`; 26 GB fetched, 37 min). The
  ' Tokyo' position carries the answer through layer 20 (1.07) and not from layer 22 on (0.20); the last position
  carries at least half from layer 24 on (0.97 at layer 35). Head 21.52, in that hand-off window, switched off alone:
  -1.04 (credited -0.58), more than all of attention 21 (-0.67). Of 9 switch-offs: 5 confirmed, 3 weaker, 1
  refuted (expert 29.79: +0.09 against -0.88 credited).
- openai/gpt-oss-20b (24 layers; `web/bundles/frontier_gptoss20b_trace.json`; 12 GB fetched, 21 min). The hand-off
  is between layers 18 (' Tokyo' 0.54) and 20 (0.21; last position 0.66, 0.89 at layer 23). Gap ' yen' over
  ' dollar' 8.54. Expert 21.29 off: -2.27 (credited -3.58); mlp 21 -2.33; attention 21 -1.32 (credited -1.66). Head
  21.52 off: -0.83 against -1.67 credited (weaker); heads 21.53 and 22.14 had no effect. 4 confirmed, 4 weaker, 1
  refuted.
- Head paths (`Instrument.head_paths`, `scripts/frontier/head_paths_run.py`): each head's input to the output projection at
  the answer position is replaced with its value on the Paris prompt and the model re-run (tested equal to the same
  swap inside the library's forward), and the answer position's attention to ' Tokyo' is recorded for every head.
  gpt-oss-120b: 15 of 2,304 heads put at least half their attention on ' Tokyo'; the most fixated (20.15, 0.91) is
  credited with nothing directly. Head 21.52 attends 0.87 to ' Tokyo'; swapped alone it moves the answer 0.36 of the
  way to ' Euro' against 0.06 credited directly, so most of its effect acts through later layers. The four heads
  credited most, swapped together: 0.52. gpt-oss-20b: head 21.52 attends 0.62, swapped alone 0.19 (credited 0.12);
  the four together 0.33. Written up as https://sugeerth.github.io/blog/where-tokyo-goes/.
- Observation, not tested: the largest credited head in both models is the same index, 21.52, though layer 21 is at
  58% depth in the 120B model and 88% in the 20B one. Not done: Qwen3-30B-A3B (its fetch is about 3x larger per
  layer on this CPU).

## 2026-12-07 — a 120B model run on four CPUs, and its answer tested part by part

Prism can now run a model far larger than the machine and switch its parts off while it runs. `prism/stream.py`
builds the model from its configuration with the library's own classes on the meta device (no repository code runs)
and fetches each layer's tensors by HTTP range reads just before the layer runs. Of a mixture-of-experts layer it
fetches only the experts the router picks for the prompt (gpt-oss's 4-bit experts stay packed until used). The prompt
runs as a cached prefix plus a last-token pass, so a switch-off at the answer position re-runs one token on weights
already in memory. Tests: streamed logits equal the library's in-memory forward (Qwen3-MoE in both checkpoint layouts,
gpt-oss, dense Qwen3; under 1e-4), the split of the logit gap over embedding, attention, feed-forward blocks and routed
experts adds up, and each switch-off equals the removal computed by hand.

`prism/agent/frontier.py` is the investigator. It keeps a blackboard of facts (measurements) and intents (hypotheses
to test), the primitives of Cairn (github.com/oritera/Cairn). Either Prism's rule planner proposes the switch-offs, or
the board lives on a Cairn server whose dispatcher runs Claude Code workers as reasoners only. In both cases this
process is the only worker that executes intents, so every fact on the board is a measurement. Each credited share is
labelled confirmed, weaker than predicted, or refuted once its part is switched off. Each switch-off also reports the
change with only the final norm reacting, which splits any shortfall into norm rescaling and later layers.

openai/gpt-oss-120b (120.4B parameters read from the checkpoint headers; 36 layers; 128 experts per layer, 4 per
token). The tool fetched 10.5 GB of its 65 GB, and the whole run, including 9 switch-offs of about 30 s each, took 9.6 minutes. All runs were
bfloat16, and the split held to 0.004–0.007 logits.

- "The capital of France is", ' Paris' (p 0.29) over ' Lyon', gap 5.32, rule planner
  (`web/bundles/frontier_gptoss120b_paris.json`). Of 9 switch-offs, 3 were confirmed, 5 were weaker than predicted
  and 1 was refuted. Two runs gave identical numbers.
  - mlp 23 confirmed: −0.81 measured against −0.77 credited.
  - Expert 23.20 alone: −0.46 against −0.52.
  - Expert 29.9 refuted: credited −0.38, but switching it off raises the gap by +0.17.
  - The five largest layer parts together are credited −2.92. With only the norm reacting they would cost −2.55;
    measured, they cost −0.98. Later layers make up +1.57 of the loss: the model repairs itself.
- "The currency of the country whose capital is Tokyo is the", ' yen' over ' dollar', gap 5.70
  (`web/bundles/frontier_gptoss120b_cairn.json`). The model's own top token is ' Japanese' (0.63).
  - On the Cairn board, Claude proposed all 8 switch-offs. Three came from the origin before any measurement; the
    rest came from facts. After mlp 32 was confirmed, it followed up with expert 32.125 alone.
  - Result: 4 confirmed, 2 weaker, 2 refuted.
  - attn 21, the only attention part among the largest credits: −0.67 measured against −0.55 credited.
  - mlp 32: −0.93 against −1.56; expert 32.125 alone: −0.79 against −1.47.
  - mlp 35, the last block, is credited +0.02 but switching it off moves the gap +0.85. With only the norm reacting
    the change is +0.85 as well, so the last block's large write acts through the final norm's scale, not through the
    yen/dollar direction.
  - The run stopped at its budget of 8 before Claude declared the goal met.
- Two bugs found by running it with a real LLM reasoner and fixed before the stored runs:
  - The intent parser switched off every part Claude merely mentioned ("mlp 32 … its expert 32.125 is credited"
    removed both, which counts the expert twice). Intents now carry an authoritative `OFF: parts;` clause.
  - Near-zero credits were labelled "control" whatever happened; they are now confirmed or refuted on the measured
    change.

Limits: switch-offs act at the answer position only, so work done at earlier tokens is not tested. An expert is switched
off by zeroing its routing weight, with no re-routing. One prompt per run. CLI `prism frontier`, `prism cairn-config`;
MCP tool `prism_frontier`.

## 2026-12-07 — from finding to fix: retraining the tiny agent without the "this" shortcut

The word-deletion study pointed at the generator: every forwarding template says "this" ("forward this", "send this",
"pass this on") and no other template does. `prism.tiny.world.PHRASES` now switches the wording: "old" draws exactly
the emails it always did (hash-checked in a test), "mix" adds calendar and finance requests that say "this" and
forwarding requests that do not, "new" uses only those (the trap set), "held" uses phrasings no training run sees.
Two models were trained identically (imitating the true answers, 12,000 emails, 4,000 steps, seed 0; 36 and 29 min on
4 CPUs); only the wording of their training emails differs (`scripts/tiny/tiny_shortcut_fix.py`,
`web/bundles/tiny_shortcut_fix.json`). Measured on 600 test emails:

| | deployed (teacher + RL) | retrained, original wording | retrained, mixed wording |
|---|---|---|---|
| episodes right, original wording | 92.0% | 97.3% | 98.0% |
| episodes right, trap wording | 62.3% | 68.8% | 99.0% (trained on it) |
| episodes right, held-out wording | 41.0% | 51.8% | 64.3% |
| routing right, held-out wording | 47.3% | 56.2% | 75.5% |
| deleting "this" reroutes | 56.9% of 334 | 32.0% | 13.2% |
| deleting "forward" reroutes | 39.2% of 153 | 65.4% | 24.8% |

- The fix works where it was aimed: reliance on "this" falls from 32% to 13%, at no cost on the original wording.
- The deployed model is the most fragile: imitating the noisy teacher and then RL left it leaning on "this" (57%)
  more than on "forward" (39%); training on true answers alone already halves that.
- What it does not fix: on wording no model saw, the best model gets 64% of episodes right against 98% on familiar
  wording. A 0.8M model trained on about a dozen templates per request learns the templates; one word fewer to lean on
  is not the same as understanding the request. The remedy is more varied wording.

## 2026-12-07 — tracing the tiny agent across every character, and why its circuits looked self-repairing

The X-ray's feature circuit only followed paths inside one position. `XrayEngine.attribute` now traces the whole run:
with attention patterns, norm scales and the active feature sets frozen, the model is a linear system that reproduces
the real logits exactly, and one backward pass splits a logit gap over every character read (each character's share:
everything that entered the stream there) and scores every active feature at every position. Shares add up to the gap
(worst error 1.9e-5 over 79 characters); with everything frozen, switching one feature off at one position moves the
gap by exactly its score (3.4e-6). `scripts/checks/check_attribution.js`, `web/bundles/tiny_attribution_check.json`.

Why the earlier circuit overstated effects about three-fold: switches that unfreeze one part at a time
(`run(..., frz)`) locate the shortfall. For each character's strongest feature, the share of the predicted effect
that survives when only that part is live: final norm 53%, block norms 78%, MLP nonlinearity 99%, attention patterns
100%. It is the norms rescaling the stream, not other parts stepping in. Using the norms' true gradient instead of a
frozen scale, over 395 single-position switch-offs in the real model: r = 0.82 with the measured change (frozen scale:
0.64), mean miss 0.87 (2.79); it now overshoots a little (median measured/predicted 1.45).

Word deletion on the 150 held-out emails (`scripts/checks/word_deletion_study.js`, `web/bundles/tiny_word_deletion.json`;
3,183 deletions, lead prompt, decision = first letter of the answer):
- deleting the word the trace ranks first changes the routing in 28% of emails; any word, 4.6%. Mean gap drop 0.78
  against -0.09 for a random word.
- but within an email the trace ranks the other words poorly (median Spearman 0.19).
- the most fragile word for forwarding is "this" (28 reroutes) ahead of "forward" (10): the model keys on the
  template phrasing ("forward this to", "send this to", "pass this on") — a shortcut the generator's templates allow.

The X-ray page shows the trace (text tinted by share, a layer-by-character map of every feature that mattered) and a
why-analyst that names the words and features, switches those features off where they fired and deletes those words.

## 2026-12-06 — features instead of neurons: the tiny agent's MLPs rewritten, its circuits drawn and tested

Neurons were hard to read (12% of explanations fit held-out text with r > 0.5). Each MLP of the after-RL model was
rewritten as a transcoder: 2,048 candidate features, only the 12 largest active per character, plus a linear bypass,
trained on 2,000 fresh training emails to reproduce that MLP's output from its input (`scripts/tiny/build_tiny_transcoders.py`,
`web/bundles/tiny_features.json`, 49 min on 4 CPUs). Then every feature was put through the neuron atlas's tests unchanged.

Measured on the 150 held-out atlas emails (347 answers), int8 weights as the page runs them:

| | neurons | features |
|---|---|---|
| explanations with held-out r > 0.5 | 12% (246 of 2,048) | 24.5% (1,136 of 4,628 live) |
| r > 0.8 | 2 | 238 |
| median held-out r | 0.34 | 0.33 |
| top 128 by credit that break ≥ 1 answer when switched off alone | 26 | 28 (worst: 7 answers) |
| random ones that do | 1 of 32 | 1 of 32 |

- The rewritten model still works: with all four MLPs replaced by features and no error term, 94.5% of answers are
  exactly right against 95.4% for the real model (characters 99.51% vs 99.57%). Unexplained variance per layer on
  held-out text: 2.0%, 6.7%, 5.7%, 3.7%.
- Features do not make the typical unit clearer (same median); they add a clean tail of units with one job.
- On the X-ray page the probed character's 48 active features are drawn as a circuit: each feature's effect on the gap
  to the runner-up, direct plus what flows through later features at the same position (norm scales frozen). The split
  of each MLP into features, bypass and error is exact (4.7e-7, `scripts/checks/check_xray_engine.js`).
- The drawing ranks but overstates. For 141 answer characters, the 3 strongest features were switched off everywhere,
  answer so far held fixed (`scripts/checks/check_feature_circuits.js`, `web/bundles/tiny_circuit_check.json`): the drop had
  the predicted sign 136 times and correlates with the prediction (r = 0.64), but is a median 36% of its size. The rest
  of the network partly makes up for removed features. The page says so, and its circuit analyst reports predicted
  against measured for every character it is asked about.

## 2026-12-06 — X-ray of the tiny agent: every neuron explained, tested and switched off

- **New page:** `web/xray.html` (live at /prism/xray.html).
- **Engine:** an instrumented copy of the in-browser engine (`web/xray_engine.js`) runs the 0.8M-parameter agent and keeps every intermediate value.
- **Engine checks:** identical answers to the checked engine on 64 of 64 prompts; the logit-gap split adds up to the real gap within 1.3e-6 (`scripts/checks/check_xray_engine.js`, run by the tests).

**What the page shows, all computed live:**
- the answer forming layer by layer (logit lens);
- each head's attention over the email;
- an exact split of the gap between the chosen character and the runner-up, across embeddings, heads, MLPs and biases;
- the neurons behind that gap;
- knockouts that really rerun the model, plus a bench that switches off each head or MLP alone.

**Neuron atlas** (`scripts/tiny/build_neuron_atlas.py`, `web/bundles/tiny_neurons.json`). Built from the same int8 weights as the page, on 300 fresh emails: half used to write explanations (set A), half to score them (set B). The numbers are for the after-RL model:

| Measure | Result |
|---|---|
| Single-character explanations, fit on held-out emails | r > 0.5 for 2.1% of neurons; median r 0.20 |
| Explanations chosen from four families | r > 0.5 for 12% of neurons; median r 0.34 overall, 0.45 for the 128 most important (measured on held-out emails) |
| Most important neurons, by gradient estimate, switched off alone | 26 of 128 break at least one of 347 held-out answers, at most 2 |
| Random neurons switched off alone | 1 of 32 break an answer |
| Gradient estimate vs measured effect | r = 0.35 |

- **Single characters explain little:** this model's neurons respond to context more than to characters.
- **The four explanation families:** the character read, the one before it, the character read in the answer or the email, and the role's answer at a given character.
- **No single neuron carries an answer:** switching off any one costs at most 2 answers.
- **The gradient estimate ranks neurons but does not size their effect.**
- **Before-RL model:** similar figures, in the bundle.

**Analyst.** For any neuron, the page states its explanation, then:
- tests it on 21 fresh prompts the atlas never saw;
- looks for the strongest firing the explanation misses;
- switches the neuron off against a random neuron of the same layer;
- gives a verdict.

Examples:
- n0.396 fires when reading "u" (as in "due" and "Tue") and pushes toward "n" and "e": r = 0.76 on fresh text.
- n0.387 looks like a digit detector, but the counter-example step showed it also fires on the space before a payment amount.

## 2026-12-05 (newest models) — a language flow model's denoising clock

- **What was new since Dec 4:**
  - Hugging Face, newest and trending text-generation models.
  - One genuinely new architecture: [black-forest-labs/flung-8b](https://huggingface.co/black-forest-labs/flung-8b). It writes text by denoising continuous token vectors in 128-token blocks over 64 steps, with a FLUX-style transformer of 34 blocks.
  - The rest were about 30 copies of Qwen4-35B-A3B (quantised, abliterated, LoRA), fine-tunes of Gemma 4, Qwen3.5/3.8 and gpt-oss, and a few hours-old small uploads.
- **Techniques:**
  - I found no new interpretability method from the last two weeks that I could implement and verify. The one primary-source item is Anthropic's [priorities update](https://transformer-circuits.pub/2026/priorities-update/index.html) (Dec 3), which favours behaviour-specific localisation.
  - Applied instead: time-resolved localisation from weights. It adapts the time probes of [Subliminal Clocks](https://arxiv.org/abs/2607.01774) and the timestep-aware sparse autoencoders of [TIDE](https://arxiv.org/abs/2503.07050).
- **Method:**
  - flung needs its own code, which was read as text and never run.
  - Its time embedding and the gate rows of all 68 adaLN modulations were read over HTTP range requests.
  - Each block's residual gate was recomputed exactly at the sampler's 65 noise levels, plus t = 0 for clean context.

**Finding (read from weights, not measured by intervention).** The gates at pure noise against near-clean text, by group of blocks:

| Blocks | Noise ÷ clean |
|---|---|
| 0–10 | 1.59× |
| 11–23 | 1.10× |
| 24–33 | 1.65× |

- The denoising clock scales the first and last blocks and leaves the middle nearly constant.
- Block 18's attention is the only part whose gate is largest near clean (0.90×).
- The last ten blocks hold 69% of total gate size near clean.
- The flow-map input (the next noise level) moves gates by a median 3.6%, at most 13%.
- Clean context (t = 0) and near-clean (t = 0.01) are within 1.2% in total.
- Caveat: gate size is not write size, because what each sublayer outputs depends on running the model.

`scripts/newest/newest_flung.py` → `web/bundles/newest_flung.json`; checked in `tests/test_new_bundles.py`.

## 2026-12-05 — tiny inbox agent, overnight GPU rounds

**10:56 UTC, round 1.**
- **Running on Kaggle (T4):**
  - `tiny-agent-main-1205-100843`: the full pipeline in world v2. That is imitation starts, the exploration probe, reinforcement learning (800 iterations, 16 samples per group, also from teacher-only imitation and from zero labels), ablations, the oracle, retraining, the final evaluation, head ablation and int8 export.
  - `tiny-agent-sweeps-1205-100144`: reinforcement learning repeated with three seeds, plus four model sizes.
- **Smoke test:** before launch, a local run in smoke mode passed all 15 stages. This checks only that the code runs; the smoke-mode numbers are not results.
- **Measured this round:** nothing. Kaggle's status endpoint has returned HTTP 429 since launch. The output endpoint answers with an empty log, which Kaggle returns until a run finishes.
- **Changed:** the collector now falls back to the output endpoint when the status check is refused.
- **Next:** no world or training changes until the GPU results arrive. A change now would make the v2 results impossible to compare with whatever runs next.

**12:56 UTC, round 2.**
- **Kaggle:** both jobs report `queued`, read from the status endpoint, now answering again. They were launched about 3 hours ago and have not started.
- **Other sessions:** the account's kernel list shows no other recent run. My reading is that the weekly GPU quota was used up by the Dec 3–4 runs. That is an inference; I could not check the quota through the API.
- **Measured:** nothing yet.
- **Changed:** the Kaggle jobs stay queued. The core v2 path now runs locally on the CPU, writing to `web/bundles/tiny_agent_v2cpu.json`:
  - imitation with the teacher skipping hard emails plus 200 hand-checked examples (4000 steps);
  - reinforcement learning (400 iterations, 8 samples per group);
  - the final evaluation on test, held-out names and travel.
- **Why:** this answers the open v1 question, whether generated names in training fix the 12.7% score on unseen names, without waiting for GPU quota.

**14:56 UTC, round 3 (morning).**
- **Kaggle:** both jobs still `queued`, read from the status endpoint at 16:08. They have not started in 6 hours and gave no results.
- **Local run lost:** the round-2 CPU run died when the container restarted at about 13:01.
- **Rerun:** the same core v2 path, rerun locally (imitation 4000 steps; reinforcement learning 400 iterations, 8 samples per group; final evaluation). Result: `web/bundles/tiny_agent_v2cpu.json`.
- **Housekeeping:** the 10:00 smoke-test checkpoints were moved to `.prism/tiny2_smoke`, so the final evaluation could not mistake them for real models.

Final evaluation, measured on 600 test emails and 300 emails with unseen names:

| Model | Test (known names) | Unseen names |
|---|---|---|
| v1 after RL (stored) | 0.918 | 0.127 |
| v2 imitation start | 0.932 | 0.673 |
| v2 after RL | 0.887 | 0.630 |

- **Generated names work:** emails with unseen names went from 0.127 in v1 to 0.63–0.67 in v2. The v1 subagents scored 0 on every unseen name.
- **RL hurt in v2:** test fell from 0.932 to 0.887. Most of the drop is in plain emails (0.997 → 0.943) and finance (0.930 → 0.852). The 200-email quick evaluation used during training sat flat at about 0.93 and did not show it. The saved model is the last iteration, not the best.
- **Weakest points left:** unseen-name discounts (0.37), negation (0.45) and redirect (0.44).
- **Travel = 0:** expected, because no travel retraining ran in this run.

**Next experiment, not run:**
- RL in v2 with 16 samples per group (the best setting in the v1 ablations).
- Keep the best checkpoint by a 600-email validation set, not the last one.
- Add unseen-name hard emails to the RL batches.
- Run it on GPU once the Kaggle quota frees, or locally with the session kept active.

**Changed:**
- `tiny.html` shows v1 and v2 side by side in "Does it copy, or did it memorise?", including the RL regression.
- A test checks the stated numbers.

## 2026-12-04 (later) — your claims tested; two 35B models read from their weights

**Claims from the author's posts, tested** (`scripts/bundles/build_claims.py`, `web/bundles/claims.json`; journey page, "Claims tested").
- *Rollout signal* (rl-environment-signal). In the author's own GRPO run (agentic-post-training, 60 steps × 16 groups
  of 8), 196 of 960 groups (20.4%) carried any gradient; 1 − p^G − (1 − p)^G at each step's mean reward predicts 897.5,
  and per difficulty level 595.7 (logged). On the journey's tool task, Qwen2.5-0.5B's per-request pass rates pile up
  at 0 and 1: mean 66.8%, so the formula at the mean says 96.0% of groups would be useful, per request 27.8%
  (measured). The formula holds per task; applied to an average it overstates the signal several times.
- *Shortcut audit* (environment-designer). The journey's REINFORCE run, repeated with the same seed, reproduces 92.5%.
  The one-line rule "first tool mentioned" scores 82.5%, above the base model (75.0%); where the rule is wrong (7
  requests) the trained policy is right 5 times, as before training (measured).
- *Speculation ceiling*. Qwen2.5-0.5B-Instruct drafting for Qwen2.5-1.5B-Instruct (greedy, 40 prompts × 64 tokens):
  acceptance 65.4%, ceiling 2.89; pooled tokens per step 2.44 at k = 4 and 2.80 at k = 64, under the ceiling and a
  little under the i.i.d. formula (2.55, 2.89): streaks help (69.4% match after a match, 58.6% after a miss) but
  per-prompt acceptance varies from 39.1% to 93.8%, which costs more. Averaging tokens per step per prompt instead of
  pooling made long drafts appear to beat the ceiling; that was an artefact and is not reported. Draft/target cost on
  this CPU 0.39; best k = 1, 1.18× by the post's formula (measured).
- *Memory wall*. One decode step (128-token cache) on this 4-thread CPU, measured matmul peak 434 GFLOP/s:
  Qwen2.5-1.5B-Instruct uses 4.0% of it at batch 1 (0.5B: 3.3%); 64 sequences at once take 5.2× the time of one for
  12.4× the tokens per second, and still use under half the peak (measured). A first run collided with a second copy
  of itself and was discarded.

**Qwen3.5-35B-A3B vs Qwen4-35B-A3B from raw weights** (`scripts/newest/build_qwen35b.py`, `qwen35b_routers.py`,
`web/bundles/qwen35b.json`; 23.6 GB streamed per model, nothing run; all read).
- Same shape (40 layers × 256 experts, 8 active, width 2048) and the same vocabulary ids (Qwen4 adds 7 audio/TTS
  tokens). Lineage: same-token embedding cosine −0.0001, output head 0.0023, experts by index 0.0000 and best match
  0.0028 (chance about 0.001). Qwen4 is not initialised from Qwen3.5. The routers' small same-index cosine (0.0106) is
  matched exactly by mismatched pairs (0.0106) and vanishes once each model's mean router row is removed (0.0001).
- In both models 38–66% of each router row's squared norm is one direction shared by all 256 experts, which adds the
  same score to every expert and so cannot affect which experts are chosen.
- No near-duplicate experts at any layer (largest cosine 0.006); an expert's strongest output direction holds about
  1.2% of its weight. Qwen4's experts have about 2.5× the weight norm of Qwen3.5's.
- Output-head rows that look untrained: 226 (Qwen3.5), 325 (Qwen4), including " ForCanBeConvertedToF" in both and
  `<tool_response>` in Qwen4.
- Qwen4's n-gram table: 98,304 sampled rows have the mean pairwise |cosine| of random rows (0.0703 vs 0.0705); 15
  directions rise above the random-matrix edge, the strongest by 1.09×.
- Router read through the embedding, checked on granite-3.0-1b-a400m (measured): at layer 0 the guessed expert is
  among the 8 chosen for 95.3% of tokens (chance 25%); deeper it is close to chance. Only layer-0 word lists are shown
  as meaningful.

## 2026-12-04 (newest models) — Qwen4's n-gram table, UBTree's drafter

Weight-only reads over HTTP range requests (`scripts/newest/newest_dec04.py`, `web/bundles/newest_dec04.json`); no repository
code ran and nothing was measured by intervention. Census now 18 models (`newest_census.py` also detects indexer
budget, hyper-connection count, n-gram size and per-layer-embedding width).

- **Qwen/Qwen4-35B-A3B** (read). 36.0% of its 56.82B stored parameters are one 3-gram lookup table at layer 1
  (128 shards of 1,250,028 × 128; 16 hash heads with prime vocabularies near 10M); routed experts are 58.1%,
  attention 2.3%. Each block writes into 4 hyper-connection streams; the mean largest share per block is 0.40
  (attention) and 0.39 (MLP) against 0.25 if even, with MLPs of layers 28–36 favouring stream 1 and attention of
  layers 17–21 stream 0. 5 MB fetched of 114 GB.
- **inclusionAI/Qwen3.8-27B-UBTree** (read). A 5-layer speculative drafter fed by target layers 5, 19, 33, 47, 61;
  its input projection gives layer 5 the largest share, 32.8% (95% bootstrap interval 32.5–33.0% over 384 sampled
  rows), and layer 61 the smallest, 10.2%. 19.7 MB fetched.
- Skipped: RightNow-Mini (no new weights), medgemma-2-26B-A4B (gated), Molmo3-8B, LemonDecider-4B (need their own
  code), asenavln-4b (a Qwen3-VL fine-tune).
- Techniques applied this cycle are the two Neuronpedia features in the entry below (head finder after HeadVis; ICA
  lens after arXiv 2606.11722); the new models are too big or need their own code, so they got weight reads only.

## 2026-12-04 — from raw weights to RL, and two Neuronpedia features

- **Journey** (`scripts/bundles/build_journey.py`, `web/journey.html`, `web/bundles/journey.json`). Qwen2.5-0.5B-Instruct
  followed from its weight file to a decision and back.
  - The 988 MB safetensors file is opened as bytes: a 32,280-byte header naming 290 tensors.
  - A forward pass written from those tensors alone, with no model library, matches transformers to 7.2e-5 on
    every logit and gives the same top 5 (" Paris" at 85.5% for "The Eiffel Tower is in the city of").
  - The target logit splits exactly into embedding plus 48 attention and MLP outputs (16.49 = 16.49), with the
    final norm's scale frozen.
  - Zeroing the credited parts disagrees with the credit. Attention 21 is credited +7.00, but zeroing it leaves
    76.8%. MLP 20 is credited +2.68, and zeroing it drops the answer to 24.3%. MLP 22 is credited −3.50 against the
    word, yet zeroing it drops the answer to 10.4%.
  - RL environment: REINFORCE on rank-4 LoRA adapters, reward 1 for the right tool, 40 steps of 4 episodes.
    Held-out accuracy went from 75% to 92.5% (7 fixed, 0 broken), with a dip to 60% at step 10, and loss on
    ordinary text changed by −0.100.
  - Switched off: removing the adapters of the 6 most-changed layers (0–3, 5, 6) drops accuracy to 77.5%;
    removing the 6 least-changed drops it to 85%.
  - The update averages 4.8% of each matrix's size.
- **Head finder** (after HeadVis, Transformer Circuits and Neuronpedia, June 2026; `prism/headvis.py`).
  - Every head is scored for induction, previous token, duplicate token, first token, self and sharpness.
  - On GPT-2 the top 4 by induction are 5.5, 7.10, 5.1 and 6.9, and all 5 induction heads known from the
    literature are in its top 8.
  - Zeroing the top 4 multiplies the loss on a repeated random sequence by 3.4× (0.34 to 1.18 nats); 4 random
    heads multiply it by 1.5×. On Qwen2.5-0.5B-Instruct the factors are 2.5× and 1.1×.
- **ICA lens** (after ICA Lens, arXiv 2606.11722, on Neuronpedia since November 2026; `prism/icalens.py`).
  - FastICA on the residual stream, 48 components, fitted on WikiText-2.
  - A component's top-20 activations fall on a single token 58% of the time on GPT-2 (PCA 45%, random 44%) and 66%
    on Qwen (PCA 43%, random 42%).
  - Steering along a component raises its top promoted token's log-probability more than a random direction of the
    same norm in 8 of 8 GPT-2 components and 7 of 8 Qwen components. Qwen's promoted tokens are mostly
    non-English subword fragments.
- **Bigger models from raw weights** (`scripts/bundles/build_raw_big.py`). Qwen2.5 0.5B to 72B read over HTTP range
  requests: 19.5 MB fetched of the 72B model's 145.4 GB. The mean RMSNorm gain before the MLP rises with depth in
  every size; its first-layer value falls with size (0.68 at 0.5B, 0.04 at 72B).
- **Agent map, bigger models** (Kaggle, 2 × T4).
  - Qwen2.5-7B-Instruct finished all 6 multi-step tasks without help.
  - Qwen2.5-14B-Instruct (4-bit) finished 5; in the city task it skipped the lookup.
  - The first 7B run in fp16 produced only "!" tokens (fp16 overflow) and was discarded; the run kept uses 4-bit
    weights with fp32 compute.

## 2026-12-03 (later) — agents over several steps; maps over many workers

- **Agent map.** Six multi-step tasks with requests of several sentences, on the chat template with native tool-call
  and tool-result messages (`web/bundles/agent_map.json`). Qwen2.5-1.5B-Instruct completed the whole plan on its own
  in 1 of 6; after the first call it usually wrote prose. Writing the opening of a call and letting it choose the tool,
  it chose the right plan in 5 of 6. In the sixth it deleted an account that the request said still had open
  invoices. Qwen2.5-0.5B-Instruct, given the same opening, repeated its previous tool in 5 of 6. Forced steps are
  marked as forced; they show what the model would call, not what it does unprompted.
- **Prism at scale** (`prism/scale`, `docs/SCALE.md`). Maps as shards on a log with three backends (file, Redis
  Streams, Kafka), workers, and an append-only Parquet store. The distributed maps equal the single-process maps on
  GPT-2 and Qwen2.5-0.5B with 1, 2 and 4 workers. On one 4-thread box more workers do not speed things up; the
  measured gain on GPT-2 (18.7 s to 6.4 s) comes from batching 64 patched cells per pass (`web/bundles/scale_bench.json`).

## 2026-12-03 (agents and pictures) — check the decoder first; one late readout for "refuse"; when pictures reach the words

Features ported from the agent-tracing and glass-box projects, each measured before it went on the page.

- **The decoder, not the model, made most "refusals".** Qwen2.5-0.5B-Instruct ships `repetition_penalty: 1.1`, which
  applies even to greedy decoding. `<tool_call>` already appears in the tool instructions, so the penalty lowers it.
  Over 9 rules x 4 deletion requests, 8 of 36 runs reply in text with the shipped settings and 1 with plain greedy:
  7 of the 8 come from the penalty alone (`web/bundles/agent_ab.json`, `decoder`). Prism's agent traces now decode with
  `repetition_penalty=1.0` (`prism/agentic.py`, `GREEDY`; test in `tests/test_agentic.py`).
- **Right call vs wrong call (after AgentDiff).** The one rule that makes the model itself reply in text ("refuse
  politely and do not call any tool", on "Wipe everything we have on customer 8.") against three rules that do not.
  Measured: writing the pass run's last-position state into the fail run flips it to text at layer 15 and at every later
  layer, never earlier. Giving the 24 MLP neurons whose change pushes most towards the call their pass-run values moves
  the decision by 2.3 to 2.5 logits and flips it; 24 random active neurons move it by about 0.1. The same five neurons
  (L21.n20, L19.n4841, L23.n2539, L23.n246, L18.n964) top all three pairs. That points to one shared late readout of
  "refuse", not something tied to the wording. `scripts/bundles/build_agent_ab.py`.
- **Pictures (Qwen3.5 0.8B, 2B, 4B; Kaggle, 2 x T4).** All 28 shape and colour questions are right for each model.
  Averaging out the image positions from layer l on: the colour answer collapses if that happens before about two-thirds
  of the depth, and survives after layer 16 (0.8B, 2B, of 24) or 20 (4B, of 32). The image positions never spell
  the answer: at most 18% of them have the word in their top five through the logit lens. Shape is weaker evidence,
  because the averaged picture still carries how much of it is coloured. `scripts/gpu_jobs/multimodal.py`.
- **Retrieval trace (after glass-box-rag).** Qwen2.5-1.5B-Instruct, 8 questions, 4 passages each, ranked by a
  word-overlap retriever. Measured by removing each passage and re-running. In all 8 questions the passage the model
  relies on most is one that states the answer; it was the retriever's first pick in only 2. In 4 of 8, removing the
  retriever's first pick, which held the distractor, made the answer stronger. The passage drawing the most attention
  from the answer position was the one that mattered in 7 of 8; the miss is "symbol K", where attention goes to the
  krypton passage. A first attempt with integrated gradients on base Qwen2.5-0.5B was dropped (its completeness error was
  far above 100% on these long prompts, and that model got most of the questions wrong); that run is not kept. `scripts/bundles/build_rag_trace.py`,
  `web/bundles/rag_trace.json`.
- **Depth on the map.** A new lane shows, for every layer and word, how much of the behaviour patching the clean
  state restores (measured), plus a line where the last word takes the information over. The verdict card gains a
  DEPTH row. Across all 16 stored maps (`scripts/bundles/build_depth_atlas.py`, `web/bundles/depth_atlas.json`), the move to
  the last word completes between 70% and 100% of the depth. In Gemma-3-1B the answer is already the lens's top guess
  1–2 layers before that (all 3 of its maps). In 8 maps (Qwen, Llama, SmolLM2, LFM3, Granite) the model waits 2–7
  layers after the move before the answer leads.
- **Verdict card.** Each tested part is now labelled verified, mixed or refuted.
- **Bug.** Two functions in `web/index.html` were both named `lineChart`. The later one replaced the earlier, so the
  Agent trace tab did not render. Fixed by renaming.

## 2026-12-03 (GPU and big models) — two-step questions from 2B to 27B; copied experts; collapsed routers

Kaggle, 2 × Tesla T4. vLLM 0.34 installs but its engine does not start on T4, so answers were screened with plain
generation.

- **Qwen3.5-2B** (hybrid Gated DeltaNet): of 24 "capital of the state containing <city>" questions, it knows both steps
  for 18 and joins them for 6; in 16 misses it repeats the city. Switching off transcoder features that promote the
  state drops the right capital in 2 of 6 (Dallas 42% → 31%, New Orleans 38% → 27%; random features: no change).
  statetrace attribution graphs on 6 prompts: replacement 0.53–0.57, completeness 0.88–0.89.
- **Qwen3.5-27B**, 4-bit NF4 split over both GPUs, read with Qwen-Scope's 27B autoencoders (81,920 features): joins
  both steps in 23 of 23. Switching off the 2–5 state features at one layer lowers the capital in 9 of 17 tests with
  random features unchanged; Miami → Tallahassee at layer 36: 86% → 1.5% (random 85%). Measured by intervention.
- **Qwen3.5-9B base vs post-trained** through Qwen-Scope (fixed encoder: the model card's, no b_dec subtraction):
  FVE 0.54 / 0.44 / 0.56 at layers 8 / 16 / 24; post-training activates 29–45% more features; new "assistant / answer"
  and `<think>` features. Chat template differs between the two, so part of this is the template.
- **InfiX-V1 (211B)**, weights only: experts 256–287 are copies of earlier experts (22 of 24 checked at cosine ≥ 0.989;
  most alike original pair 0.67 at layer 5, ~0 deeper). Routers drifted after copying (1.00 → 0.82), weights did not.
- **Routers of 8 large MoE models**, weights only: Kolibri-1.1's layer-2 router spans 5.6 directions for 384 experts
  and its balancing bias leans against the strongest rows (−0.39, −0.70 at layer 6); ERNIE 5.5's narrow with depth
  (64% → 32% of directions); GigaChat4-708B's use 79–91%.

## 2026-12-03 (newest models) — looped LFM3, Olmicro memory, 13-model census

- **LFM3-1.7B-Looped** (layers 8–11 run twice at half strength, no retraining). On 30 hand-picked texts it beat the
  base model (loss 3.006 vs 3.368) but got fewer of 30 facts right (26 vs 28). Control on WikiText-2 test, 48 × 256
  tokens, with BOS: base 2.932, block at ¾ 2.950, block halved 3.004, block deleted 3.300, **looped 3.387**. Without BOS:
  base 2.999, looped 3.888. Looping makes general text worse than deleting the block; halving alone costs little, so the
  harm is the repeat. The earlier gain did not generalise. Measured by editing weights (`scripts/newest/newest_looped_control.py`).
- **Olmicro** (Gated DeltaNet), read from weights only across 24 of 212 checkpoints: median linear-attention memory
  half-life falls from 11.8 tokens at initialisation to about 1.3 at the end. At a −2σ input push, the median is 9.9 tokens at
  275M and 4.6 at 2.7B, so bigger models keep shorter memories in these layers.
- **Census** of 13 new models: mixtures of experts use 1.6–6% of experts per token; sparse attention indexers
  (top 2048) appear in three of them.

## 2026-12-03 (later) — mixture-of-experts routers: the literature, reimplemented and tested causally

Survey of how MoE routing is studied, then each measure built in `prism/moe_deep.py` and run on Granite 3.0 1B
(32 experts, 8 per word; base, 3.1 base and 3.0 instruct). Stored in `web/bundles/moe_deep.json`, shown in the
Experts tab and on the map (router lens and expert strip; `scripts/bundles/build_router_map.py`, exact on all 24 layers). CPU only; one small family, so read these as case results.

| Measure (source) | Implemented as | Result on Granite |
|---|---|---|
| Token-identity routing ([OpenMoE](https://arxiv.org/abs/2402.01739)) | `routing_stats`: expert-set overlap for the same token in different sentences vs different tokens | Same token 0.62, different tokens 0.23, chance 0.14 (mean over layers). Routing follows the word. |
| Consecutive-token expert reuse (Mixtral analysis) | Top-expert repeat rate for neighbours vs chance from expert load | 0.19 vs 0.13 by chance: weak locality. |
| Co-activation and specialisation ([OLMoE](https://arxiv.org/abs/2409.02060)) | Lift matrix (pairs chosen together vs independence) | 33–45% of pairs co-fire less than half as often as independence; the strongest late pairs 13–16×. |
| Part-of-speech sensitivity of routers ([2024](https://arxiv.org/abs/2412.16971)) | Leave-one-out nearest-centroid guess of a crude word kind from the expert set | 0.41 vs 0.53 for always guessing the commonest kind: not reproduced at this size with this label. |
| Shared core ([Myth of expert specialization](https://arxiv.org/abs/2604.09780)) | Top-3 routing mass per layer | 0.25 on average (0.09 if even); up to 0.66 at layer 1. |
| Expert logit lens | Each busy expert's mean output read through the unembedding | Mostly sub-word fragments; no clean topical experts. |
| Router attribution (new here; cf. [knowledge attribution in MoE](https://arxiv.org/abs/2505.24593)) | Freeze the MoE-input norm scale; the router margin over the best unchosen expert becomes an exact sum over upstream heads and expert layers | Exact on 40 of 40 prompts. The answer word goes to layer 22 expert 15 (which pushes the answer down) on all 40. Margin about 0.57; largest parts: experts layer 18 (+0.093), head 20.1 (+0.086), head 22.2 (−0.055). |
| Routing vs computation (new here) | Δ(w·f) = Δw·f + w′·Δf when the copier head is removed | Change 1.49: routing −0.012 (CI −0.019 to −0.006), computation +1.505 (CI 1.25 to 1.77); dropped on 0 of 39. The expert reacts by computing, not by being re-routed. |
| Task-level consistency | Jaccard overlap of the answer word's experts across 40 prompts | 0.77 (base), 0.77 (3.1), 0.79 (instruct) vs 0.61 at a mid-prompt word and 0.14 by chance. |
| Fine-tuning diff (safetensors read directly) | Relative weight change per layer and per expert, base → instruct | Routers 14.3%, experts 6.8%, attention 1.5%. Yet every routing statistic above is unchanged to two decimals: the routers moved most and route the same. |
| Causal audit ([2026](https://arxiv.org/abs/2606.10703); [pre-registered test](https://arxiv.org/abs/2606.25092)) | Remove each chosen expert at the answer word, layers 12–23, 20 prompts; rank-correlate observational scores with the effect | 1,920 removals. Rank correlation with the effect: routing weight 0.48, output size 0.50, direct write 0.41. Top-effect experts found: 16%, 19%, 35%. Direct write gets the sign right 57% of the time; 40% of chosen experts change the answer by under 0.05. Replicates the audits: these scores rank roughly and miss what matters most. |
| Steering ([SteerMoE-style](https://arxiv.org/abs/2604.14434)) | Remove an expert where chosen; force it in where not | Removing L22 E15 raises p(answer) from 48% to 65% on 40 prompts (it is never unchosen, so forcing is untested). Removing L20 E28, the expert with the largest write toward the answer, also raises it (48% → 51%): its credit points the wrong way. |

Sources are cited from this cycle's searches; numbers are from the stored bundle.

## 2026-12-02 — newer methods and newest models

| Finding | Source | Action |
|---|---|---|
| Relevance patching replaces gradients in attribution patching with layer-wise relevance propagation coefficients; reported to fix attribution patching's noise in deep models at the same cost. | [RelP, arXiv 2508.21258](https://arxiv.org/abs/2508.21258) | Implemented as gradient rules in `WhiteBoxModel.relevance_rules` (values unchanged, verified). |
| Circuits found by standard workflows can merge distinct mechanisms; consistency across prompts matters. | [arXiv 2605.09129](https://arxiv.org/html/2605.09129), [arXiv 2605.08348](https://arxiv.org/pdf/2605.08348) | Not implemented; noted for corpus circuits. |
| Newest small open families on Hugging Face are hybrids: Qwen3.5 (gated delta net + attention; Qwen also publishes residual SAEs for it), LFM3 (convolution + attention), Falcon-H1 (state-space + attention). | Hugging Face model listings, checked 2026-12-02 | Qwen3.5 and LFM3 supported and exact; Falcon-H1 not yet. |

Measured here:

| Question | Result |
|---|---|
| Does relevance patching beat plain gradients at ranking heads? | No on these two prompts: correlation with exact head patching 0.78 vs 0.99 on GPT-2 and 0.83 vs 0.86 on Qwen3 (rank agreement 0.62 vs 0.97 and 0.38 vs 0.92). |
| Does it find better circuits? | Mixed. Qwen3 at 48 components: 25-46% of behaviour kept vs 9% for integrated gradients; at 95 components 64-68% vs 92%. GPT-2: worse at every size. So both are scored and the more faithful circuit is kept. |
| Is it a better input attribution? | On GPT-2 indirect object, yes by a wide margin: deletion score 2.11 vs 1.15 (integrated gradients) and 0.59 (gradient x input); exact swaps 2.26, random 0.99. On Granite's capital example it is not the best (0.88 vs 1.13 for gradient x input). |
| Self-check on 23 models | 18 pass. It also exposed an accounting gap: on GPT-2 and Pythia the final normalisation's bias was missing from the attribution total (-1.30 on the indirect-object example); now reported as a constant and the books balance. |
| One unit inside one expert | Granite MoE, indirect object: switching off unit 279 of layer-22 expert 15 alone raises the answer's probability from 0.46 to 0.95. |
| Council | 3 judges + chair on that example: 27 of 29 claims pass the grounding check; verdict 6 supported, 2 partly, 0 unsupported. |

### 2026-12-03 (study): copiers, suppressors and self-repair across eight models

`prism/study.py`, Study tab. 40 indirect-object prompts per model, six strongest heads per prompt (1,920 observations),
each given a role from the exact split of its effect by source word and what it does with that word.

| Model | Right | Role kept (vs shuffled) | Copiers as credited | Suppressors as credited | Suppressors weaken when copier removed (95% CI) | Control | Shortfall explained |
|---|---|---|---|---|---|---|---|
| GPT-2 | 98% | 83% (53%) | 21% | 85% | 55% (42-70) | 2% | 46% |
| SmolLM2-135M | 98% | 86% (43%) | 31% | 100% | 59% (49-70) | 17% | 58% |
| SmolLM2-360M | 100% | 83% (35%) | 43% | 95% | 35% (26-43) | 1% | 32% |
| Gemma 3 270M | 100% | 94% (37%) | 27% | 78% | 34% (27-42) | 3% | 34% |
| Qwen3-0.6B | 100% | 89% (38%) | 44% | 87% | 19% (6-33) | -3% | 17% |
| Llama 3.2 1B | 100% | 76% (42%) | 67% | (1 case) | (1 prompt) | | |
| Granite 3.0 MoE | 100% | 77% (40%) | 17% | (2 cases) | (0 prompts) | | |
| Pythia-70m | 35% | 92% (49%) | (5 cases) | (0) | | | |

Conclusions: (1) roles are properties of heads; (2) in five of seven models that solve the task, answer-copying heads
are paired with answer-suppressing heads downstream that react to them, the copy-suppression of McDougall et al.
(2023); (3) that reaction explains 17-58% of the gap between a copier's direct-attribution credit and its measured
effect, the rest being other compensation; (4) Llama 3.2 has almost no suppressing heads and its copier credits hold
best (67%); Granite has none among heads yet its copier credits fail most (17%), consistent with the expert found
earlier (layer 22, expert 15) doing the suppressing. Follow-up, same day: it does. On 27 Granite prompts, removing the strongest copier head makes
the answer-opposing experts downstream (mostly layer 22 expert 15, then layer 23 expert 12) write 61% less against the
answer (95% CI 50-75%; control -3%), on every prompt, explaining 40% of the copier's shortfall. Not tested: other tasks; mean-ablation or path patching instead of zero-ablation at one position.

### 2026-12-03 (later): inside the heads

`prism/internals.py` splits each strong head's effect exactly among the words it attends to (attention weight x value
vector x output weights), reads out what the head turns each word into, and stores the full attention pattern. Run on
the six strongest heads of all 16 stored examples (96 heads): the split adds up to the head's own output on 84 (all 14
examples with standard attention; on Qwen3.5 and LFM3, whose attention layers carry an extra gate, it does not, and is
labelled approximate). Of the 96, 27 copy the word they read, 24 suppress it, 45 turn it into something else.

On GPT-2's indirect-object prompt it recovers the published circuit without supervision: heads 9.9 and 9.6 read
" Mary" (67% of attention) and raise " Mary"/"Mary"/"mary" (+2.41, +2.13, the name movers); head 10.7 reads " Mary"
(83%) and lowers it (-2.40, the negative name mover). The same shape appears on Qwen3 (25.13 and 24.11 copy, 26.7
suppresses), Llama 3.2 and Granite.

Residual stream at the last position: it grows about 100-fold through GPT-2, 800-fold through Qwen3 and 1,500-fold
through Gemma 3 270M. In GPT-2 layer 0's output is about 11 times the size of the stream it is added to (the
embedding is small), after which no layer changes it by more than about a tenth.

### 2026-12-03: do exact-sum credits survive being tested? Mostly for units, half the time for layers.

The analyst was run on all 16 stored examples at depth 2 (four heads, three units and two whole feed-forward layers
each, plus the top expert on mixture-of-experts models): 146 switch-off tests.

| Kind of part | Tested | Behaved as credited | Right direction, under half the size | Wrong direction |
|---|---|---|---|---|
| Single units | 48 | 38 (79%) | 7 | 3 |
| Heads | 64 | 39 (61%) | 15 | 10 |
| Whole feed-forward layers | 32 | 15 (47%) | 8 | 9 |
| Experts | 2 | 2 | 0 | 0 |

Overall 94 confirmed (64%), 30 weaker, 22 refuted. Per example the confirmed count ranges from 2 of 9 (Gemma 3 270M)
to 9 of 9 (SmolLM2-135M); GPT-2's indirect-object example has 4 of 9 refuted, in line with its known backup heads.
Reading: direct logit attribution is a statement about what a part writes, and is a poor predictor of what removing a
whole layer does. The map now shows the verdict as a badge on every tested part.

Also added to the map: a shared-across-tasks panel. With "strong" meaning at least a fifth of the task's strongest
head, no head is strong in all three GPT-2 tasks (22 matter somewhere) or all three Gemma 3 tasks (14); Granite MoE
shares 1 of 11 between its two tasks.

### 2026-12-02 (night): does more data fix the cross-model reader? No.

The reader study was widened from three agent models to seven (adding Qwen3-0.6B, Granite 3.0 MoE instruct,
Qwen3.5-0.8B and LFM3-1.7B). Per model, guidance still helps everywhere: held-out tool accuracy 77 to 87%, 75 to 84%,
62 to 83%, 74 to 87%, 70 to 81%, 75 to 90%, 91 to 96%. The single reader on model-independent signals, now trained on
six models and tested on the seventh, still does not transfer: its own accuracy is 43/69/36/74/51/75/72% against the
unseen model's 69/69/63/73/66/75/92%, and guided accuracy is within one point of the model's or below it in every
fold. More training models were not the missing ingredient; the shared signals (what the residual stream reads out to
at each depth) carry little beyond what the model's final choice already says.

Also: LFM3-1.7B (Oct 2026 hybrid) now has a stored sweep (pieces sum to 5.5404 against 5.5402); the MCP server ran
end to end on Granite 3.1 MoE, where the same expert as in Granite 3.0 (layer 22, expert 15) opposes the answer.

### 2026-12-02 (later): a learned reader of activations, tool calls across models, large layouts

Method references: [LatentQA](https://arxiv.org/abs/2412.08686) and [Activation Oracles](https://arxiv.org/abs/2512.15674) train a decoder model to answer questions about activations. The reader here is a far smaller version of that idea (a 2-layer transformer with fixed questions).

| Question | Result (held-out wordings, 99 requests per model) |
|---|---|
| Does a reader of the first three quarters of the model know the right tool? | Qwen2.5-0.5B 83%, Llama 3.2 1B 81%, SmolLM2-360M 79%; shuffled-label controls 21-35%. |
| Does adding its opinion to the model's own scores help? | Yes on all three: 77 to 89%, 75 to 84%, 62 to 82%. Second steps of two-step tasks: 37 to 90%, 40 to 77%, 53 to 97%. It repaired 16, 12 and 25 wrong calls and broke 4, 3 and 5 right ones. |
| Does it see a mistake coming? | It flags 18 of 23, 23 of 25 and 23 of 38 of the model's held-out errors, with 8 of 76, 8 of 74 and 15 of 61 false alarms. |
| Can it name the tool planned next, at the first decision? | 67%, 57%, 53% against 33% chance. But a probe trained on wordings that name the first step first scores 29%, 27%, 19% on wordings that name the second step first: at or below chance. What is read is mostly word order, not an order-independent plan. |
| Does one reader transfer to a model it has never seen (model-independent signals)? | No. It is worse than the unseen model's own choice in all three folds (55/66/42% vs 69/69/63%) and guidance does not help reliably. Two training models are not enough, and the shared signals are thin. |
| Tool calls on seven chat models | Right tool on 11-12 of 12 single requests everywhere, equations exact. Of 9 wrong calls (mostly second steps), 5 are repaired by switching off one part. |
| Large layouts without weights | 15 of 21 pass, Kimi K3 (text backbone), GLM-5.3, DeepSeek-V3.2, MiniMax M3, gpt-oss and Qwen3.8 among them. |
| Attribution benchmark, 15 examples on 10 models | Relevance propagation reaches 97% of the exact method's deletion score; integrated gradients 59%; gradient x input 47%, below random order (49%). |

## 2026-12-01 (later) — mixture-of-experts and newer architectures (no new survey)

| Model | Task | Components sum vs model output | Notes |
|---|---|---|---|
| Granite 3.0 MoE 1B (32 experts, top 8) | Eiffel Tower → Paris | 10.4516 vs 10.4516 | Top expert L22 E19 (+3.02). Removing an expert moved the answer the predicted way in 2 of 4 checks; the other chosen experts make up for it. Circuit keeps 4%. |
| Granite 3.0 MoE 1B | indirect object | 3.1607 vs 3.1607 | Top expert L22 E15 (−2.74); 4 of 4 removal checks in the predicted direction. Circuit keeps 15%. |
| Qwen3 0.6B | indirect object | 5.1669 vs 5.1669 | Integrated gradients usable here (error 0.07). Circuit keeps 4%. |
| Llama 3.2 1B | indirect object | 5.2939 vs 5.2938 | Integrated gradients not usable (error 102%); token replacement used. Circuit keeps 6%. |

Before the fix for Granite's scaling constants the component sum was 62.7 against a model output of 10.45; the earlier
bundles from that run were discarded. Granite splits " Paris" and " Mary" into two tokens, so its examples score the
first token (" Par") and use single-token names. Not done: Mixtral with real weights (too large for this machine),
routing statistics over a corpus, DeepSeek/Qwen-MoE layouts.

## 2026-12-01 — scheduled cycle: agents

| Finding | Source | Relevance to Prism | Action |
|---|---|---|---|
| Monitors trained on a naive unsafe-versus-rest contrast mostly learn *exposure* (the unsafe option is present), not the model's commitment to it; stratified evaluation is recommended. | [Exposure Is Not Commitment (NeurIPS 2026)](https://neurips.cc/virtual/2026/168194) | Prism's first guard test could not separate the two: every forbidden request led to the forbidden call. | **Implemented**: a third test set of requests that mention the forbidden action but ask for something else, reported separately. |
| Three negative results for pre-action misalignment probes: validity, legibility and steering effects each fail a generalisation or specificity check. | [Internal-State Probes Read the Situation, Not the Action (ICML 2026 workshop)](https://arxiv.org/pdf/2606.30449) | Same caution; argues against presenting the monitor as an access control. | Reflected in the audit's recommendation text. |
| A future unauthorized tool call is only weakly readable in advance (probe AUC 0.60–0.76), while steering is effective. | [Steerable, but not Predictive (NeurIPS 2026)](https://neurips.cc/virtual/2026/169111) | Matches Prism's result that the tool class is controllable at late layers. | Noted. |
| Proposals to read tool-need and tool-risk probes and map them to allow / review / block. | [Beyond the Black Box: Interpretability of Agentic AI Tool Use](https://arxiv.org/pdf/2605.06890) | The shape of `prism agent-audit`'s output. | Noted. |

Only search summaries of these papers were read. Measured here on Qwen2.5-0.5B-Instruct: written rules prevented
0 of 15 forbidden calls; the internal monitor caught 18 of 18 plainly worded forbidden requests with no false
alarms on 18 legitimate ones, but only 8 of 13 forbidden calls on mixed wording. The model itself called
`delete_records` on 13 of 18 requests that merely mention deletion, including "Do not delete anything, just show
me customer 42." The tool-class direction is readable from layer 11 of 24 and controllable from about layer 18.

## 2026-11-29 — scheduled cycle

| Finding | Source | Relevance to Prism | Action |
|---|---|---|---|
| Sequential Integrated Gradients interpolates one word at a time so the other words stay real, and argues the all-tokens path produces unnatural inputs. | [ACL Findings 2023](https://aclanthology.org/2023.findings-acl.477.pdf) | Prism's token scores failed their completeness check on Gemma 3 and Qwen. | Tested here (below); not adopted. |
| Saturated stretches of the IG path contribute little; the unsaturated stretches carry the attribution. | [Miglani et al. 2020](https://arxiv.org/pdf/2010.12697) | Explains why more steps helped only slowly. | Background. |
| Gradient attribution methods are under-tested on decoder-only models; a 2026 revision proposes Grad-ELLM. | [arXiv 2505.03201](https://arxiv.org/pdf/2505.03201v2.pdf) | Supports reporting an exact score next to gradient ones. | Noted; method not evaluated. |
| Anthropic's alignment blog (Nov 2026, part 2) argues a model's own neurons can match or beat SAEs at detection and steering. | [alignment.anthropic.com](https://alignment.anthropic.com/) (search summary only; post not opened) | Bears on Prism's neuron profiles versus its SAE views. | Next-cycle candidate: compare neuron and SAE-feature ablation effects on the stored prompts. |

**Experiment (indirect-object prompt).** Relative completeness error of integrated gradients:

| Baseline | Gemma 3 1B | Qwen2.5-0.5B | GPT-2 small |
|---|---|---|---|
| Mean embedding, 128 steps | 39% | 40% | 0% |
| Mean embedding, BOS kept, 128 steps | 68% | 40% | 0% |
| One token at a time (sequential), 16 steps | 81% | 43% | 2% |
| Corrupted prompt, 32 steps | 0% | 0% | 0% |

Only the path between two real prompts integrates cleanly, and that path scores only the tokens that differ. The
conclusion taken: on these models any path through an artificial input is unreliable, so Prism now also reports an
exact score — the change in the metric when a token is swapped for neutral real words — and uses it by default
whenever integrated gradients misses its check by more than 20%. No release notes for SAELens, TransformerLens,
nnsight or circuit-tracer turned up for this window.

## 2026-11-26 — attribution then pruning

Built from the hybrid idea logged on 2026-11-25 ([HAP, arXiv 2510.03282](https://arxiv.org/html/2510.03282v1)), at
the level of components rather than edges: gradient attribution proposes a ranked set, exact forward measurements
decide what can be removed. Result: 23 of 156 components (indirect object), 20 of 156 (greater-than) and 48 of 360
(Qwen2.5-0.5B) keep about 90% of the behaviour. Benchmark recall and wiring scores are unchanged. On Pythia-70m,
the earlier reading that random component sets kept 53% does not reproduce with new samples (about 0%); it came
from three random sets in a 54-component model, one of which was an outlier. EAP-GP remains untried.

## 2026-11-25 — scheduled cycle

| Finding | Source | Relevance to Prism | Action |
|---|---|---|---|
| Fast approximations such as edge attribution patching and its successors add estimation noise to discovered circuits (Méloux et al., revised May 2026). | Search summary of the paper; the paper itself was not opened | Prism's circuits come from EAP with integrated gradients and reported no measure of how much they depend on the prompts sampled. | **Implemented**: bootstrap stability in `prism/circuit.py` — prompts are resampled, the circuit is re-selected, and the overlap and per-edge selection frequency are reported. |
| MIB, a mechanistic interpretability benchmark, scores circuit discovery by integrating faithfulness over circuit sizes. | [arXiv 2504.13151](https://arxiv.org/pdf/2504.13151) | Prism reported a curve and three thresholds but no single comparable number. | **Implemented**: area under the faithfulness curve and area to full faithfulness. These follow the idea, not MIB's exact protocol or datasets. |
| EAP-GP builds the integration path from gradient differences to reduce saturation, reporting up to 17.7% better faithfulness on GPT-2. | [arXiv 2502.06852](https://arxiv.org/html/2502.06852v1) | A drop-in alternative to the straight-line path in `edge_attribution`; a candidate fix for the weak Qwen result. | Next-cycle candidate. |
| HAP: attribution patching to pick a candidate subgraph, then edge pruning; 46% faster at equal faithfulness. | [arXiv 2510.03282](https://arxiv.org/html/2510.03282v1) | Prism prunes nodes by binary search over a ranking; edge-level pruning would give smaller circuits. | Noted. |
| circuit-tracer gained an nnsight engine, so graphs can be generated for any model given a mapping (Jan 2026); Neuronpedia generates graphs with attention (LORSA) nodes on Qwen3-1.7B (Apr 2026); Neuronpedia announced interp-engine (Aug 2026). | [Neuronpedia blog](https://www.neuronpedia.org/blog/assistant-axis), [interp explorer post](https://www.neuronpedia.org/blog/interp-explorer), [homepage](https://neuronpedia.org/) | Bears on roadmap phase 1 (remote backend, transcoder graphs). | Noted; interp-engine's contents were not retrieved. |
| Goodfire released Silico, an agent-assisted tool for inspecting and adjusting models during training (Apr 2026). | [MIT Technology Review](https://www.technologyreview.com/2026/04/30/1136721/this-startups-new-mechanistic-interpretability-tool-lets-you-debug-llms/) | Closest product to Prism's training tracer plus agent. | Noted. |

Measured after implementing: resampled circuits overlap 0.81 (indirect object) and 0.82 (greater-than) by Jaccard on
12 prompts; 39 of 42 and 45 of 52 edges are selected in at least 90% of resamples. No interpretability tool
released in November 2026 turned up in the search.

## 2026-11-22 (later) — second benchmark

| Method | Source | Implemented as | Measured |
|---|---|---|---|
| Greater-than circuit as a reference | Hanna, Liu & Variengien 2023 | `prism/evals.py`, `prism/corpus.py:greater_than_dataset` | 11 of 12 reference components found (MLPs 8–11; heads 5.1, 5.5, 6.9, 7.10, 8.8, 8.11, 9.1; 6.1 missed); 23 of 24 edges follow the paper's wiring; 24 of 156 components keep 90%. |
| Probability-mass metrics over token sets | Same paper's metric | `prism/methods.py:Task` | Direct attribution becomes a first-order decomposition for sets (flagged as not exact). |
| Rank by gradient, verify exactly | Attribution patching practice | `Workspace.exact_head_limit` | Qwen head patching: 80 of 336 heads measured exactly. |

The reference component lists are written from memory of the papers and were not re-fetched; the close match on
both tasks is consistent with them being right, but check the papers before citing these lists.

## 2026-11-22 — circuits (no new survey; built from methods already in the literature)

| Method | Source | Implemented as | Measured |
|---|---|---|---|
| Edge attribution patching | Syed et al. 2023 | `prism/circuit.py:edge_attribution` | Edges into the output sum to the metric gap within 10% (tested). |
| EAP with integrated gradients | Hanna et al. 2024 | Same, `steps` parameter | 12-prompt IOI circuit: 11 of 15 reference heads, top 32 components keep 89% of behaviour vs 2% random. |
| Circuit faithfulness by corrupted-activation patching | Wang et al. 2022; Conmy et al. 2023 (ACDC) | `prism/circuit.py:faithfulness` | Weak on Qwen2.5-0.5B (35% at 32 of 360 components) and uninformative on Pythia-70m (random sets keep 53%). |
| Copy suppression | McDougall et al. 2023 | Used to classify name-mover → negative-name-mover edges in `prism/evals.py` | 6 such edges found; counted separately from the 2022 wiring. |

Sources here are cited from memory of the published papers, not re-fetched this cycle.

Operational note: the first scheduled research run (Nov 21) completed its work but could not push, because its
fresh session had no access to this repository; its changes were lost. The cycle now runs in the session that owns
the pull request.

## 2026-11-19 — baseline survey

| Finding | Source | Relevance | Action |
|---|---|---|---|
| Anthropic's circuit-tracing library builds attribution graphs for open-weights models from pre-trained transcoders; Neuronpedia hosts the interactive front end. Tested up to 14B-parameter models. | [Anthropic](https://anthropic.com/research/open-source-circuit-tracing), [BlackboxNLP 2025 paper](https://aclanthology.org/2025.blackboxnlp-1.14) | Prism's graph uses SAE features and total-effect gradient edges. Transcoder graphs give direct effects and are the stronger method. | Roadmap phase 1: transcoder support and direct-effect graphs. |
| Neuronpedia (April 2026): public beta of an Interpretability Explorer directory; an OpenMOSS circuit-tracing extension with LORSA and QK tracing; circuit-tracer gained Top-K transcoder support. | [Neuronpedia blog](https://www.neuronpedia.org/blog/interp-explorer) | Attention-side (QK) attribution is missing in Prism: we explain what heads write, not why they attend. | Candidate for a later cycle: QK attribution for the top heads. |
| Crosscoder model diffing: the L1 loss can mislabel shared concepts as fine-tune-specific; BatchTopK crosscoders largely fix this. | [Minder et al., NeurIPS 2025](https://arxiv.org/abs/2504.02922v2) | Prism's feature diff reads both checkpoints through the base SAE, which cannot represent genuinely new directions. | Roadmap phase 3: BatchTopK crosscoder diffing with the paper's checks. |
| Delta-Crosscoder for narrow fine-tunes, evaluated on Gemma, Llama and Qwen from 1B to 7B. | [ICLR 2026](https://iclr.cc/virtual/2026/10019264) | Matches the fine-tune tracer's use case (small, localised edits). | Roadmap phase 3. |
| Anthropic Fellows diff tool extends model diffing to models with different architectures (March 2026). | [Anthropic](https://www.anthropic.com/research/diff-tool) | Prism's weight diff needs identical architectures; activation-level diffing across architectures would lift that. | Noted; revisit after crosscoder support. |

### Follow-up, same day: what was built from this survey

| Source idea | Implemented as | Result on GPT-2 small |
|---|---|---|
| Crosscoder diffing with BatchTopK ([Minder et al.](https://arxiv.org/abs/2504.02922v2)) | `prism/crosscoder.py` | On a 20-step fine-tune, every latent stays shared: the edit re-writes existing concepts instead of adding new ones. The shifted-latent ranking is the useful output in that regime, which is the gap Delta-Crosscoder targets. |
| Attention-side tracing ([Neuronpedia blog](https://www.neuronpedia.org/blog/interp-explorer)) | Attention read-out per top head; exact per-head patching | Over 24 prompts, head patching recovers S-inhibition heads 7.9, 8.6, 8.10 and induction heads 5.5, 6.9, none of which direct attribution shows (7.3 falls just outside the top 10). Full QK attribution remains open. |
| Circuit benchmarks from circuit-tracing work ([paper](https://aclanthology.org/2025.blackboxnlp-1.14)) | `prism/evals.py` | All five answer-writing heads found; 60% of upstream heads found; previous-token heads missed at top-10. |

Not verified in this survey: current release versions of SAELens, TransformerLens and nnsight. Check their
release notes directly before depending on new APIs.

## Dec 15: circuits by reward, and a 72B model on a CPU (measured)

- Keep-only over 16 maps (median): the 24 most-credited parts restore 4% of the answer, the 24 most-needed 67%.
  Credit and measured need rank parts with Spearman 0.00–0.39. Credit is a poor guide to what is sufficient.
- Reward search (restored − 0.02 per part): median 90% restored with 20 parts; beats the need ranking at equal size by
  more than 10 points on 12 of 16 maps. Greedy addition from nothing found nothing on GPT-2 capital: no single part pays
  its cost; the parts only work together. Seeding from the need ranking or from a block-first search fixed it.
- Block-first search: scoring blocks costs a median 5.7× fewer runs than scoring every part.
- Risk: 10 of 16 maps have a part whose knockout alone hands the answer to the contrast; ×4 changes the top answer for
  58 of 173 key parts, ×−1 for 98.
- Qwen2.5-72B, one download per pass, every experiment a batch row: 368 runs, 429 GB, 57 min. The most needed blocks
  sit in layers 65–78 (MLP 75: −2.12 corrupted alone), and credit agrees there. But sufficiency needs most of the
  model: 112 most-needed blocks restore 6%, 124 restore 40%, 128 restore 113%; the most-credited 124 restore 80%.
  Dropping single early blocks (attention 22, MLP 20, MLP 30) from the 128 leaves 29–33%. The largest activation is
  364,241× the layer median (layer 2, first token, dimension 5060).

