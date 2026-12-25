# Newest models, Dec 20 2026: weights only

All reads go over HTTP range requests or small file downloads; no model is loaded and no repository code runs.
Run from this directory (outputs land here), then `python bundle.py ../../../web/bundles/newest_dec20.json`.

| script | reads | output |
|---|---|---|
| `lora.py`, `lora2.py`, `lora_read.py` | nchapman/Qwen4-35B-A3B-Heretic-LoRA, the 6 Pareto adapters (download them to `lora/<trial>.st` first) | `planes.pt`, `lora_read.json` |
| `lens.py` | Qwen/Qwen4-35B-A3B `lm_head` and `tokenizer-compat/tokenizer.json` | `lens.json` |
| `i4.py` | PrimeIntellect/INTELLECT-4 vs deepseek-ai/DeepSeek-V4-Flash-Base | `i4.json` |
| `nemo.py` | nvidia/Nemotron-Labs-Cascade-3-30B-A3B vs its base | `nemo.json` |
| `family.py` | base, Nano, Cascade 2, Cascade 3, Omni Reasoning | `family.json` |
| `unbound.py`, `ulens.py` | nokeepai/Qwen4-35B-A3B-Unbound vs Qwen/Qwen4-35B-A3B (needs `planes.pt`) | `unbound.json`, `unbound_dirs.pt`, `ulens.json` |
| `ds41.py`, `dsrouter.py`, `dslens.py` | 0xSero/DeepSeek-V4.1-Flash-1214-Obliterated vs deepseek-ai/DeepSeek-V4.1-Flash-1214 (native FP8/MXFP4) | `ds41.json`, `dsrouter.json`, `dslens.json` |
| `kscreen.py`, `kimi.py` | OBLITERATUS/Kimi-K3.1-Pro-OBLITERATED vs MoonshotAI/Kimi-K3.1-Pro (download `tiktoken.model` first) | `kimi_screen.json`, `kimi.json` |

Then `python uncensor.py ../out_dec20 ../../../web/bundles/newest_dec20.json` adds the `uncensor` section (run `kscreen.py 0 10 20 30 40 50 60 70 80 92`).
