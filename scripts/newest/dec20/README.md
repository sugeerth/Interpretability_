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
