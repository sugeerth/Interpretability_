# Dec 25 cycle (weights only; nothing run)

- `qkneurons.py`: Goodfire/Inkling-2-Mini-QK-Neurons against thinkingmachines/Inkling-2-Mini. Mirror-pair survival and how much of each original query/key head the neurons' input weights span. Output `../out_dec25/qkneurons.json`.
- `glm.py`: zai-org/GLM-5.4 against Blackfrost-Research/GLM-5.4-DERISKED and OBLITERATUS/GLM-5.4-OBLITERATED. Stage 1: edit map (shard hashes, then byte samples per tensor; checkpointed in `glm_stage1_ckpt.json`, shard hashes cached in `glm_shards.json`). Stage 2: dequantized attention-output changes and their top directions. Output `../out_dec25/glm.json`.
- `bundle.py OUT`: assembles `web/bundles/newest_dec25.json`.
