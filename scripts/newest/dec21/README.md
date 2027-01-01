# Newest models, Dec 21 2026: weights only

HTTP range requests only; no model is loaded and no repository code runs. Run from this directory.

| script | reads | output |
|---|---|---|
| `wide.py <repo> <index> <out>` | every residual-stream connection tensor of mistralai/NemoChonk-{Nano-95B-A7B,Flash-422B-A24B}-Preview (download `consolidated.safetensors.index.json` and `params.json` first) | `nano_wide.json`, `flash_wide.json` |
| `decode.py`, `roles.py` | those files | per-block read/write/retention table; `wide_roles.json` |
| `pups.py` | LoyalAI/Pack-of-Pups attention output matrices vs Qwen/Qwen4-35B-A3B (needs `../out_dec20/heretic_plane.pt`) | `pups.json` |
| `wrobel.py` | SlayerLab/Wrobel-1.7B-Base vs LiquidAI/LFM3-1.7B-Base and SlayerLab/Wrobel-1.7B-Preview | `wrobel.json` |

Then `python bundle.py ../../../web/bundles/newest_dec21.json`.
