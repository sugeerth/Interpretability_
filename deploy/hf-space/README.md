---
title: Prism
emoji: 🔺
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Prism as a live app (Hugging Face Space)

This folder holds the header a Docker Space needs. To run the live app, where visitors type their own prompts:

1. Create a new Space, SDK "Docker".
2. Push this repository to it, with this file as the Space's `README.md` (the `Dockerfile` at the repository root is used as is).
3. Optional settings (Space → Settings → Variables):
   - `PRISM_MODELS` - comma-separated model ids to offer (default GPT-2 and Pythia-70m). `*` lets visitors load any model id; use only on a private Space.
   - `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` (as a secret) - enables the council of judges and the LLM investigator.

The free CPU tier runs models up to about 1B parameters. Larger ones need a GPU Space and
`PRISM_DTYPE=bfloat16 PRISM_DEVICE_MAP=auto`.
