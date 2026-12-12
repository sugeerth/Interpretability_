# Working in this repository (for coding agents)

Prism is an interpretability toolkit for open-weights language models. Tests: `pytest -q` (no network needed, about
two minutes). Style: plain Python, no new dependencies without a reason, every measured claim backed by a test or a
stored result in `web/bundles/`.

## Using Prism as tools

Prism ships a Model Context Protocol server, so you can call its measurements directly.

- Claude Code: `.mcp.json` in this repository registers it (`prism mcp`). Or: `claude mcp add prism -- prism mcp`.
- Codex: add to `~/.codex/config.toml`:

  ```toml
  [mcp_servers.prism]
  command = "prism"
  args = ["mcp"]
  ```

Tools: `prism_check` (run first on any new model), `prism_health`, `prism_sweep`, `prism_analyst`,
`prism_tool_calls`, `prism_experts` (mixture-of-experts models), `prism_frontier` (models larger than memory: weights streamed layer by layer, parts switched off; with `donor`, a causal trace and head swaps), `prism_scan`, `prism_edit` (edit neuron activations, head outputs or the weights themselves, and re-run; `prism edit` on the command line, `--save` writes the edited checkpoint), `prism_ask` (answers an interpretability question from the stored studies; no model is loaded). Each returns a compact JSON summary; pass `out` to write the full result to a file.

Rules of thumb:

1. Call `prism_check` before anything else. If it fails, other results on that model do not add up; say so.
2. Prefer `prism_analyst` over reading a sweep yourself: it tests each claim by switching the part off.
3. Quote numbers exactly as returned, and say which were measured by intervention and which are only credited.
4. Models above about 2B parameters need a GPU for the full sweep; on CPU use `prism_check` with `layout_only: true`, or `prism_frontier`, which runs them by streaming the weights (slow, bandwidth-bound).
