"""Agent map bundle (web/bundles/agent_map.json): multi-step, multi-sentence tool-calling runs, traced layer by layer.

    python scripts/bundles/build_agent_map.py Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-0.5B-Instruct
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from prism.agentmap import TOOLS, build       # noqa: E402
from prism.backend import WhiteBoxModel     # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "web" / "bundles" / "agent_map.json"



def main(names):
    bundle = dict(kind="agent_map", date=time.strftime("%Y-%m-%d"), tools=[t["function"]["name"] for t in TOOLS],
                  method="Plain greedy decoding on the model's chat template with native tool-call and tool-result messages. "
                         "Shares: logit lens after every layer, softmax over the tools' first tokens (read). Effects: margin "
                         "(chosen minus best other) with the full context minus the margin with one sentence or result removed (measured).",
                  models=[])
    for name in names:
        m = WhiteBoxModel.load(name)
        bundle["models"].append(build(m, log=lambda *a: print(*a, flush=True)))
        del m
        OUT.write_text(json.dumps(bundle, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:] or ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"])
