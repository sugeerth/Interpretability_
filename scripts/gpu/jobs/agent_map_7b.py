# Qwen2.5-7B-Instruct on the agent map: 4-bit NF4 weights with fp32 compute over 2 x T4 (fp16 compute overflows: "!" tokens).
import gc, subprocess, sys, time
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"], check=False)
from transformers import BitsAndBytesConfig
from prism.agentmap import TOOLS, build
from prism.backend import WhiteBoxModel

res = dict(kind="agent_map", date=time.strftime("%Y-%m-%d"), tools=[t["function"]["name"] for t in TOOLS],
           hardware=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], models=[])
t0 = time.time()
m = WhiteBoxModel.load("Qwen/Qwen2.5-7B-Instruct", device_map="auto", max_memory={0: "13GiB", 1: "14GiB"}, torch_dtype=torch.float32,
                       quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float32))
row = build(m, log=lambda *a: print(*a, flush=True))
row.update(precision="4-bit NF4 weights, fp32 compute, split over 2 GPUs", seconds=round(time.time() - t0))
res["models"].append(row)
emit("agent_map_7b", res)
