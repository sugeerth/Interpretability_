# Agent map on bigger models (Kaggle, 2 x T4): Qwen2.5-7B-Instruct in fp16 split over both GPUs, then
# Qwen2.5-14B-Instruct in 4-bit (NF4). Same six multi-step tasks as the CPU runs (prism/agentmap.py).
import gc, subprocess, sys, time
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"], check=False)
from transformers import BitsAndBytesConfig
from prism.agentmap import TOOLS, build
from prism.backend import WhiteBoxModel

res = dict(kind="agent_map", date=time.strftime("%Y-%m-%d"), tools=[t["function"]["name"] for t in TOOLS],
           hardware=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], models=[])
CFG = [("Qwen/Qwen2.5-7B-Instruct", dict(dtype="float16", device_map="auto", max_memory={0: "13GiB", 1: "14GiB"}), "fp16, split over 2 GPUs"),
       ("Qwen/Qwen2.5-14B-Instruct", dict(device_map="auto", max_memory={0: "13GiB", 1: "14GiB"}, torch_dtype=torch.float16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)), "4-bit NF4, split over 2 GPUs")]
for name, kw, how in CFG:
    t0 = time.time()
    try:
        m = WhiteBoxModel.load(name, **kw)
        row = build(m, log=lambda *a: print(*a, flush=True))
        row.update(precision=how, seconds=round(time.time() - t0))
        res["models"].append(row)
    except Exception as e:
        import traceback; traceback.print_exc()
        res.setdefault("errors", []).append(dict(model=name, error=f"{type(e).__name__}: {str(e)[:400]}"))
    emit("agent_map_big", res)                       # after each model, so a later failure keeps the earlier one
    try:
        del m
    except NameError:
        pass
    gc.collect(); torch.cuda.empty_cache()
