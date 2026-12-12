# GPU job A: the tiny agent's full pipeline on world v2 (generated names), main RL run doubled (800 steps, groups of 16).
import json, os, sys, time
os.environ["TINY_V2"] = "1"; os.environ["TINY_OUT"] = "/kaggle/working/tiny_agent.json"
sys.argv = ["x"]
import build_tiny_agent as B
t0 = time.time()
for st in ["sft_pure", "sft_mixed", "sft_abstain", "sft", "probe", "rl_pure", "rl_big", "rl_zero", "ablations", "oracle", "retrain", "final", "heads", "export"]:
    print("== stage", st, round(time.time() - t0), flush=True)
    try:
        {"sft_pure": lambda: B.stage_sft("teacher", "sft_pure"), "sft_mixed": lambda: B.stage_sft("teacher", "sft_mixed", steps=4000, cold=200),
         "sft_abstain": lambda: B.stage_sft("teacher", "sft_abstain", steps=4000, abstain=True), "sft": lambda: B.stage_sft("teacher", "sft", steps=4000, cold=200, abstain=True),
         "probe": B.stage_probe, "rl_pure": lambda: B.stage_rl("sft_pure", "rl_pure", iters=40, eval_every=10), "rl_big": lambda: B.stage_rl("sft", "rl", iters=800, G=16),
         "rl_zero": lambda: B.stage_rl("sft_abstain", "rl_zero", iters=800, G=16), "ablations": B.stage_ablations, "oracle": lambda: B.stage_sft("truth", "oracle", steps=4000),
         "retrain": B.stage_retrain, "final": B.stage_final, "heads": B.stage_heads, "export": B.stage_export}[st]()
    except Exception as e:
        print("STAGE FAILED", st, type(e).__name__, str(e)[:400], flush=True)
    emit("tiny_agent_gpu", json.loads(open(os.environ["TINY_OUT"]).read()))   # re-emitted after every stage: a timeout still returns what finished
