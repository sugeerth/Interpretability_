# GPU job B: three seeds of every RL setting and of zero-label RL; the same recipe at four model sizes (0.1M to ~14M).
import json, os, sys, time
os.environ["TINY_V2"] = "1"; os.environ["TINY_OUT"] = "/kaggle/working/tiny_sweeps.json"
sys.argv = ["x"]
import build_tiny_agent as B
t0 = time.time()
for st, fn in [("sft", lambda: B.stage_sft("teacher", "sft", steps=4000, cold=200, abstain=True)),
               ("sft_abstain", lambda: B.stage_sft("teacher", "sft_abstain", steps=4000, abstain=True)),
               ("sizes", B.stage_sizes), ("seeds", B.stage_seeds)]:
    print("== stage", st, round(time.time() - t0), flush=True)
    try:
        fn()
    except Exception as e:
        print("STAGE FAILED", st, type(e).__name__, str(e)[:400], flush=True)
    emit("tiny_agent_sweeps", json.loads(open(os.environ["TINY_OUT"]).read()))
