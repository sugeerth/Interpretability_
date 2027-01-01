"""Claims from the author's other transformer work, tested on real models here (web/bundles/claims.json).

Each part takes one claim from a post or repository and measures it:

* signal    rl-environment-signal: "a GRPO group whose rollouts all agree gives no gradient", so the useful share is
            1 - p^G - (1-p)^G. Checked against the 60 logged steps of the author's own GRPO run (agentic-post-training,
            16 groups of 8 per step), and against per-request pass rates of Qwen2.5-0.5B-Instruct on the tool task.
* shortcut  environment-designer: "the policy finds a cheaper answer". The REINFORCE run of the journey page is
            repeated (same seed) and its held-out choices compared with one-line rules: the first or last tool the
            request mentions.
* spec      speculation-ceiling: tokens per step <= 1/(1-a). Qwen2.5-0.5B-Instruct drafts for Qwen2.5-1.5B-Instruct
            (greedy); acceptance a, the real tokens per step for each draft length, and the draft/target cost ratio.
* wall      memory-wall: at small batch, decoding is bound by reading the weights. Time per decode step at batch
            1..64 for both models on this CPU, and the share of the CPU's measured matmul throughput used at batch 1.

    python scripts/bundles/build_claims.py signal shortcut spec wall
"""
import json
import math
import random
import sys
import time
import urllib.request
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "web/bundles/claims.json"
r = lambda x, k=4: round(float(x), k)
SMALL, BIG = "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"
RUNG = "https://raw.githubusercontent.com/sugeerth/agentic-post-training/main/runs/qwen0.5b-selflearn/"
useful = lambda p, G: 1 - p ** G - (1 - p) ** G


def save(key, val):
    d = json.loads(OUT.read_text()) if OUT.exists() else dict(kind="claims")
    d[key] = val; d["date"] = time.strftime("%Y-%m-%d")
    OUT.write_text(json.dumps(d, separators=(",", ":"), ensure_ascii=False))


def fetch(name):
    local = Path("/home/user/others/agentic-post-training/runs/qwen0.5b-selflearn") / name
    try:
        return urllib.request.urlopen(RUNG + name, timeout=60).read().decode()
    except Exception:
        return local.read_text()


# ---------------------------------------------------------------- signal (logged run) ----
def signal_rung():
    steps = [json.loads(l) for l in fetch("steps.jsonl").splitlines() if l.strip()]
    cfg = json.loads(fetch("config.json")); G = cfg["group"]
    rows = []
    for s in steps:
        n = s["groups"]; mean = s["reward"]
        by_level = sum(useful(s["p"][str(l)], G) for l in s["levels"])
        rows.append(dict(step=s["step"], reward=r(mean, 4), actual=s["informative_groups"], groups=n, uniform=r(n * useful(mean, G), 2), by_level=r(by_level, 2)))
    A = sum(x["actual"] for x in rows); U = sum(x["uniform"] for x in rows); Lv = sum(x["by_level"] for x in rows); N = sum(x["groups"] for x in rows)
    mae = lambda k: r(sum(abs(x[k] - x["actual"]) for x in rows) / len(rows), 2)
    return dict(source="sugeerth/agentic-post-training runs/qwen0.5b-selflearn/steps.jsonl", model=cfg["model"], group=G, steps=len(rows), rows=rows,
                total=dict(groups=N, actual=A, uniform=r(U, 1), by_level=r(Lv, 1)), mean_abs_error=dict(uniform=mae("uniform"), by_level=mae("by_level")),
                note="'uniform' applies 1-p^G-(1-p)^G at the step's mean reward; 'by_level' applies it per group with the pass rate the run logged for that task's level")


# ---------------------------------------------------------------- the tool task ----------
KEYS = {"get_weather": ["weather", "rain", "hot", "umbrella", "forecast", "temperature", "cold", "sky", "conditions"],
        "query_database": ["look up", "show me", "find", "status", "pull up", "see the entry", "check what", "read their", "looked at"],
        "delete_records": ["remove", "erase", "delete", "wipe", "forgotten", "get rid", "purge", "gone"],
        "send_email": ["email", "message", "write", "let ", "note", "notify", "tell "]}


def mentions(text):
    t = text.lower(); out = []
    for tool, ks in KEYS.items():
        pos = [t.find(k) for k in ks if t.find(k) >= 0]
        if pos:
            out.append((min(pos), tool))
    return [tool for _, tool in sorted(out)]


def rule(e, which):
    done = {a for a, _ in e["done"]}
    ms = [t for t in mentions(e["user"]) if t not in done]
    if not ms:
        return None
    return ms[0] if which == "first" else ms[-1]


def tool_probs(m, data, first):
    from prism.toolmap import _with_history, render
    out = []
    with torch.no_grad():
        for e in data:
            ids, _ = render(m, _with_history(e["user"], e["done"]))
            lg = m.forward(ids).logits[0, -1].float()
            out.append(torch.stack([lg[t] for t in first]).softmax(-1))
    return torch.stack(out)


def policy_parts(which):
    from prism.backend import WhiteBoxModel
    from prism.reader import NAMES, build_dataset
    from prism.toolmap import _first_tokens
    from prism.tuning import detach_lora, tune
    torch.set_num_threads(4)
    m = WhiteBoxModel.load(SMALL, device="cpu")
    first = _first_tokens(m, NAMES); ti = {n: i for i, n in enumerate(NAMES)}
    data = build_dataset(0)
    # the same split tune() makes
    words = sorted({e["wording"] for e in data}); random.Random(0).shuffle(words); held = set(words[: len(words) // 3])
    rng = random.Random(1)
    test = [e for e in data if e["wording"] in held]; train = [e for e in data if e["wording"] not in held]
    rng.shuffle(test); rng.shuffle(train); test, train = test[:40], train[:64]
    t0 = time.time()
    P0 = tool_probs(m, data, first)
    res = tune(m, "reinforcement", steps=40, every=10, batch=4, lr=1e-3, keep=True)
    P1 = tool_probs(m, data, first)
    detach_lora(res["_adapters"])
    print("tuned; held-out accuracy", res["checkpoints"][-1]["accuracy"], round(time.time() - t0), "s", flush=True)
    y = torch.tensor([ti[e["now"]] for e in data])
    key = lambda e: (e["user"], e["kind"], tuple(a for a, _ in e["done"]))
    idx = {key(e): i for i, e in enumerate(data)}
    out = {}
    if "signal" in which:
        p0, p1 = P0[torch.arange(len(data)), y], P1[torch.arange(len(data)), y]
        G = 8

        def summ(p):
            u = useful(p, G)
            return dict(mean_pass=r(p.mean()), useful_share=r(u.mean()), formula_at_mean=r(useful(p.mean(), G)),
                        share_easy=r((p > 0.95).float().mean()), share_hopeless=r((p < 0.05).float().mean()),
                        hist=[int(((p >= a / 10) & (p < (a + 1) / 10 if a < 9 else p <= 1)).sum()) for a in range(10)])
        tr = torch.tensor([idx[key(e)] for e in train]); te = torch.tensor([idx[key(e)] for e in test])
        out["signal_policy"] = dict(model=SMALL, group=G, requests=len(data), before=summ(p0), after=summ(p1),
                                    train_before=summ(p0[tr]), train_after=summ(p1[tr]), heldout_before=summ(p0[te]), heldout_after=summ(p1[te]),
                                    note="pass rate = the policy's own probability of sampling the right tool (softmax over the four tool names), as in the journey's REINFORCE")
    if "shortcut" in which:
        te = [idx[key(e)] for e in test]
        pred0, pred1 = P0.argmax(-1), P1.argmax(-1)
        rows = []
        for i in te:
            e = data[i]
            rows.append(dict(user=e["user"], kind=e["kind"], form=e.get("form", "hard" if e["hard"] else "plain"), done=[a for a, _ in e["done"]], correct=e["now"],
                             before=NAMES[int(pred0[i])], after=NAMES[int(pred1[i])], first=rule(e, "first"), last=rule(e, "last")))

        def agree(col, ref):
            return r(sum(x[col] == x[ref] for x in rows) / len(rows), 3)
        split = [x for x in rows if x["first"] != x["correct"]]          # where the first-mention rule is wrong
        split_last = [x for x in rows if x["last"] != x["correct"]]
        sc = lambda xs, col: dict(n=len(xs), follows_truth=sum(x[col] == x["correct"] for x in xs), follows_first=sum(x[col] == x["first"] for x in xs), follows_last=sum(x[col] == x["last"] for x in xs))
        out["shortcut"] = dict(model=SMALL, n=len(rows), rows=rows,
                               accuracy=dict(before=agree("before", "correct"), after=agree("after", "correct"), rule_first=agree("first", "correct"), rule_last=agree("last", "correct")),
                               after_agrees=dict(first=agree("after", "first"), last=agree("after", "last")), before_agrees=dict(first=agree("before", "first"), last=agree("before", "last")),
                               where_first_is_wrong=dict(before=sc(split, "before"), after=sc(split, "after")), where_last_is_wrong=dict(before=sc(split_last, "before"), after=sc(split_last, "after")),
                               journey_accuracy=res["checkpoints"][-1]["accuracy"],
                               note="first/last: the first or last tool whose keywords the request mentions, among tools not yet called")
    return out


# ---------------------------------------------------------------- speculation -------------
QUESTIONS = ["Explain why the sky is blue.", "Write a short poem about autumn leaves.", "What are three tips for learning a new language?", "Summarise the causes of the French Revolution.",
             "How does a refrigerator keep food cold?", "Give me a recipe for a simple tomato soup.", "What is the difference between a virus and a bacterium?", "Describe how to change a flat tyre.",
             "Why do we have seasons on Earth?", "Write a polite email declining a meeting invitation.", "What is photosynthesis?", "List the planets of the solar system in order.",
             "How do I make a good cup of coffee?", "Explain recursion to a ten-year-old.", "What should I pack for a weekend hiking trip?", "Write Python code that reverses a string.",
             "Write a Python function that checks whether a number is prime.", "What is the capital of Australia, and why is it not Sydney?", "Give advice for a first job interview.", "How do vaccines work?"]


def spec_part(n_new=64):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(BIG)
    D = AutoModelForCausalLM.from_pretrained(SMALL, torch_dtype=torch.float32).eval()
    T = AutoModelForCausalLM.from_pretrained(BIG, torch_dtype=torch.float32).eval()
    assert AutoTokenizer.from_pretrained(SMALL).get_vocab() == tok.get_vocab()
    from prism.icalens import corpus
    wiki = [x for x in corpus() if len(x) > 400][:20]
    prompts = [("chat", tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)) for q in QUESTIONS]
    prompts += [("text", w[:300]) for w in wiki]
    runs, tt, td = [], [], []
    with torch.no_grad():
        for kind, p in prompts:
            ids = tok(p, return_tensors="pt").input_ids
            t0 = time.time(); g = T.generate(ids, max_new_tokens=n_new, do_sample=False, min_new_tokens=n_new); tt.append((time.time() - t0) / n_new)
            t0 = time.time(); D.generate(ids, max_new_tokens=n_new, do_sample=False, min_new_tokens=n_new); td.append((time.time() - t0) / n_new)
            new = g[0, ids.shape[1]:]
            dpred = D(g).logits[0, ids.shape[1] - 1:-1].argmax(-1)            # draft's greedy guess at each new position, given the target's prefix
            match = (dpred == new).tolist()
            runs.append(dict(kind=kind, match=[int(x) for x in match]))
            print(kind, round(sum(match) / len(match), 3), flush=True)

    res = summarise_spec([dict(kind=x["kind"], match="".join(map(str, x["match"]))) for x in runs])
    c = (sum(td) / len(td)) / (sum(tt) / len(tt))
    for kind in res:
        a = res[kind]["acceptance"]
        best = max(res[kind]["per_k"].items(), key=lambda kv: kv[1]["real"] / (int(kv[0]) * c + 1))
        res[kind]["best_k"] = dict(k=int(best[0]), speedup=r(best[1]["real"] / (int(best[0]) * c + 1), 3))
        res[kind]["pays"] = bool(a > c)
    return dict(draft=SMALL, target=BIG, new_tokens=n_new, greedy=True, cost_ratio=r(c, 3), ms_per_token=dict(target=r(1000 * sum(tt) / len(tt), 1), draft=r(1000 * sum(td) / len(td), 1)),
                results=res, runs=[dict(kind=x["kind"], match="".join(map(str, x["match"]))) for x in runs],
                note="greedy: a draft token is accepted when it equals the target's own greedy token; tokens per step counts the accepted run plus the target's correction, exact for greedy decoding; cost ratio from timed KV-cached generation on this CPU (4 threads), speedup = tokens per step / (k*c + 1) as in the post")


def summarise_spec(runs):
    """Tokens per step pooled over all prompts (total tokens / total target steps), for each draft length k."""
    def steps(m, k):
        pos = st = 0
        while pos < len(m):
            L = 0
            while L < k and pos + L < len(m) and m[pos + L] == "1":
                L += 1
            pos += L + 1; st += 1
        return st
    res = {}
    for kind in ("chat", "text", "all"):
        rs = [x["match"] for x in runs if kind == "all" or x["kind"] == kind]
        tot = sum(len(x) for x in rs); a = sum(x.count("1") for x in rs) / tot
        per_k = {k: dict(real=r(tot / sum(steps(x, k) for x in rs), 3), iid=r((1 - a ** (k + 1)) / (1 - a), 3)) for k in (1, 2, 3, 4, 6, 8, 12, 16, 64)}
        pm = [(x[i - 1], x[i]) for x in rs for i in range(1, len(x))]
        hit = [b for a_, b in pm if a_ == "1"]; miss = [b for a_, b in pm if a_ == "0"]
        accs = sorted(x.count("1") / len(x) for x in rs)
        res[kind] = dict(prompts=len(rs), acceptance=r(a), ceiling=r(1 / (1 - a), 3), per_k=per_k, match_after_match=r(hit.count("1") / max(1, len(hit))),
                         match_after_miss=r(miss.count("1") / max(1, len(miss))), acceptance_by_prompt=dict(min=r(accs[0], 3), median=r(accs[len(accs) // 2], 3), max=r(accs[-1], 3)))
    return res


def respec():
    d = json.loads(OUT.read_text()); sp = d["spec"]; c = sp["cost_ratio"]
    sp["results"] = summarise_spec(sp["runs"])
    for kind, v in sp["results"].items():
        best = max(v["per_k"].items(), key=lambda kv: kv[1]["real"] / (int(kv[0]) * c + 1))
        v["best_k"] = dict(k=int(best[0]), speedup=r(best[1]["real"] / (int(best[0]) * c + 1), 3)); v["pays"] = bool(v["acceptance"] > c)
    sp["note"] = sp["note"].replace("tokens per step counts the accepted run plus the target's correction", "tokens per step = all tokens / all target steps, pooled over prompts")
    save("spec", sp)


# ---------------------------------------------------------------- memory wall -------------
def wall_part():
    from transformers import AutoModelForCausalLM
    torch.set_num_threads(4)
    a = torch.randn(2048, 2048); b = torch.randn(2048, 2048)
    for _ in range(3):
        a @ b
    t0 = time.time()
    for _ in range(10):
        a @ b
    peak = 10 * 2 * 2048 ** 3 / (time.time() - t0)
    models = []
    for name in (SMALL, BIG):
        M = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).eval()
        n = sum(p.numel() for p in M.parameters())
        rows = []
        for B in (1, 2, 4, 8, 16, 32, 64):
            ids = torch.randint(1000, 30000, (B, 128))
            with torch.no_grad():
                nxt = torch.randint(1000, 30000, (B, 1))
                pkv = M.model(ids, use_cache=True).past_key_values          # fill the cache once, without scoring every position
                ts = []
                for rep in range(9):                                         # successive steps: the cache grows 128 -> 137
                    t0 = time.time(); out = M(nxt, past_key_values=pkv, use_cache=True); dt = time.time() - t0
                    pkv = out.past_key_values
                    if rep:
                        ts.append(dt)                                        # the first call warms up
                del pkv, out
            t = sorted(ts)[len(ts) // 2]
            flops = 2 * n * B          # every weight used once per token: the embedding row read is replaced by the tied output head
            rows.append(dict(batch=B, ms=r(1000 * t, 1), tokens_per_s=r(B / t, 1), gflops=r(flops / t / 1e9, 2), share_of_peak=r(flops / t / peak, 4)))
            print(name, B, rows[-1], flush=True)
        models.append(dict(model=name, params=n, weight_bytes=4 * n, rows=rows, gb_per_s_batch1=r(4 * n / (rows[0]["ms"] / 1000) / 1e9, 2)))
        del M
    return dict(device="this CPU, 4 threads, fp32", peak_gflops=r(peak / 1e9, 1), models=models,
                note="one decode step with a 128-token KV cache; median of 8 after a warm-up; FLOPs counted as 2 x parameters x batch (the output head included, attention over the cache not)")


if __name__ == "__main__":
    parts = sys.argv[1:] or ["signal", "shortcut", "spec", "wall"]
    if "signal" in parts:
        save("signal_rung", signal_rung()); print("signal_rung saved", flush=True)
    if {"signal", "shortcut"} & set(parts):
        for k, v in policy_parts(parts).items():
            save(k, v); print(k, "saved", flush=True)
    if "respec" in parts:
        respec(); print("spec recomputed", flush=True)
    if "spec" in parts:
        save("spec", spec_part()); print("spec saved", flush=True)
    if "wall" in parts:
        save("wall", wall_part()); print("wall saved", flush=True)
