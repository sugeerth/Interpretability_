"""Existing small open models on the same inbox world, prompted with instructions and worked examples (no training).

Each model plays both roles through the same protocol as the tiny agent: it reads the email and names the
subagents, then for each named subagent it writes the action. Greedy decoding, the world's grader.

    python scripts/tiny/tiny_agent_baselines.py [N]     # adds "baselines" to web/bundles/tiny_agent.json
"""
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from prism.tiny import world as W   # noqa: E402

MODELS = ["HuggingFaceTB/SmolLM2-360M-Instruct", "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"]
SYSTEM = """You are an email assistant with subagents: calendar, finance, forward.
After the email, a line ">lead:" asks which subagents to call: answer with their names separated by spaces, in the order the email needs them, or "archive" if none is needed (newsletters, promotions).
A line ">calendar:" asks for "add <day> <HH:MM> <sender name>" with day as mon tue wed thu fri sat sun and a 24-hour time.
A line ">finance:" asks for "pay <amount in whole dollars> <company>". A line ">forward:" asks for "fwd <name>".
All lowercase. If the email corrects itself, use the corrected value. If it says no meeting is needed, do not call calendar.
Answer with one line only."""
SHOTS = [W.dataset(1, s, "train")[0] for s in (33, 35, 36, 39, 40, 47, 49)]


def shot_lines():
    out = []
    for e in SHOTS:
        out.append((W.lead_prompt(e), W.lead_answer(e["subs"]).strip()))
        for s in e["subs"]:
            out.append((W.sub_prompt(e, s), e["truth"][s]))
    return out


def main(n=150):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(4)
    emails = W.dataset(600, 1001, "test")[:n]
    shots = shot_lines()
    res = {}
    for name in MODELS[: (3 if n <= 150 else 2)]:
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(name); tok.padding_side = "left"
        m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16).eval()

        def ask(prompts):
            outs = []
            for i in range(0, len(prompts), 8):
                msgs = []
                for p in prompts[i:i + 8]:
                    conv = [{"role": "system", "content": SYSTEM}]
                    for q, a in shots:
                        conv += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
                    conv.append({"role": "user", "content": p})
                    msgs.append(tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True))
                b = tok(msgs, return_tensors="pt", padding=True)
                with torch.no_grad():
                    g = m.generate(**b, max_new_tokens=16, do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id)
                outs += [tok.decode(x[b.input_ids.shape[1]:], skip_special_tokens=True).strip().split("\n")[0] for x in g]
            return outs

        leads = ask([W.lead_prompt(e) for e in emails])
        called = [W.parse_lead(t.lower()) for t in leads]
        jobs = [(i, s) for i, c in enumerate(called) for s in dict.fromkeys(c)]
        outs = ask([W.sub_prompt(emails[i], s) for i, s in jobs])
        acts = [dict() for _ in emails]
        for (i, s), o in zip(jobs, outs):
            acts[i][s] = o.strip().lower()
        ep = [W.grade_episode(e, c, a) for e, c, a in zip(emails, called, acts)]
        kinds = {}
        for e, r in zip(emails, ep):
            kinds.setdefault(e["hard"] or "plain", []).append(r)
        lead = [W.grade_lead(c, e) for e, c in zip(emails, called)]
        res[name] = dict(episode=round(sum(ep) / n, 4), lead=round(sum(lead) / n, 4),
                         by_kind={k: round(sum(v) / len(v), 4) for k, v in sorted(kinds.items())},
                         params=sum(p.numel() for p in m.parameters()), minutes=round((time.time() - t0) / 60, 1),
                         sample=[dict(text=emails[i]["text"], lead=leads[i], actions=acts[i], ok=ep[i]) for i in range(6)])
        print(name, res[name]["episode"], res[name]["by_kind"], flush=True)
        del m
    p = ROOT / "web/bundles/tiny_agent.json"; d = json.loads(p.read_text())
    d["baselines"] = dict(models=res, n=n, shots=len(SHOTS), system=SYSTEM)
    p.write_text(json.dumps(d, separators=(",", ":")))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 150)
