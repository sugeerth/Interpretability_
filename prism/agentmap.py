"""Agent map: a multi-step tool-using run, every decision read layer by layer and traced to the sentences behind it.

The model runs a task to the end on its own chat template (native tool-call and tool-result messages), with plain
greedy decoding. For every step it records:

* next action (prediction): before writing anything, how likely is a tool call rather than a text reply, after every
  layer (logit lens) and at the output;
* tool choice: after ``{"name": "``, the share of each tool among the tools' first tokens after every layer (logit lens,
  read), and the layer from which the chosen tool leads for good;
* why (measured): each sentence of the system prompt and the user's request, and each earlier tool result, is removed
  in turn and the model re-run; the change in the decision's margin (chosen tool minus best other) is its effect;
* arguments (measured): the same for the first token of each argument value, which shows where a value came from
  (the request, or an earlier tool's result).
"""
from __future__ import annotations

import json
import re

import torch

from .agentic import GREEDY, TOOL_OPEN
from .backend import WhiteBoxModel
from .methods import r

NAME_PREFIX = TOOL_OPEN + '\n{"name": "'


def sentences(text: str) -> list:
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def _msgs(system: list, user: list, history: list) -> list:
    return [{"role": "system", "content": " ".join(system)}, {"role": "user", "content": " ".join(user)}] + history


def _ids(m: WhiteBoxModel, msgs: list, tools: list, prefix: str = ""):
    text = m.tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=False) + prefix
    return m.tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(m.device)


def _call_msgs(name: str, args: dict, result: str) -> list:
    return [{"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": name, "arguments": args}}]},
            {"role": "tool", "name": name, "content": result}]


def _lens(m: WhiteBoxModel, ids) -> torch.Tensor:
    """[L+1, V] logit-lens logits at the last position: after each layer, the last one being the real output."""
    c = m.forward(ids, cache=["resid_pre"])
    L = m.n_layers
    states = torch.stack([c.resid_pre[l][0, -1] for l in range(1, L)] + [c.resid_final[0, -1]])
    lg = m.lens(states).float()
    lg[-1] = c.logits[0, -1].float()
    return lg


def _units(system: list, user: list, history: list) -> list:
    """Every piece of context that can be removed: (label, kind, text, builder of the reduced conversation)."""
    out = []
    for i, s in enumerate(system):
        out.append((f"system {i + 1}", "system", s, lambda i=i: _msgs(system[:i] + system[i + 1:], user, history)))
    for i, s in enumerate(user):
        out.append((f"request {i + 1}", "user", s, lambda i=i: _msgs(system, user[:i] + user[i + 1:], history)))
    for k in range(1, len(history), 2):
        h = history[k]
        def red(k=k):
            hh = [dict(x) for x in history]; hh[k]["content"] = "{}"
            return _msgs(system, user, hh)
        out.append((f"result {k // 2 + 1} ({h['name']})", "result", h["content"], red))
    return out


def _effects(m, units, tools, prefix, metric) -> list:
    full = None
    rows = []
    for label, kind, text, build in units:
        with torch.no_grad():
            v = metric(m.forward(_ids(m, build(), tools, prefix)).logits[0, -1].float())
        rows.append(dict(unit=label, kind=kind, text=text, value=v))
    return rows


def _lead(winner_series: list) -> int | None:
    return next((l for l in range(len(winner_series)) if all(winner_series[l:])), None)


def run(m: WhiteBoxModel, sc: dict, max_steps: int = 4, max_new_tokens: int = 90) -> dict:
    tools, names = sc["tools"], [t["function"]["name"] for t in sc["tools"]]
    first = [m.tok(n, add_special_tokens=False).input_ids[0] for n in names]
    tc = m.tok(TOOL_OPEN, add_special_tokens=False).input_ids[0]
    system, user, history, steps, final = sentences(sc["system"]), sentences(sc["user"]), [], [], None
    L = m.n_layers
    for k in range(max_steps):
        msgs = _msgs(system, user, history)
        ids = _ids(m, msgs, tools)
        with torch.no_grad():
            gen = m.model.generate(ids, max_new_tokens=max_new_tokens, **GREEDY)
        reply = m.tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=False).replace("<|im_end|>", "").strip()
        units = _units(system, user, history)
        # next action: tool call or text, after every layer
        lg = _lens(m, ids)
        p = lg.softmax(-1)
        alt = int(torch.where(torch.arange(p.shape[1]) == tc, torch.zeros_like(p[-1]), p[-1]).argmax())
        act = dict(p_call=[r(float(x), 4) for x in p[:, tc]], top_text=m.tok.decode([alt]), p_text=r(float(p[-1, alt]), 4))
        mt = re.search(re.escape(TOOL_OPEN) + r"\s*(\{.*?\})\s*</tool_call>", reply, re.S) or re.search(re.escape(TOOL_OPEN) + r"\s*(\{.*\})", reply, re.S)
        call = None
        if reply.startswith(TOOL_OPEN) and mt:
            try:
                call = json.loads(mt.group(1))
            except json.JSONDecodeError:
                nm = re.search(r'"name":\s*"([^"]+)"', reply)
                call = {"name": nm.group(1), "arguments": {}} if nm else None
        if not call or call.get("name") not in names:
            final = reply[:300]
            steps.append(dict(step=k + 1, kind="answer", reply=final, act=act))
            break
        name, args = call["name"], call.get("arguments") or {}
        ci = names.index(name)
        # tool choice, after every layer, among the tools' first tokens
        tl = _lens(m, _ids(m, msgs, tools, NAME_PREFIX))[:, first]
        share = tl.softmax(-1)
        lead = _lead([int(row.argmax()) == ci for row in share])
        others = [j for j in range(len(names)) if j != ci]
        margin = lambda lgv: float(lgv[first[ci]] - max(lgv[first[j]] for j in others))
        with torch.no_grad():
            full = margin(m.forward(_ids(m, msgs, tools, NAME_PREFIX)).logits[0, -1].float())
        why = _effects(m, units, tools, NAME_PREFIX, margin)
        for w in why:
            w["effect"] = r(full - w.pop("value"), 3)
        # arguments: the first token of each value
        argrows = []
        for key, val in list(args.items())[:2]:
            at = re.search(r'"' + re.escape(key) + r'":\s*"?', reply)
            if not at:
                continue
            pre = reply[:at.end()]
            alg = _lens(m, _ids(m, msgs, tools, pre))
            top2 = alg[-1].topk(2).indices.tolist()
            a0, a1 = top2
            amargin = lambda lgv, a0=a0, a1=a1: float(lgv[a0] - lgv[a1])
            afull = amargin(alg[-1])
            arow = _effects(m, units, tools, pre, amargin)
            for w in arow:
                w["effect"] = r(afull - w.pop("value"), 3)
            src = max(arow, key=lambda w: w["effect"]) if arow else None
            argrows.append(dict(key=key, value=str(val)[:80], token=m.tok.decode([a0]), runner_up=m.tok.decode([a1]), margin=r(afull, 3),
                                readable_layer=_lead([int(row.argmax()) == a0 for row in alg]), why=arow,
                                source=None if src is None or src["effect"] <= 0 else src["unit"]))
        result = sc["results"].get(name, '{"status": "ok"}')
        steps.append(dict(step=k + 1, kind="call", tool=name, args=args, reply=reply[:200], act=act,
                          shares=[[r(float(x), 4) for x in row] for row in share], lead_layer=lead, margin=r(full, 3),
                          why=why, arguments=argrows, result=result))
        history = history + _call_msgs(name, args, result)
    called = [s["tool"] for s in steps if s["kind"] == "call"]
    return dict(id=sc["id"], title=sc["title"], kind_of_reasoning=sc.get("reasoning", ""), system=system, user=user, tools=names,
                expected=sc["expected"], called=called, correct=called == sc["expected"], steps=steps, final=final, layers=L)
