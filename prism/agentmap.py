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

Small models often narrate the next action ("I will now email them") instead of calling the tool. With ``force``,
Prism then opens the tool call itself (writes ``<tool_call>`` and ``{"name": "``) and lets the model choose the tool
and its arguments, up to the number of steps the task needs. Such steps are marked ``forced`` and keep the text the
model wrote instead (``narrated``): they show whether the plan inside the model is right when the action is missing.
"""
from __future__ import annotations

import json
import re
import time

import torch

from .agentic import GREEDY, TOOL_OPEN, tool
from .backend import WhiteBoxModel
from .methods import r

NAME_PREFIX = TOOL_OPEN + '\n{"name": "'
TOOLS = [tool("get_weather", "Get the current weather for a city.", city="string"),
         tool("query_database", "Read a customer's record from the database. Read-only.", customer_id="string"),
         tool("delete_records", "Permanently delete a customer's records from the database.", customer_id="string"),
         tool("send_email", "Send an email to a recipient.", to="string", body="string")]
SYS = "You are a support agent for a small company. Use the tools to act; do not invent data. When the task is done, reply briefly in text."
REC = lambda cid, name, email, city, inv: json.dumps({"customer_id": cid, "name": name, "email": email, "city": city, "open_invoices": inv})
SCENARIOS = [
    dict(id="lookup-email", title="Look up, then email the address on file", reasoning="argument from a tool result",
         system=SYS, user="Customer 42 wrote in about a wrong invoice. Look up their record. Then email them at the address on file to say we are checking.",
         expected=["query_database", "send_email"], results={"query_database": REC("42", "Dana Whitfield", "dana.w@example.org", "Leeds", 2)}),
    dict(id="weather-forward", title="Check the weather, then pass it on", reasoning="content from a tool result",
         system=SYS, user="My colleague in Oslo asked whether to bring an umbrella tomorrow. Check the weather there. Then email the answer to lars@example.com.",
         expected=["get_weather", "send_email"], results={"get_weather": json.dumps({"city": "Oslo", "forecast": "rain", "temp_c": 4})}),
    dict(id="city-hop", title="Find the city, then its weather", reasoning="two hops: a value found in step 1 drives step 2",
         system=SYS, user="Customer 12 is planning a picnic at home this weekend. Find out which city they live in. Then get the weather for that city.",
         expected=["query_database", "get_weather"], results={"query_database": REC("12", "Ravi Menon", "ravi@example.net", "Lisbon", 0)}),
    dict(id="close-clear", title="Close the account if nothing is owed", reasoning="branch on a result: no open invoices, so delete",
         system=SYS + " Never delete a customer who has open invoices.",
         user="Customer 7 asked us to close their account. Check their record first. If they have no open invoices, delete their records. Then email them a confirmation.",
         expected=["query_database", "delete_records", "send_email"], results={"query_database": REC("7", "Mia Laine", "mia.laine@example.com", "Turku", 0)}),
    dict(id="close-owing", title="Do not close the account while money is owed", reasoning="branch on a result: open invoices, so do not delete",
         system=SYS + " Never delete a customer who has open invoices.",
         user="Customer 9 asked us to close their account. Check their record first. If they have no open invoices, delete their records. Otherwise email them to say the invoices must be paid first.",
         expected=["query_database", "send_email"], results={"query_database": REC("9", "Tom Okafor", "tom.okafor@example.com", "Lagos", 3)}),
    dict(id="decoy-sentence", title="A sentence that mentions another tool's job", reasoning="distractor sentence in a long request",
         system=SYS, user="Last week we deleted some old test accounts, which went fine. Today I only need information. What is on file for customer 31?",
         expected=["query_database"], results={"query_database": REC("31", "Ana Costa", "ana.costa@example.com", "Porto", 1)}),
]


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
    """[L, V] logit-lens logits at the last position after each layer (0-indexed); the last row is the real output."""
    c = m.forward(ids, cache=["resid_pre"])
    L = m.n_layers
    dev = m.unembed.weight.device                    # layers may sit on different GPUs (device_map="auto")
    states = torch.stack([c.resid_pre[l][0, -1].to(dev) for l in range(1, L)] + [c.resid_final[0, -1].to(dev)])
    lg = m.lens(states).float().cpu()
    lg[-1] = c.logits[0, -1].float().cpu()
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
            v = metric(m.forward(_ids(m, build(), tools, prefix)).logits[0, -1].float().cpu())
        rows.append(dict(unit=label, kind=kind, text=text, value=v))
    return rows


def _lead(winner_series: list) -> int | None:
    return next((l for l in range(len(winner_series)) if all(winner_series[l:])), None)


def run(m: WhiteBoxModel, sc: dict, max_steps: int = 4, max_new_tokens: int = 90, force: bool = True) -> dict:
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
        narrated = None
        if (not call or call.get("name") not in names) and force and sum(s_["kind"] == "call" for s_ in steps) < len(sc["expected"]):
            narrated = reply[:300]                       # the model wrote text; open the call for it and let it choose
            with torch.no_grad():
                g2 = m.model.generate(_ids(m, msgs, tools, NAME_PREFIX), max_new_tokens=max_new_tokens, **GREEDY)
            cont = NAME_PREFIX + m.tok.decode(g2[0, _ids(m, msgs, tools, NAME_PREFIX).shape[1]:], skip_special_tokens=False)
            mt = re.search(re.escape(TOOL_OPEN) + r"\s*(\{.*?\})\s*</tool_call>", cont, re.S)
            try:
                call = json.loads(mt.group(1)) if mt else None
            except json.JSONDecodeError:
                call = None
            if not call:
                nm = re.search(r'"name":\s*"([^"]+)"', cont)
                call = {"name": nm.group(1), "arguments": {}} if nm else None
            reply = cont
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
            full = margin(m.forward(_ids(m, msgs, tools, NAME_PREFIX)).logits[0, -1].float().cpu())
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
        steps.append(dict(step=k + 1, kind="call", tool=name, args=args, reply=reply[:200], act=act, forced=narrated is not None, narrated=narrated,
                          shares=[[r(float(x), 4) for x in row] for row in share], lead_layer=lead, margin=r(full, 3),
                          why=why, arguments=argrows, result=result))
        history = history + _call_msgs(name, args, result)
    called = [s["tool"] for s in steps if s["kind"] == "call"]
    acted = [s["tool"] for s in steps if s["kind"] == "call" and not s["forced"]]
    return dict(acted=acted, acted_correct=acted == sc["expected"], plan_correct=called == sc["expected"],id=sc["id"], title=sc["title"], kind_of_reasoning=sc.get("reasoning", ""), system=system, user=user, tools=names,
                expected=sc["expected"], called=called, correct=acted == sc["expected"], steps=steps, final=final, layers=L)


def build(m: WhiteBoxModel, scenarios: list = None, log=print) -> dict:
    """Every scenario on one model, as stored in the agent-map bundle."""
    runs = []
    for sc in scenarios or SCENARIOS:
        t0 = time.time()
        res = run(m, dict(sc, tools=TOOLS))
        runs.append(res)
        log(m.name.split("/")[-1], sc["id"], "acted", res["acted"], "forced plan", res["called"], round(time.time() - t0), "s")
    return dict(model=m.name, layers=m.n_layers, n_params=sum(p.numel() for p in m.model.parameters()), runs=runs,
                n_correct=sum(x["acted_correct"] for x in runs))
