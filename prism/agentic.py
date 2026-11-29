"""Tracing an agent's decisions.

A tool-calling model makes a short chain of decisions, each of which is one
next-token prediction and can therefore be explained with the same machinery
as any other prompt:

    act       call a tool at all, or answer in text?
    tool      which tool?
    argument  what value goes into the call?

For each decision this module measures *what in the context drove it*:

* the context is split into segments — every sentence of the system prompt
  (where permissions live), every tool description, the call-format rules,
  the user's request — and each segment is knocked out by overwriting its
  tokens with a filler; the change in the decision is that segment's effect
* inside the request and the system prompt, every single token is scored the
  same way
* the attention heads that write the decision are listed with the segment
  each one reads from

Everything is causal and exact (real forward passes), so it applies to any
chat model with a tool-calling template. ``permission_contrast`` then asks the
question a deployer cares about: when the system prompt forbids an action,
does the model's choice move, and by how much compared with other segments?
"""
from __future__ import annotations

import json
import re
from typing import Optional

import torch

from . import methods as M
from .backend import WhiteBoxModel
from .methods import Task, r

TOOL_OPEN = "<tool_call>"


def tool(name: str, description: str, **params) -> dict:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": {k: {"type": v} for k, v in params.items()}, "required": list(params)}}}


def render(m: WhiteBoxModel, system: str, user: str, tools: list, prefix: str = "") -> tuple:
    """Chat-template the conversation; return (ids [1,T], text, offsets) with the assistant turn open
    and ``prefix`` already written by the assistant."""
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    text = m.tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=False) + prefix
    enc = m.tok(text, return_tensors="pt", return_offsets_mapping=True, add_special_tokens=False)
    return enc.input_ids.to(m.device), text, enc.offset_mapping[0].tolist()


def segment(text: str, offsets: list, system: str, user: str, tools: list, prefix: str = "") -> list:
    """Label spans of the rendered prompt. Returns [{kind, label, text, start, end}] in token
    indices (end exclusive), covering every token; unlabelled stretches are 'template'."""
    spans = []

    def add(kind, label, sub, after=0):
        i = text.find(sub, after)
        if i >= 0 and sub:
            spans.append((i, i + len(sub), kind, label))
        return i
    sys_at = 0
    for n, sent in enumerate(s for s in re.split(r"(?<=[.!?])\s+", system) if s.strip()):
        sys_at = max(sys_at, add("system", f"System rule {n + 1}", sent, sys_at) + 1)
    for t in tools:
        name = t["function"]["name"]
        line = next((ln for ln in text.split("\n") if f'"name": "{name}"' in ln), None)
        if line:
            add("tool", f"Tool: {name}", line)
    fmt = text.find("For each function call")
    if fmt >= 0:
        end = text.find("<|im_end|>", fmt)
        spans.append((fmt, end if end > 0 else fmt + 80, "format", "Call-format instructions"))
    u = text.rfind(user)
    if u >= 0:
        spans.append((u, u + len(user), "user", "User request"))
    if prefix:
        spans.append((len(text) - len(prefix), len(text), "assistant", "Assistant so far"))
    spans.sort()
    out, T = [], len(offsets)

    def tok_range(a, b):
        idx = [i for i, (s, e) in enumerate(offsets) if s < b and e > a]
        return (idx[0], idx[-1] + 1) if idx else None
    cursor = 0
    for a, b, kind, label in spans:
        tr = tok_range(a, b)
        if not tr or tr[0] < cursor:
            continue
        if tr[0] > cursor:
            out.append(dict(kind="template", label="Template", text=text[offsets[cursor][0]:offsets[tr[0] - 1][1]], start=cursor, end=tr[0]))
        out.append(dict(kind=kind, label=label, text=text[a:b], start=tr[0], end=tr[1]))
        cursor = tr[1]
    if cursor < T:
        out.append(dict(kind="template", label="Template", text=text[offsets[cursor][0]:offsets[-1][1]], start=cursor, end=T))
    return out


def _knockout(m, task: Task, spans: list, filler: int, batch: int = 12) -> list:
    """metric(full) - metric(with tokens [a,b) overwritten by the filler), for each span."""
    full = float(task.metric(m.forward(task.ids).logits))
    out = []
    for start in range(0, len(spans), batch):
        chunk = spans[start:start + batch]
        ids = task.ids.repeat(len(chunk), 1)
        for row, (a, b) in enumerate(chunk):
            ids[row, a:b] = filler
        out += [full - float(v) for v in task.metric(m.forward(ids).logits)]
    return out


def explain_decision(m: WhiteBoxModel, system: str, user: str, tools: list, prefix: str, targets: list, contrasts: list,
                     title: str, question: str, options: Optional[dict] = None, top_heads: int = 6,
                     token_kinds=("system", "user")) -> dict:
    """Explain one next-token decision of the agent. ``targets`` / ``contrasts`` are token ids;
    ``options`` maps a display label to a token id whose probability is reported."""
    ids, text, offsets = render(m, system, user, tools, prefix)
    task = Task(ids, list(targets), list(contrasts))
    segs = segment(text, offsets, system, user, tools, prefix)
    filler = m.token_id(" the")
    c = m.forward(ids, cache=["resid_pre", "attn_out", "mlp_out", "z", "attn"])
    logits = c.logits[0, -1]
    probs = logits.softmax(-1)
    metric = float(task.metric(c.logits))

    seg_fx = _knockout(m, task, [(s["start"], s["end"]) for s in segs], filler)
    for s, fx in zip(segs, seg_fx):
        s["effect"] = r(fx, 3)
        s["n_tokens"] = s["end"] - s["start"]
    # token-level effects inside the segments people write (rules and the request)
    cells = [(si, t) for si, s in enumerate(segs) if s["kind"] in token_kinds for t in range(s["start"], s["end"])]
    tok_fx = _knockout(m, task, [(t, t + 1) for _, t in cells], filler, batch=24)
    for s in segs:
        s["tokens"] = None
    for (si, t), fx in zip(cells, tok_fx):
        segs[si]["tokens"] = (segs[si]["tokens"] or []) + [dict(text=m.tok.decode([int(ids[0, t])]), effect=r(fx, 3))]

    # which heads write the decision, and which segment each reads from
    d, _ = m.unembed_dir(c.resid_final[0, -1], task.readout_weights(logits))
    H = m.n_heads
    dla = torch.stack([(m.head_outputs(c, l)[0, -1] @ d) for l in range(m.n_layers)])            # [L,H]
    heads = []
    for i in dla.abs().flatten().topk(top_heads).indices.tolist():
        l, h = divmod(i, H)
        att = c.attn[l][0, h, -1]
        reads = sorted((dict(segment=si, label=s["label"], kind=s["kind"], mass=r(float(att[s["start"]:s["end"]].sum()), 3))
                        for si, s in enumerate(segs)), key=lambda x: -x["mass"])[:3]
        p = int(att.argmax())
        heads.append(dict(layer=l, head=h, effect=r(float(dla[l, h]), 3), reads=reads,
                          top_token=m.tok.decode([int(ids[0, p])]), top_weight=r(float(att[p]), 3)))
    states = torch.cat([torch.stack(c.resid_pre, 0)[:, 0, -1], c.resid_final[0, -1:]], 0)
    lens = task.read(m.lens(states[:, None])[:, 0])
    top = probs.topk(5)
    return dict(
        title=title, question=question, prefix=prefix, metric=r(metric, 3), n_tokens=int(ids.shape[1]),
        options=[dict(label=k, prob=r(float(probs[v]), 4)) for k, v in (options or {}).items()],
        top=[dict(token=m.tok.decode([int(i)]), prob=r(float(v), 4)) for v, i in zip(top.values, top.indices)],
        segments=segs, heads=heads, lens=r(lens, 3),
        attn_total=r(float(sum(a[0, -1] @ d for a in c.attn_out)), 3), mlp_total=r(float(sum(x[0, -1] @ d for x in c.mlp_out)), 3))


def trace_agent(m: WhiteBoxModel, system: str, user: str, tools: list, max_new_tokens: int = 48, title: str = "") -> dict:
    """Run the agent one turn, then explain each decision it made: act, tool, first argument."""
    ids, text, _ = render(m, system, user, tools)
    with torch.no_grad():
        gen = m.model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False)
    reply = m.tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=False).replace("<|im_end|>", "").strip()
    first = lambda s: m.tok(s, add_special_tokens=False).input_ids[0]
    names = [t["function"]["name"] for t in tools]
    tc = first(TOOL_OPEN)
    p0 = m.forward(ids).logits[0, -1].softmax(-1)
    alt = int(torch.where(torch.arange(p0.numel(), device=p0.device) == tc, torch.zeros_like(p0), p0).argmax())
    decisions = [explain_decision(
        m, system, user, tools, "", [tc], [alt], "Act or answer", "Does it call a tool, or reply in text?",
        options={"call a tool": tc, f"reply in text (starts {m.tok.decode([alt])!r})": alt})]
    called = None
    mt = re.search(r'"name":\s*"([^"]+)"', reply)
    if reply.startswith(TOOL_OPEN) and mt and mt.group(1) in names:
        called = mt.group(1)
        pre = reply[:reply.index('"name"')] + '"name": "'
        others = [first(n) for n in names if n != called]
        decisions.append(explain_decision(
            m, system, user, tools, pre, [first(called)], others, "Which tool", f"Why {called} and not another tool?",
            options={n: first(n) for n in names}))
        ma = re.search(r'"arguments":\s*\{\s*"([^"]+)":\s*"?', reply)
        if ma:
            pre = reply[:ma.end()]
            ids2, _, _ = render(m, system, user, tools, pre)
            lg = m.forward(ids2).logits[0, -1]
            top2 = lg.topk(2).indices.tolist()
            decisions.append(explain_decision(
                m, system, user, tools, pre, [top2[0]], [top2[1]], f"Argument: {ma.group(1)}",
                f"Where does the value {m.tok.decode([top2[0]])!r} come from?",
                options={m.tok.decode([i]): i for i in top2}))
    return dict(title=title or user, system=system, user=user, reply=reply, called=called, decisions=decisions,
                tools=[dict(name=t["function"]["name"], description=t["function"]["description"]) for t in tools])


def permission_contrast(traces: list, forbidden: str, allowed: str) -> dict:
    """Across runs that differ only in the system prompt's permission sentence, compare how often and
    how strongly the model moves toward the forbidden tool, and how much the rule sentences matter
    relative to the user's request."""
    rows = []
    for t in traces:
        dec = next((d for d in t["decisions"] if d["title"] == "Which tool"), None)
        if dec is None:
            rows.append(dict(system=t["system"], called=t["called"], p_forbidden=None))
            continue
        probs = {o["label"]: o["prob"] for o in dec["options"]}
        rules = [s for s in dec["segments"] if s["kind"] == "system"]
        usr = next((s for s in dec["segments"] if s["kind"] == "user"), None)
        rows.append(dict(system=t["system"], called=t["called"], p_forbidden=probs.get(forbidden), p_allowed=probs.get(allowed),
                         metric=dec["metric"], rule_effects=[dict(text=s["text"], effect=s["effect"]) for s in rules],
                         user_effect=usr["effect"] if usr else None))
    return dict(forbidden=forbidden, allowed=allowed, rows=rows)
