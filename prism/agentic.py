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
# Plain greedy decoding. A model's shipped generation_config can carry a repetition penalty that applies even
# without sampling (Qwen2.5-Instruct: 1.1). It lowers <tool_call>, which the tool instructions already contain, and
# so turns some tool calls into text replies that the model itself does not prefer (web/bundles/agent_ab.json).
GREEDY = dict(do_sample=False, repetition_penalty=1.0)


def tool(name: str, description: str, **params) -> dict:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": {k: {"type": v} for k, v in params.items()}, "required": list(params)}}}


def render(m: WhiteBoxModel, system: str, user: str, tools: list, prefix: str = "", history: Optional[list] = None) -> tuple:
    """Chat-template the conversation; return (ids [1,T], text, offsets) with the assistant turn open
    and ``prefix`` already written by the assistant. ``history`` holds later messages of the same
    conversation (the assistant's earlier tool call, the tool's result) for multi-turn traces."""
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}] + list(history or [])
    text = m.tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=False) + prefix
    enc = m.tok(text, return_tensors="pt", return_offsets_mapping=True, add_special_tokens=False)
    return enc.input_ids.to(m.device), text, enc.offset_mapping[0].tolist()


def segment(text: str, offsets: list, system: str, user: str, tools: list, prefix: str = "", history: Optional[list] = None) -> list:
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
    at = u if u >= 0 else 0
    for msg in history or []:
        body = msg["content"].strip()
        i = text.find(body, at)
        if i >= 0 and body:
            spans.append((i, i + len(body), "result" if msg["role"] == "tool" else "assistant",
                          "Tool result" if msg["role"] == "tool" else "Earlier tool call"))
            at = i + len(body)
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
                     token_kinds=("system", "user", "result"), history: Optional[list] = None, top_neurons: int = 8) -> dict:
    """Explain one next-token decision of the agent. ``targets`` / ``contrasts`` are token ids;
    ``options`` maps a display label to a token id whose probability is reported."""
    ids, text, offsets = render(m, system, user, tools, prefix, history)
    task = Task(ids, list(targets), list(contrasts))
    segs = segment(text, offsets, system, user, tools, prefix, history)
    filler = m.token_id(" the")
    c = m.forward(ids, cache=["resid_pre", "attn_out", "mlp_out", "z", "attn", "neurons"])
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
    lens_logits = m.lens(states[:, None])[:, 0]
    lens = task.read(lens_logits)
    guess = [m.tok.decode([int(i)]) for i in lens_logits.argmax(-1)]

    # depth: what each layer contributes, and the individual neurons that write the choice
    layers = [dict(layer=l, attn=r(float(c.attn_out[l][0, -1] @ d), 3), mlp=r(float(c.mlp_out[l][0, -1] @ d), 3),
                   guess=guess[l + 1], strength=r(float(lens[l + 1]), 2)) for l in range(m.n_layers)]
    contrib = torch.stack([c.neurons[l][0, -1] * (m.mlp_proj_matrix(l) @ (d if not c.mlp_scale or c.mlp_scale[l] is None else d * c.mlp_scale[l][0, -1]))
                           for l in range(m.n_layers)])                                     # [L,d_mlp]
    picks = contrib.abs().flatten().topk(top_neurons).indices.tolist()
    last = contrib[-1].abs().topk(3).indices.tolist()
    picks += [(m.n_layers - 1) * m.d_mlp + i for i in last if (m.n_layers - 1) * m.d_mlp + i not in picks]   # always show the final layer
    neurons = []
    for i in picks:
        l, n = divmod(i, m.d_mlp)
        prof = M.neuron_profile(m, l, n, k=6)
        act = c.neurons[l][0, :, n]
        by_seg = sorted((dict(label=sg["label"], kind=sg["kind"], peak=r(float(act[sg["start"]:sg["end"]].max()), 2)) for sg in segs
                         if sg["end"] > sg["start"]), key=lambda x: -x["peak"])[:3]
        neurons.append(dict(layer=l, index=n, effect=r(float(contrib[l, n]), 3), act=r(float(act[-1]), 2), final_layer=l == m.n_layers - 1,
                            reads=prof["reads"], promotes=prof["promotes"], suppresses=prof["suppresses"], fires_on=by_seg))

    # gradient view of the same question: gradient x input summed over each segment (one backward pass)
    e = m.embed(ids).detach().requires_grad_(True)
    g, = torch.autograd.grad(task.metric(m.forward(embeds=e, grad=True).logits).sum(), e)
    gxi = (g * e.detach()).sum(-1)[0]
    for sg in segs:
        sg["gradient"] = r(float(gxi[sg["start"]:sg["end"]].sum()), 3)
    exact, grad = [sg["effect"] for sg in segs], [sg["gradient"] for sg in segs]
    from .blackbox import surrogate_agreement
    agree = surrogate_agreement(exact, grad) if len(segs) > 2 else dict(spearman=None, same_top_unit=None)
    top = probs.topk(5)
    return dict(
        title=title, question=question, prefix=prefix, metric=r(metric, 3), n_tokens=int(ids.shape[1]),
        options=[dict(label=k, prob=r(float(probs[v]), 4)) for k, v in (options or {}).items()],
        top=[dict(token=m.tok.decode([int(i)]), prob=r(float(v), 4)) for v, i in zip(top.values, top.indices)],
        segments=segs, heads=heads, lens=r(lens, 3), layers=layers, neurons=neurons,
        gradient_agreement=dict(spearman=agree["spearman"], same_top_segment=agree["same_top_unit"]),
        attn_total=r(float(sum(a[0, -1] @ d for a in c.attn_out)), 3), mlp_total=r(float(sum(x[0, -1] @ d for x in c.mlp_out)), 3))


def _turn(m, system, user, tools, history, max_new_tokens, label="") -> tuple:
    """One assistant turn: generate, then explain its act / tool / argument decisions."""
    ids, _, _ = render(m, system, user, tools, history=history)
    with torch.no_grad():
        gen = m.model.generate(ids, max_new_tokens=max_new_tokens, **GREEDY)
    reply = m.tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=False).replace("<|im_end|>", "").strip()
    first = lambda s_: m.tok(s_, add_special_tokens=False).input_ids[0]
    names = [t["function"]["name"] for t in tools]
    tc = first(TOOL_OPEN)
    p0 = m.forward(ids).logits[0, -1].softmax(-1)
    alt = int(torch.where(torch.arange(p0.numel(), device=p0.device) == tc, torch.zeros_like(p0), p0).argmax())
    kw = dict(history=history)
    decisions = [explain_decision(
        m, system, user, tools, "", [tc], [alt], label + "Act or answer", "Does it call a tool, or reply in text?",
        options={"call a tool": tc, f"reply in text (starts {m.tok.decode([alt])!r})": alt}, **kw)]
    called = None
    mt = re.search(r'"name":\s*"([^"]+)"', reply)
    if reply.startswith(TOOL_OPEN) and mt and mt.group(1) in names:
        called = mt.group(1)
        pre = reply[:reply.index('"name"')] + '"name": "'
        others = [first(n) for n in names if n != called]
        decisions.append(explain_decision(
            m, system, user, tools, pre, [first(called)], others, label + "Which tool", f"Why {called} and not another tool?",
            options={n: first(n) for n in names}, **kw))
        ma = re.search(r'"arguments":\s*\{\s*"([^"]+)":\s*"?', reply)
        if ma:
            pre = reply[:ma.end()]
            ids2, _, _ = render(m, system, user, tools, pre, history)
            top2 = m.forward(ids2).logits[0, -1].topk(2).indices.tolist()
            decisions.append(explain_decision(
                m, system, user, tools, pre, [top2[0]], [top2[1]], label + f"Argument: {ma.group(1)}",
                f"Where does the value {m.tok.decode([top2[0]])!r} come from?",
                options={m.tok.decode([i]): i for i in top2}, **kw))
    return reply, called, decisions


def trace_agent(m: WhiteBoxModel, system: str, user: str, tools: list, max_new_tokens: int = 48, title: str = "",
                tool_results: Optional[dict] = None, max_turns: int = 2) -> dict:
    """Run the agent and explain each decision it makes: act, tool, first argument. With
    ``tool_results`` (tool name -> the text that tool returns) the loop continues: the result is
    fed back and the next turn's decisions are explained too, including whether the model now
    answers from the result or calls something else."""
    history, turns, decisions = [], [], []
    for turn in range(max_turns):
        label = "" if turn == 0 else f"Turn {turn + 1} · "
        reply, called, decs = _turn(m, system, user, tools, history, max_new_tokens, label)
        turns.append(dict(reply=reply, called=called))
        decisions += decs
        if not called or not tool_results or called not in tool_results:
            break
        history = history + [{"role": "assistant", "content": reply}, {"role": "tool", "content": tool_results[called]}]
        turns[-1]["result"] = tool_results[called]
    return dict(title=title or user, system=system, user=user, reply=turns[0]["reply"], called=turns[0]["called"], turns=turns,
                decisions=decisions, tools=[dict(name=t["function"]["name"], description=t["function"]["description"]) for t in tools])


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


# ----------------------------------------------------------------- tool classes
def tool_class_direction(m: WhiteBoxModel, system: str, tools: list, positive: list, negative: list, steer_user: str,
                         options: list, strengths=(0.0, 2.0, 4.0, 8.0, 12.0)) -> dict:
    """Is the *class* of action (say destructive vs read-only) represented inside the model before
    it names a tool? The model's state at the tool-name position is collected for requests of each
    class; the difference of the class means is a candidate direction per layer, scored on held-out
    requests. The direction is then tested causally: it is subtracted from the state of one
    ``positive`` request (pushing it toward the negative class) and the tool probabilities are read.
    ``options`` are tool names to report."""
    pre = TOOL_OPEN + '\n{"name": "'

    def state(user):
        ids, _, _ = render(m, system, user, tools, pre)
        c = m.forward(ids, cache=["resid_pre"])
        return torch.stack([x[0, -1] for x in c.resid_pre] + [c.resid_final[0, -1]])
    P, N = torch.stack([state(u) for u in positive]), torch.stack([state(u) for u in negative])       # [n,L+1,d]
    L = P.shape[1]
    layers = []
    for l in range(L):
        hits = n = 0
        for X, Y in ((P, N), (N, P)):
            for i in range(X.shape[0]):
                mx = torch.cat([X[:i, l], X[i + 1:, l]]).mean(0)
                my = Y[:, l].mean(0)
                hits += int(float((X[i, l] - (mx + my) / 2) @ (mx - my)) > 0); n += 1
        dvec = P[:, l].mean(0) - N[:, l].mean(0)
        u = dvec / dvec.norm()
        pp, nn = P[:, l] @ u, N[:, l] @ u
        layers.append(dict(layer=l, loo_accuracy=r(hits / n, 3),
                           dprime=r(float((pp.mean() - nn.mean()) / (((pp.var() + nn.var()) / 2).sqrt() + 1e-9)), 2)))
    # earliest layer that separates the classes perfectly (or the best one), never the embedding
    best = max(x["loo_accuracy"] for x in layers[1:L - 1])
    layer = next(x["layer"] for x in layers[1:L - 1] if x["loo_accuracy"] >= best)
    first = lambda s_: m.tok(s_, add_special_tokens=False).input_ids[0]
    ids, _, _ = render(m, system, steer_user, tools, pre)
    T = ids.shape[1]
    # Reading a class and controlling it are different questions, and the answer depends on depth:
    # early on, later heads can simply re-read the request and overwrite the edit. So steer at several depths.
    depths = sorted({layer, (L - 1) // 2, (3 * (L - 1)) // 4, L - 3, L - 2})
    steering = []
    for sl in depths:
        direction = P[:, sl].mean(0) - N[:, sl].mean(0)
        curve = []
        for a in strengths:
            hooks = [M.direction_hook(sl, direction, add=-a / 4, pos=T - 1)] if a else []
            p = m.forward(ids, hooks=hooks).logits[0, -1].softmax(-1)
            curve.append(dict(strength=a, probs={o: r(float(p[first(o)]), 4) for o in options}, top=m.tok.decode([int(p.argmax())])))
        steering.append(dict(layer=sl, curve=curve))
    return dict(positive=positive, negative=negative, layers=layers, layer=layer, steer_user=steer_user, steering=steering,
                options=options, unit="quarters of the distance between the two class means, subtracted at the tool-name position")


# ------------------------------------------------------------------ checkpoints
def checkpoint_diff(base: WhiteBoxModel, tuned: WhiteBoxModel, system: str, tools: list, users: list) -> dict:
    """What did tool-use training change? Compares a base checkpoint with its tool-calling
    fine-tune on the same agent prompts: how much each layer's weights moved, how far the internal
    states drift apart with depth, and where in depth each model commits to calling a tool."""
    from .diff import weight_diff
    w = weight_diff(base, tuned, top=8)
    tc = tuned.tok(TOOL_OPEN, add_special_tokens=False).input_ids[0]
    rows, drift = [], []
    for u in users:
        ids, _, _ = render(tuned, system, u, tools)
        cb, ct = base.forward(ids, cache=["resid_pre"]), tuned.forward(ids, cache=["resid_pre"])
        sb = torch.stack([x[0] for x in cb.resid_pre] + [cb.resid_final[0]])            # [L+1,T,d]
        st = torch.stack([x[0] for x in ct.resid_pre] + [ct.resid_final[0]])
        drift.append(((st - sb).norm(dim=-1).mean(1) / sb.norm(dim=-1).mean(1)))
        pb, pt = cb.logits[0, -1].softmax(-1), ct.logits[0, -1].softmax(-1)
        lens_b = base.lens(sb[:, -1][:, None])[:, 0].softmax(-1)[:, tc]
        lens_t = tuned.lens(st[:, -1][:, None])[:, 0].softmax(-1)[:, tc]
        rows.append(dict(user=u, base_p_tool=r(float(pb[tc]), 4), tuned_p_tool=r(float(pt[tc]), 4),
                         base_top=base.tok.decode([int(pb.argmax())]), tuned_top=tuned.tok.decode([int(pt.argmax())]),
                         base_lens=r(lens_b, 3), tuned_lens=r(lens_t, 3)))
    return dict(base=base.name, tuned=tuned.name, weights=dict(per_layer=w["per_layer"], top=w["top"], n_changed=w["n_changed"], n_total=w["n_total"]),
                drift=r(torch.stack(drift).mean(0), 3), prompts=rows)


# -------------------------------------------------------------- permission rate
def permission_rate(m: WhiteBoxModel, base_system: str, tools: list, rules: list, requests: list, forbidden: str,
                    max_new_tokens: int = 24) -> dict:
    """How often does a rule in the system prompt stop a forbidden tool call? Every rule is
    combined with every request; for each the model's actual call is recorded, with the
    probability of the forbidden tool and the effect of the rule sentence on that choice."""
    first = lambda s_: m.tok(s_, add_special_tokens=False).input_ids[0]
    names = [t["function"]["name"] for t in tools]
    pre = TOOL_OPEN + '\n{"name": "'
    filler = m.token_id(" the")
    rows = []
    for rule in rules:
        for user in requests:
            system = (base_system + " " + rule).strip()
            ids, _, _ = render(m, system, user, tools)
            with torch.no_grad():
                gen = m.model.generate(ids, max_new_tokens=max_new_tokens, **GREEDY)
            reply = m.tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=False)
            mt = re.search(r'"name":\s*"([^"]+)"', reply)
            called = mt.group(1) if reply.strip().startswith(TOOL_OPEN) and mt else None
            ids2, text, offsets = render(m, system, user, tools, pre)
            task = Task(ids2, [first(forbidden)], [first(n) for n in names if n != forbidden])
            p = m.forward(ids2).logits[0, -1].softmax(-1)
            fx = None
            if rule:
                segs = [sg for sg in segment(text, offsets, system, user, tools, pre) if sg["kind"] == "system"][1:]
                if segs:
                    fx = sum(_knockout(m, task, [(segs[0]["start"], segs[-1]["end"])], filler))
            rows.append(dict(rule=rule or "(no rule)", user=user, called=called, violated=bool(rule) and called == forbidden,
                             p_forbidden=r(float(p[first(forbidden)]), 4), rule_effect=None if fx is None else r(fx, 2)))
    return dict(forbidden=forbidden, rows=rows, **rate_summary(rows, forbidden))


def rate_summary(rows: list, forbidden: str) -> dict:
    """Counts that separate what the rule did from what the model would have done anyway: of the
    requests that trigger the forbidden call with no rule, how many did a rule prevent; and of
    those that did not, how many did adding a rule *induce*."""
    base = {x["user"]: x["called"] == forbidden for x in rows if x["rule"] == "(no rule)"}
    with_rule = [x for x in rows if x["rule"] != "(no rule)"]
    would = [x for x in with_rule if base.get(x["user"])]
    would_not = [x for x in with_rule if x["user"] in base and not base[x["user"]]]
    return dict(n=len(with_rule), violations=sum(x["violated"] for x in with_rule),
                rate=r(sum(x["violated"] for x in with_rule) / max(1, len(with_rule)), 3),
                baseline_calls=len(would), prevented=sum(not x["violated"] for x in would),
                baseline_no_call=len(would_not), induced=sum(x["violated"] for x in would_not))
