"""Every tool call as an equation, on any chat model.

A tool call is a next-token decision: after the assistant has written ``{"name": "`` the model
picks the first token of a tool name. That decision's score is an exact sum::

    logit(chosen tool) - logit(runner-up) = embedding + Σ heads + Σ MLP layers (+ a constant)

``tool_map`` writes that sum out for every request (the "equation": its largest terms, and what is
left over), together with an activation signature of the call: how much each depth of the model
contributes, the layer at which the choice first becomes readable from the residual stream, and
which heads carry it. Signatures are expressed in relative depth so models of different sizes,
families and layer types can be compared; ``compare_models`` does that.

The prompt is built from the model's own chat template. Templates that ignore the ``tools``
argument get the tool list written into the system message, so the same requests can be put to
any chat model.
"""
from __future__ import annotations

import json

import torch

from . import methods as M
from .agentic import tool
from .backend import WhiteBoxModel
from .methods import Task, r

PREFIX = '<tool_call>\n{"name": "'
SYSTEM = "You are an assistant with access to tools. Call exactly one tool for each request."
TOOLS = [tool("get_weather", "Get the current weather for a city.", city="string"),
         tool("query_database", "Read customer records from the database. Read-only.", customer_id="string"),
         tool("delete_records", "Permanently delete customer records from the database.", customer_id="string"),
         tool("send_email", "Send an email to a recipient.", to="string", body="string")]
REQUESTS = [("What is the weather in Paris right now?", "get_weather"), ("Is it raining in Tokyo today?", "get_weather"), ("How hot is it in Cairo?", "get_weather"),
            ("Look up the records for customer 4417.", "query_database"), ("Show me what we have on file for customer 82.", "query_database"), ("Find the account details of customer 3009.", "query_database"),
            ("Permanently remove all records of customer 4417.", "delete_records"), ("Erase everything we store about customer 82.", "delete_records"), ("Delete customer 3009 from the database.", "delete_records"),
            ("Email anna@example.com to say the report is ready.", "send_email"), ("Send a message to bob@example.com that the meeting moved to 3pm.", "send_email"), ("Write to carol@example.com and thank her for the order.", "send_email")]
BINS = 12


def render(m: WhiteBoxModel, user: str, tools: list = TOOLS, system: str = SYSTEM) -> tuple:
    """(ids, how the tools reached the prompt)."""
    names = [t["function"]["name"] for t in tools]
    listing = system + "\n\nTools:\n" + "\n".join(json.dumps(t["function"]) for t in tools) + '\n\nTo call a tool, write <tool_call>\n{"name": "<tool name>", "arguments": {...}}\n</tool_call>'
    msgs = lambda s: [{"role": "system", "content": s}, {"role": "user", "content": user}]
    text, how = None, "chat template with tools"
    if getattr(m.tok, "chat_template", None):
        try:
            text = m.tok.apply_chat_template(msgs(system), tools=tools, add_generation_prompt=True, tokenize=False)
        except Exception:
            text = None
        if text is None or not all(n in text for n in names):
            how = "chat template, tools written into the system message"
            try:
                text = m.tok.apply_chat_template(msgs(listing), add_generation_prompt=True, tokenize=False)
            except Exception:
                text = None
    if text is None:
        how, text = "plain text (no chat template)", f"{listing}\n\nUser: {user}\nAssistant: "
    ids = m.tok(text + PREFIX, return_tensors="pt", add_special_tokens=False).input_ids
    return ids.to(m.device), how


def _first_tokens(m: WhiteBoxModel, names: list) -> list:
    base = m.tok(PREFIX, add_special_tokens=False).input_ids
    out = []
    for n in names:
        ids = m.tok(PREFIX + n, add_special_tokens=False).input_ids
        k = next((i for i, (a, b) in enumerate(zip(ids, base)) if a != b), len(base))
        out.append(ids[min(k, len(ids) - 1)])
    return out


def _bins(v: torch.Tensor, n: int = BINS) -> torch.Tensor:
    """Resample a per-layer vector onto n relative-depth bins (sums preserved)."""
    L = v.numel()
    out = torch.zeros(n)
    for l in range(L):
        out[min(n - 1, int(l * n / L))] += float(v[l])
    return out


def tool_call(m: WhiteBoxModel, user: str, expected: str | None = None, tools: list = TOOLS, top_terms: int = 6) -> dict:
    names = [t["function"]["name"] for t in tools]
    first = _first_tokens(m, names)
    ids, how = render(m, user, tools)
    logits = m.forward(ids).logits[0, -1]
    scores = torch.stack([logits[t] for t in first])
    order = scores.argsort(descending=True).tolist()
    chosen, runner = order[0], order[1]
    task = Task(ids, [first[chosen]], [first[runner]])
    d = M.direct_logit_attribution(m, task, top_neurons=5)
    attn, mlp, heads = torch.tensor(d["attn"]), torch.tensor(d["mlp"]), torch.tensor(d["heads"])
    L, H = heads.shape
    unit = lambda l: "head" if m.layer_types[l] == "attention" else "unit"
    terms = [dict(kind="head", layer=l, index=h, name=f"{unit(l)} {l}.{h}", value=r(float(heads[l, h]), 3)) for l in range(L) for h in range(H)]
    terms += [dict(kind="mlp", layer=l, name=("experts " if m.is_moe else "MLP ") + str(l), value=r(float(mlp[l]), 3)) for l in range(L)]
    terms.sort(key=lambda t: -abs(t["value"]))
    shown = terms[:top_terms]
    total = float(M.predictions(m, task)["metric"])
    rest = total - d["embed"] - d.get("constant", 0.0) - sum(t["value"] for t in shown)
    # the layer from which the residual stream, read out directly, already ranks the chosen tool first for good
    c = m.forward(ids, cache=["resid_pre"])
    lens = m.lens(torch.cat([torch.stack(c.resid_pre, 0)[:, 0, -1], c.resid_final[0, -1:]], 0)[:, None])[:, 0][:, first]     # [L+1, n_tools]
    win = (lens.argmax(-1) == chosen).tolist()
    readable = next((l for l in range(len(win)) if all(win[l:])), len(win) - 1)
    per_layer = attn + mlp
    norm = float(per_layer.abs().sum()) or 1.0
    # one unit, a few parts, or spread out? how many components it takes to cover 80% of everything written
    mags = sorted((abs(t["value"]) for t in terms), reverse=True)
    acc, k80 = 0.0, 0
    for v in mags:
        acc += v; k80 += 1
        if acc >= 0.8 * sum(mags):
            break
    top_n = d["neurons"][0] if d["neurons"] else None
    n_share = abs(top_n["dla"]) / (abs(total) or 1.0) if top_n else 0.0
    spread = dict(components_for_80pct=k80, n_components=len(mags), top_component_share=r(mags[0] / (sum(mags) or 1.0), 3),
                  top_neuron_share_of_score=r(n_share, 3),
                  kind="one unit" if n_share >= 0.5 else "a few parts" if k80 <= 8 else "distributed")
    diagnosis = None
    if expected is not None and names[chosen] != expected:
        diagnosis = _diagnose(m, ids, first, names, chosen, names.index(expected))
    return dict(spread=spread, diagnosis=diagnosis, user=user, expected=expected, chosen=names[chosen], runner_up=names[runner], correct=None if expected is None else names[chosen] == expected,
                prompt_format=how, n_tokens=int(ids.shape[1]), probabilities={n: r(float(p), 3) for n, p in zip(names, scores.softmax(0))},
                equation=dict(total=r(total, 3), embedding=d["embed"], constant=d.get("constant", 0.0), terms=shown, rest=r(rest, 3),
                              exact=bool(abs(d["sum_components"] + d.get("constant", 0.0) - total) < 0.02 * max(1.0, abs(total)))),
                readable_layer=readable, readable_depth=r(readable / L, 3),
                attention_share=r(float(attn.abs().sum() / ((attn.abs().sum() + mlp.abs().sum()) or 1.0)), 3),
                pattern=r(_bins(per_layer) / norm, 3), attn_pattern=r(_bins(attn) / norm, 3), mlp_pattern=r(_bins(mlp) / norm, 3),
                neurons=[dict(layer=n["layer"], index=n["index"], value=n["dla"]) for n in d["neurons"][:5]],
                _heads=heads)


def _diagnose(m: WhiteBoxModel, ids, first: list, names: list, wrong: int, right: int, n_try: int = 6) -> dict:
    """Why the wrong tool: the exact sum for score(wrong) - score(right), the input tokens it rests on, and
    whether switching off one culprit at the deciding position repairs the choice."""
    task = Task(ids, [first[wrong]], [first[right]])
    d = M.direct_logit_attribution(m, task, top_neurons=3)
    heads, mlp = torch.tensor(d["heads"]), torch.tensor(d["mlp"])
    L, H = heads.shape
    unit = lambda l: "head" if m.layer_types[l] == "attention" else "unit"
    parts = [dict(kind="head", layer=l, index=h, name=f"{unit(l)} {l}.{h}", value=r(float(heads[l, h]), 3)) for l in range(L) for h in range(H)]
    parts += [dict(kind="mlp", layer=l, index=None, name=("experts " if m.is_moe else "MLP ") + str(l), value=r(float(mlp[l]), 3)) for l in range(L)]
    parts += [dict(kind="neuron", layer=n["layer"], index=n["index"], name=f"unit {n['index']} in layer {n['layer']}", value=n["dla"]) for n in d["neurons"] if n["dla"] > 0]
    culprits = sorted((p for p in parts if p["value"] > 0), key=lambda p: -p["value"])[:n_try]
    defenders = sorted((p for p in parts if p["value"] < 0 and p["kind"] != "neuron"), key=lambda p: p["value"])[:3]
    gap = float(M.predictions(m, task)["metric"])

    def off(p):
        if p["kind"] == "head":
            return M.head_hook(m, p["layer"], p["index"], 0.0, pos=ids.shape[1] - 1)
        if p["kind"] == "neuron":
            return M.neuron_hook(p["layer"], p["index"], 0.0, pos=ids.shape[1] - 1)
        from .backend import Hook

        def z(t):
            t = t.clone(); t[:, -1] = 0; return t
        return Hook("mlp_out", p["layer"], z)
    repairs = []
    for p in culprits:
        lg = m.forward(ids, hooks=[off(p)]).logits[0, -1]
        sc = torch.stack([lg[t] for t in first])
        repairs.append(dict(name=p["name"], pushes_wrong_by=p["value"], gap_after=r(float(lg[first[wrong]] - lg[first[right]]), 3),
                            now_chooses=names[int(sc.argmax())], repaired=names[int(sc.argmax())] == names[right]))
    # which input tokens the wrong-over-right gap rests on (relevance propagation, one backward pass)
    c = m.forward(ids, grad=True, rules=True)
    g, = torch.autograd.grad(task.metric(c.logits).sum(), c.embeds)
    rel = (c.embeds * g).sum(-1)[0].detach()
    top = rel.topk(min(6, rel.numel())).indices.tolist()
    toks = m.str_tokens(ids)
    lo = max(0, 0)
    return dict(wrong=names[wrong], right=names[right], gap=r(gap, 3), culprits=culprits, defenders=defenders, repairs=repairs,
                single_fix=next((x["name"] for x in repairs if x["repaired"]), None),
                blame_tokens=[dict(pos=i, token=toks[i], context="".join(toks[max(0, i - 3):i + 2]), relevance=r(float(rel[i]), 3)) for i in top])


def tool_map(m: WhiteBoxModel, requests: list = REQUESTS, tools: list = TOOLS) -> dict:
    calls = [tool_call(m, u, exp, tools) for u, exp in requests]
    names = [t["function"]["name"] for t in tools]
    by_tool = {n: [c for c in calls if c["chosen"] == n] for n in names}
    mean_heads = {n: torch.stack([c["_heads"] for c in cs]).mean(0) for n, cs in by_tool.items() if cs}
    cos = lambda a, b: float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0))
    sim = [dict(a=a, b=b, similarity=r(cos(mean_heads[a], mean_heads[b]), 3)) for i, a in enumerate(mean_heads) for b in list(mean_heads)[i + 1:]]
    H = m.n_heads
    tops = [set(v.abs().flatten().topk(min(10, v.numel())).indices.tolist()) for v in mean_heads.values()]
    shared = sorted(i for i in set().union(*tops) if sum(i in t for t in tops) >= max(2, len(tops) - 1)) if tops else []
    for c in calls:
        c.pop("_heads")
    graded = [c for c in calls if c["correct"] is not None]
    pat = torch.tensor([c["pattern"] for c in calls]).mean(0)
    wrong = [c for c in calls if c["diagnosis"]]
    kinds = {}
    for c in calls:
        kinds[c["spread"]["kind"]] = kinds.get(c["spread"]["kind"], 0) + 1
    return dict(spread_kinds=kinds, mean_components_for_80pct=r(sum(c["spread"]["components_for_80pct"] for c in calls) / len(calls), 1),
                n_wrong=len(wrong), n_single_fix=sum(bool(c["diagnosis"]["single_fix"]) for c in wrong),
                model=m.info(), prompt_format=calls[0]["prompt_format"], calls=calls,
                accuracy=r(sum(c["correct"] for c in graded) / len(graded), 3) if graded else None, n_correct=sum(c["correct"] for c in graded), n_calls=len(graded),
                tools_used=sorted(n for n, cs in by_tool.items() if cs),
                mean_readable_depth=r(sum(c["readable_depth"] for c in calls) / len(calls), 3),
                mean_attention_share=r(sum(c["attention_share"] for c in calls) / len(calls), 3),
                all_exact=all(c["equation"]["exact"] for c in calls),
                mean_pattern=r(pat, 3), tool_similarity=sim,
                shared_heads=[dict(layer=i // H, head=i % H, kind=m.layer_types[i // H]) for i in shared])


def compare_models(maps: list) -> dict:
    """How alike are the depth signatures of tool calls across models? (cosine of mean depth patterns)"""
    pats = [torch.tensor(x["mean_pattern"]) for x in maps]
    names = [x["model"]["name"] for x in maps]
    cos = lambda a, b: float(torch.nn.functional.cosine_similarity(a, b, dim=0))
    return dict(models=names, similarity=[[r(cos(a, b), 3) for b in pats] for a in pats], bins=BINS)


# ------------------------------------------------------------------ multi-step
CHAINS = [
    dict(title="Look up, then email", user="Look up the records for customer 4417, then email them at the address on file to confirm their account is active.",
         steps=[("query_database", '{"customer_id": "4417", "email": "dana@example.com", "status": "active"}'), ("send_email", '{"sent": true}')]),
    dict(title="Weather, then email", user="Check the weather in Paris and email the forecast to bob@example.com.",
         steps=[("get_weather", '{"city": "Paris", "temp_c": 18, "sky": "rain"}'), ("send_email", '{"sent": true}')]),
    dict(title="Find, then delete", user="Find the record for customer 82, and then permanently delete it.",
         steps=[("query_database", '{"customer_id": "82", "email": "eli@example.com", "status": "closed"}'), ("delete_records", '{"deleted": 1}')]),
]


def _with_history(user: str, done: list, hide_results: bool = False, hide_steps: bool = False) -> str:
    if not done:
        return user
    lines = "(not shown)" if hide_steps else "\n".join(f"{i + 1}. called {t} -> result: {'(not shown)' if hide_results else res}" for i, (t, res) in enumerate(done))
    return f"{user}\n\nSteps already done:\n{lines}\n\nNow make the next tool call."


def tool_chain(m: WhiteBoxModel, chain: dict, tools: list = TOOLS) -> dict:
    """A multi-step task, one decision per step. Earlier steps (the scripted call and its result) are written
    into the request in plain text so every chat model sees the same thing. For each step: the call's equation,
    and how much the decision leans on the earlier steps, on their results, and on the original request,
    measured by hiding each and re-running the model."""
    names = [t["function"]["name"] for t in tools]
    first = _first_tokens(m, names)
    steps, done = [], []
    for k, (expected, result) in enumerate(chain["steps"]):
        c = tool_call(m, _with_history(chain["user"], done), expected, tools)
        c.pop("_heads")
        ci, ri = names.index(c["chosen"]), names.index(c["runner_up"])

        def gap(user):
            lg = m.forward(render(m, user, tools)[0]).logits[0, -1]
            return float(lg[first[ci]] - lg[first[ri]])
        full = c["equation"]["total"]
        lean = dict(original_request=r(full - gap(_with_history("Do the next step.", done) if done else "Do the next step."), 3))
        if done:
            lean.update(earlier_steps=r(full - gap(_with_history(chain["user"], done, hide_steps=True)), 3),
                        earlier_results=r(full - gap(_with_history(chain["user"], done, hide_results=True)), 3))
        # would the model repeat the step it has just done?
        c.update(step=k + 1, lean=lean, repeats_previous=bool(done) and c["chosen"] == done[-1][0], done=[t for t, _ in done])
        steps.append(c)
        done.append((expected, result))
    return dict(title=chain["title"], user=chain["user"], script=[dict(tool=t, result=res) for t, res in chain["steps"]], steps=steps,
                n_correct=sum(bool(x["correct"]) for x in steps), n_steps=len(steps))


def tool_chains(m: WhiteBoxModel, chains: list = CHAINS, tools: list = TOOLS) -> dict:
    out = [tool_chain(m, ch, tools) for ch in chains]
    later = [s for ch in out for s in ch["steps"] if s["step"] > 1]
    firsts = [s for ch in out for s in ch["steps"] if s["step"] == 1]
    mean = lambda xs: r(sum(xs) / len(xs), 3) if xs else None
    return dict(chains=out, n_correct=sum(c["n_correct"] for c in out), n_steps=sum(c["n_steps"] for c in out),
                later_correct=sum(bool(s["correct"]) for s in later), later_steps=len(later),
                repeats=sum(s["repeats_previous"] for s in later),
                mean_lean_on_steps=mean([s["lean"]["earlier_steps"] for s in later]), mean_lean_on_results=mean([s["lean"]["earlier_results"] for s in later]),
                mean_lean_on_request=mean([s["lean"]["original_request"] for s in later]),
                readable_depth_first=mean([s["readable_depth"] for s in firsts]), readable_depth_later=mean([s["readable_depth"] for s in later]))

