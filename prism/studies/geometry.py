"""The geometry of the tool decision: a call direction, a which-tool subspace, and whether editing them changes behaviour."""
from __future__ import annotations

from ..core.study import Check, Study, register


@register
class ToolGeometry(Study):
    name, title = "tool_geometry", "The shape of a tool decision"
    question = "Is 'call a tool' a single direction in the residual stream, separate from 'which tool', and does removing it change what the agent does?"
    level, family, kind, bundles = "agent", "geometry", "measured", ("geometry",)
    keywords = ("geometry", "direction", "subspace", "manifold", "orthogonal", "intrinsic dimension", "twonn", "participation ratio",
                "effective rank", "probe", "linear", "tool-call vector", "steer", "steering", "representation", "commit")
    sources = (("Tool-call vector: a single direction gates tool use (arXiv 2610.09624; read from search snippets only)", "https://arxiv.org/abs/2610.09624"),
               ("Facco et al., Estimating the intrinsic dimension of datasets by a minimal neighborhood information (2017)", "https://www.nature.com/articles/s41598-017-11873-y"),
               ("Roy and Vetterli, The effective rank (2007)", "https://ieeexplore.ieee.org/document/7098875"))
    code = "prism/geometry.py:tool_geometry"

    def measure(self, model, **kw):
        from ..geometry import tool_geometry
        return dict(id="live", m=tool_geometry(model, **kw))

    def results(self, store):
        b = store.get("geometry_tools")
        return [dict(id="geometry_tools", m=m) for m in (b or {}).get("models", [])]

    def checks(self, r):
        return [Check("zero-size edit reproduces the unedited run", bool(r["m"]["zero_edit_identical"]))]

    def story(self, r):
        m, src = r["m"], r["id"]
        rows, beh = m["layers"], m["behaviour"]
        L = m["n_layers"]
        best = max((x for x in rows if x["fisher"] is not None), key=lambda x: x["fisher"])
        first = next(x for x in rows if x["pr"] is not None)
        mid = rows[L // 2]
        readable = next((x["layer"] for x in rows if x["call_acc"] >= 0.9), None)
        beats = [c["layer"] for c in m["causal"] if c["real"]["p_call_ablated"] < min(c["base"]["p_call"], *(x["p_call_ablated"] for x in c["random"]))]
        calls = beh["p_call_on_call_prompts"] >= 0.5
        s = self.new_story(m["model"].split("/")[-1],
                           f"'Call a tool' is linearly readable from layer {readable}, "
                           + ("but the model never opens its reply with a call (p = {:.2f}), so the call edits cannot be tested here".format(beh["p_call_on_call_prompts"]) if not calls else
                              f"and removing it at layer {beats[0]} lowers calling more than any random direction" if beats
                              else "but removing it at one layer does not lower calling more than random directions"),
                           figure=dict(layers=rows))
        e0 = s.add(f"behaviour: p(call) {beh['p_call_on_call_prompts']} on {sum(1 for p in m['prompts'] if p['call'])} tool requests vs {beh['p_call_on_no_call']} on "
                   f"{sum(1 for p in m['prompts'] if not p['call'])} others; forced-call tool accuracy {beh['tool_accuracy']:.0%}", "exact", beh["tool_accuracy"], src)
        e1 = s.add(f"cross-validated probes at the last prompt token, layer {mid['layer']}: call vs not {mid['call_acc']:.0%}, which tool {mid['tool_acc']:.0%}; "
                   f"first layer with both ≥90%: {m['commit_layer']}", "read", m["commit_layer"], src)
        e2 = s.add(f"angle between the call direction and the {mid['tool_rank']}-d which-tool subspace at layer {mid['layer']}: {mid['angle']}°; "
                   f"cleanest separation (Fisher {best['fisher']}) at layer {best['layer']}", "read", mid["angle"], src)
        e3 = s.add(f"participation ratio {first['pr']} → {mid['pr']} → {rows[-1]['pr']}, TwoNN dimension {first['twonn']} → {mid['twonn']} → {rows[-1]['twonn']} "
                   f"(layers {first['layer']}, {mid['layer']}, {rows[-1]['layer']})", "read", mid["twonn"], src)
        s.claim("The decision to call and the choice of tool are separate, near-orthogonal readouts." if mid["angle"] >= 75 else
                f"Call and which-tool are both readable but not independent: the call direction is {mid['angle']:.0f}° from the tool subspace (90° = independent).", e1, e2)
        s.claim(f"Across the {m['n_prompts']} prompts the states spread over about {mid['pr']:.0f} directions (participation ratio; at most {m['n_prompts'] - 1} are possible with this many prompts), in a {m['d_model']}-wide stream.", e3)
        if not calls:
            s.caveats.insert(0, "The model's first reply token is not the tool-call token on these prompts (a thinking model opens with its reasoning), "
                             "so p(call) is near zero with or without edits; the probes separate the kinds of request, not the act of calling.")
        for c in (m["causal"] if calls else []):
            rr, rnd = c["real"], c["random"]
            worst = min(x["p_call_ablated"] for x in rnd)
            top_push = max(x["p_call_pushed"] for x in rnd)
            low_acc = min(x["tool_acc_ablated"] for x in rnd)
            b = c["base"]
            e = s.add(f"layer {c['layer']}: removing the call direction → p(call) on {c['n_call']} tool requests {b['p_call']} → {rr['p_call_ablated']} (random directions: lowest {worst}); "
                      f"adding it to {c['n_other']} other prompts → {b['p_call_no']} → {rr['p_call_pushed']} (random, same size: highest {top_push}); "
                      f"removing the which-tool subspace → tool accuracy {b['tool_acc']:.0%} → {rr['tool_acc_ablated']:.0%} on {c['n_tool']} (random subspaces: lowest {low_acc:.0%})",
                      "measured", rr["p_call_ablated"], src)
            verdict = []
            if rr["p_call_ablated"] < min(b["p_call"], worst):
                verdict.append(f"removing it lowers calling ({b['p_call']} → {rr['p_call_ablated']}) more than any random direction")
            if rr["p_call_pushed"] > max(b["p_call_no"], top_push):
                verdict.append(f"adding it raises calling ({b['p_call_no']} → {rr['p_call_pushed']}) more than any random direction")
            k = round((b["tool_acc"] - rr["tool_acc_ablated"]) * c["n_tool"])
            if rr["tool_acc_ablated"] < low_acc:
                verdict.append(f"removing the tool subspace changes {k} of {c['n_tool']} tool choices, random subspaces none" if low_acc >= b["tool_acc"]
                               else f"removing the tool subspace changes {k} of {c['n_tool']} tool choices, more than random")
            s.claim(f"Layer {c['layer']}: " + ("; ".join(verdict) if verdict else "no edit does more than random ones")
                    + ("" if any("calling" in v for v in verdict) else "; the call direction is readable here but removing it does not lower calling"), e0, e)
        s.caveats.append(f"{m['n_prompts']} prompts; directions estimated and tested on the same prompts (the random controls share that bias).")
        s.caveats.append("The paper this follows was read from search snippets only; the method here is re-derived, not copied.")
        return s
