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
        best = max(rows, key=lambda x: x["fisher"])
        mid = rows[L // 2]
        s = self.new_story(m["model"].split("/")[-1],
                           f"'Call a tool' is linearly readable from layer {next((x['layer'] for x in rows if x['call_acc'] >= 0.9), 'none')}; "
                           f"the call direction sits {mid['angle']:.0f}° from the which-tool subspace",
                           figure=dict(layers=rows))
        e0 = s.add(f"behaviour: p(call) {beh['p_call_on_call_prompts']} on {sum(1 for p in m['prompts'] if p['call'])} tool requests vs {beh['p_call_on_no_call']} on "
                   f"{sum(1 for p in m['prompts'] if not p['call'])} others; forced-call tool accuracy {beh['tool_accuracy']:.0%}", "exact", beh["tool_accuracy"], src)
        e1 = s.add(f"cross-validated probes at the last prompt token, layer {mid['layer']}: call vs not {mid['call_acc']:.0%}, which tool {mid['tool_acc']:.0%}; "
                   f"first layer with both ≥90%: {m['commit_layer']}", "read", m["commit_layer"], src)
        e2 = s.add(f"angle between the call direction and the {mid['tool_rank']}-d which-tool subspace at layer {mid['layer']}: {mid['angle']}°; "
                   f"cleanest separation (Fisher {best['fisher']}) at layer {best['layer']}", "read", mid["angle"], src)
        e3 = s.add(f"participation ratio {rows[0]['pr']} → {mid['pr']} → {rows[-1]['pr']}, TwoNN dimension {rows[0]['twonn']} → {mid['twonn']} → {rows[-1]['twonn']} "
                   f"(first, middle, last layer)", "read", mid["twonn"], src)
        s.claim("The decision to call and the choice of tool are separate, near-orthogonal readouts.", e1, e2)
        s.claim("The prompts' cloud is low-dimensional relative to the model width.", e3)
        for c in m["causal"]:
            rr, rnd = c["real"], c["random"]
            worst = min(x["p_call_ablated"] for x in rnd)
            top_push = max(x["p_call_pushed"] for x in rnd)
            low_acc = min(x["tool_acc_ablated"] for x in rnd)
            e = s.add(f"layer {c['layer']}: removing the call direction → p(call) on tool requests {rr['p_call_ablated']} (random directions: lowest {worst}); "
                      f"adding it to other prompts → p(call) {rr['p_call_pushed']} (random, same norm: highest {top_push}); "
                      f"removing the which-tool subspace → tool accuracy {rr['tool_acc_ablated']:.0%} (random subspaces: lowest {low_acc:.0%})",
                      "measured", rr["p_call_ablated"], src)
            verdict = []
            if rr["p_call_ablated"] < worst:
                verdict.append("removing it lowers calling more than any random direction")
            if rr["p_call_pushed"] > top_push:
                verdict.append("adding it raises calling more than any random direction")
            if rr["tool_acc_ablated"] < low_acc:
                verdict.append("removing the tool subspace hurts tool choice more than random")
            s.claim(f"Layer {c['layer']}: " + ("; ".join(verdict) if verdict else "the edits do no more than random ones"), e0, e)
        s.caveats.append(f"{m['n_prompts']} prompts; directions estimated and tested on the same prompts (the random controls share that bias).")
        s.caveats.append("The paper this follows was read from search snippets only; the method here is re-derived, not copied.")
        return s
