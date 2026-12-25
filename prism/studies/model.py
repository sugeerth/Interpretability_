"""Model-level studies: one question about a network's internals each, told from Prism's stored bundles."""
from __future__ import annotations

from ..core.study import Check, Study, register


def _short(model: str) -> str:
    return model.split("/")[-1]


def _sweeps(store):
    for entry, b in store.of_kind("sweep"):
        yield dict(id=entry["id"], title=entry.get("title", entry["id"]), bundle=b)


@register
class WhereAnswerForms(Study):
    name, title = "logit_lens", "Where the answer forms"
    question = "At which layer does the model's answer first become readable?"
    level, family, kind, bundles = "model", "where", "read", ("sweep",)
    keywords = ("layer", "logit lens", "readable", "forms", "depth", "residual stream", "early", "late")
    sources = (("nostalgebraist, interpreting GPT: the logit lens (2020)", "https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru"),)
    code = "prism/methods.py:logit_lens"

    def results(self, store):
        return list(_sweeps(store))

    def story(self, r):
        b, src = r["bundle"], r["id"]
        L = b["model"]["n_layers"]
        ranks = b["logit_lens"]["target_rank"]
        first = next((i for i, k in enumerate(ranks) if k == 0), None)
        tgt = b["request"]["target"]
        if first is None:
            s = self.new_story(_short(b["model"]["name"]), f"{tgt!r} never reaches rank 0 under the logit lens", figure=dict(rank=ranks))
            e = s.add(f"rank of {tgt!r} after the last layer: {ranks[-1]}", "read", ranks[-1], src)
            s.claim("The lens never decodes the answer as its top token.", e)
        else:
            s = self.new_story(_short(b["model"]["name"]), f"{tgt!r} first becomes the top token entering layer {first} of {L}",
                               figure=dict(rank=ranks))
            e1 = s.add(f"logit-lens rank of {tgt!r} is 0 from layer {first} (rank {ranks[max(first - 1, 0)]} one layer earlier)", "read", first, src)
            e2 = s.add(f"that is {first / L:.0%} of the way through the network", "read", round(first / L, 3), src)
            s.claim(f"The answer is readable from {first / L:.0%} depth.", e1, e2)
        s.caveats.append("A readout, not a cause: the lens shows what is decodable, not what the model uses (see activation_patching).")
        return s


@register
class WhereItMatters(Study):
    name, title = "activation_patching", "Where the answer is carried"
    question = "Which layer and token position carry the information that decides the answer?"
    level, family, kind, bundles = "model", "where", "measured", ("sweep",)
    keywords = ("patching", "causal", "position", "carry", "restore", "corrupt", "intervention", "head", "which head")
    sources = (("Meng et al., Locating and editing factual associations (2022)", "https://arxiv.org/abs/2202.05262"),
               ("Heimersheim and Nanda, How to use and interpret activation patching (2024)", "https://arxiv.org/abs/2404.15255"))
    code = "prism/methods.py:activation_patching, head_patching"

    def results(self, store):
        return list(_sweeps(store))

    def story(self, r):
        b, src = r["bundle"], r["id"]
        p, toks = b["patching"], b["patching"]["corrupt_tokens"]
        grid = p["resid"]
        L, T = len(grid), len(grid[0])
        v = lambda g, i, j: g[i][j] if g[i][j] is not None else float("-inf")
        last = [row[-1] for row in grid]
        half = next((i for i, x in enumerate(last) if x is not None and x >= 0.5), L - 1)
        early = range(0, max(half, 1))
        ti = max(range(T - 1), key=lambda j: sum(v(grid, i, j) for i in early)) if T > 1 else 0
        li = max(early, key=lambda i: v(grid, i, ti))
        hp = b["head_patching"]["heads"]
        hi, hj = max(((i, j) for i in range(len(hp)) for j in range(len(hp[0]))), key=lambda ij: v(hp, *ij))
        s = self.new_story(_short(b["model"]["name"]),
                           f"The deciding information sits at {toks[ti]!r} until layer {half}, then at the last token; largest head {hi}.{hj}",
                           figure=dict(grid=grid, tokens=toks))
        e1 = s.add(f"clean residual stream patched into the corrupted run: at {toks[ti]!r}, layer {li} restores {grid[li][ti]:.2f} of the clean-minus-corrupt metric",
                   "measured", grid[li][ti], src)
        e2 = s.add(f"at the last token, patching first restores half the metric at layer {half} of {L}", "measured", half, src)
        e3 = s.add(f"head {hi}.{hj} alone restores {hp[hi][hj]:.2f} ({b['head_patching']['measured']} heads patched one at a time)",
                   "measured", hp[hi][hj], src)
        s.claim(f"Before layer {half} the answer depends on the residual stream at {toks[ti]!r}.", e1)
        s.claim(f"From layer {half} it has been moved to the last token.", e2)
        s.claim(f"Head {hi}.{hj} is the largest single head.", e3)
        s.caveats.append(f"Measured against one corrupted prompt: {b['request'].get('corrupt')!r}.")
        return s


@register
class ExactSplit(Study):
    name, title = "dla", "Who wrote the answer"
    question = "Which components add the answer's logit, and does the split add back up?"
    level, family, kind, bundles = "model", "who", "exact", ("sweep",)
    keywords = ("direct logit attribution", "dla", "component", "split", "exact", "adds up", "mlp", "attention", "contribution")
    sources = (("Elhage et al., A mathematical framework for transformer circuits (2021)", "https://transformer-circuits.pub/2021/framework/"),)
    code = "prism/methods.py:direct_logit_attribution"

    def results(self, store):
        return list(_sweeps(store))

    def checks(self, r):
        d = r["bundle"]["dla"]
        return [Check("components sum to the logit", abs(d["sum_components"] - d["total"]) < 1e-2 * max(1, abs(d["total"])),
                      f"{d['sum_components']} vs {d['total']}")]

    def story(self, r):
        b, src = r["bundle"], r["id"]
        d = b["dla"]
        attn, mlp = sum(d["attn"]), sum(d["mlp"])
        ok = self.checks(r)[0].ok
        s = self.new_story(_short(b["model"]["name"]),
                           f"Attention adds {attn:+.2f} and MLPs {mlp:+.2f} to a metric of {d['total']:.2f}",
                           figure=dict(attn=d["attn"], mlp=d["mlp"]))
        e1 = s.add(f"embedding {d['embed']:+.2f}, attention {attn:+.2f}, MLPs {mlp:+.2f}; sum {d['sum_components']:.3f} vs output {d['total']:.3f}",
                   "exact" if ok and d.get("exact_norm") else "read", d["total"], src)
        s.claim("The output splits exactly into per-layer attention and MLP terms." if ok else "The split does not add up; treat it as a readout.", e1)
        s.caveats.append("Exact is not causal: a component can write a large term that later layers cancel.")
        return s


@register
class AttributionGraded(Study):
    name, title = "attribution_check", "Is the gradient shortcut right?"
    question = "Do gradient attributions predict what switching a part off actually does?"
    level, family, kind, bundles = "model", "estimate", "measured", ("sweep",)
    keywords = ("attribution", "gradient", "shortcut", "verify", "predicted", "estimate", "trust", "approximation")
    code = "prism/methods.py:activation_patching (attribution_*), prism/analyst.py"

    def results(self, store):
        return [x for x in _sweeps(store) if x["bundle"].get("verification")]

    def story(self, r):
        b, src = r["bundle"], r["id"]
        v = b["verification"]
        same = sum(1 for x in v if (x["predicted"] > 0) == (x["measured"] > 0))
        err = sum(abs(x["predicted"] - x["measured"]) for x in v) / len(v)
        corr = b["patching"].get("approx_correlation")
        s = self.new_story(_short(b["model"]["name"]), f"Gradient attribution got the sign right for {same} of {len(v)} parts it ranked highest")
        e1 = s.add(f"{len(v)} top-attributed parts switched off one at a time; predicted and measured sign agree for {same}", "measured", same, src)
        e2 = s.add(f"mean |predicted − measured| = {err:.2f} logits", "measured", round(err, 3), src)
        ids = [e1, e2]
        if corr is not None:
            ids.append(s.add(f"attribution vs patching over the whole grid: r = {corr}", "estimate", corr, src))
        s.claim("The shortcut's ranking was checked part by part against the intervention.", *ids[:2])
        s.caveats.append("The estimate is only graded where it was checked: the top-ranked parts.")
        return s


@register
class AtPStar(Study):
    name, title = "atp_star", "AtP vs AtP* against exact head patching"
    question = "How many heads must be patched exactly to find every important one, using AtP or AtP* to rank them?"
    level, family, kind, bundles = "model", "estimate", "measured", ("newer",)
    keywords = ("atp", "atp*", "attribution patching", "graddrop", "heads", "ranking", "spearman", "shortcut graded")
    sources = (("Kramár et al., AtP*: an efficient and scalable method for localizing LLM behaviour (2024)", "https://arxiv.org/abs/2403.00745"),)
    code = "prism/newer.py:atp_grid"

    def results(self, store):
        b = store.get("newer_methods")
        return [dict(id="newer_methods", ex=e) for e in (b or {}).get("examples", [])]

    def story(self, r):
        e, a, src = r["ex"], r["ex"]["atp"], r["id"]
        s = self.new_story(f"{_short(e['model'])} · {e['id']}",
                           f"AtP finds all {a['n_large']} large heads after {a['atp']['checks_to_find_all_large']} checks, AtP* after {a['atp_star']['checks_to_find_all_large']}")
        e1 = s.add(f"exact patching of all {a['n_heads']} heads; {a['n_large']} move the metric by ≥{a['large']}", "measured", a["n_large"], src)
        e2 = s.add(f"AtP ranking: Spearman {a['atp']['spearman']} with exact, {a['atp']['checks_to_find_all_large']} checks to cover every large head", "estimate", a["atp"]["spearman"], src)
        e3 = s.add(f"AtP* ranking: Spearman {a['atp_star']['spearman']}, {a['atp_star']['checks_to_find_all_large']} checks", "estimate", a["atp_star"]["spearman"], src)
        s.claim("Both shortcuts were graded against exact patching of every head.", e1, e2, e3)
        s.caveats.append(f"Cost in passes: AtP {a['passes']['atp']}, AtP* {a['passes']['atp_star']}, exact {a['passes']['exact']}.")
        return s


@register
class Patchscope(Study):
    name, title = "patchscope", "Patchscope vs logit lens"
    question = "Does reading a hidden state through a patchscope reveal the answer earlier than the logit lens?"
    level, family, kind, bundles = "model", "where", "read", ("newer",)
    keywords = ("patchscope", "inspection prompt", "decode hidden state", "lens", "earlier")
    sources = (("Ghandeharioun et al., Patchscopes (2024)", "https://arxiv.org/abs/2401.06102"),)
    code = "prism/newer.py:patchscope"

    def results(self, store):
        b = store.get("newer_methods")
        return [dict(id="newer_methods", ex=e) for e in (b or {}).get("examples", [])]

    def story(self, r):
        e, p, src = r["ex"], r["ex"]["patchscope"], r["id"]
        lens, scope = p["first_top10"]["lens"], p["first_top10"]["scope"]
        fmt = lambda x: "never" if x is None else f"layer {x}"
        s = self.new_story(f"{_short(e['model'])} · {e['id']}", f"{p['target']!r} reaches the top 10: lens {fmt(lens)}, patchscope {fmt(scope)}",
                           figure=dict(lens_rank=p["lens_rank"], scope_rank=p["scope_rank"]))
        e1 = s.add(f"logit lens: target first in top 10 at {fmt(lens)} of {p['layers']}", "read", lens, src)
        e2 = s.add(f"patchscope: target first in top 10 at {fmt(scope)}", "read", scope, src)
        s.claim("Both are readouts; neither shows the model uses what they decode.", e1, e2)
        return s


@register
class TunedLens(Study):
    name, title = "tuned_lens", "Tuned lens vs logit lens"
    question = "Does a trained per-layer translator read intermediate layers better than the raw unembedding?"
    level, family, kind, bundles = "model", "where", "read", ("tuned_lens",)
    keywords = ("tuned lens", "translator", "kl", "intermediate layers", "lens quality")
    sources = (("Belrose et al., Eliciting latent predictions with the tuned lens (2023)", "https://arxiv.org/abs/2303.08112"),)
    code = "prism/tunedlens.py"

    def results(self, store):
        b = store.get("tuned_lens")
        return [dict(id="tuned_lens", m=m) for m in (b or {}).get("models", [])]

    def story(self, r):
        m, src = r["m"], r["id"]
        kl_l, kl_t = m["text"]["kl_logit"], m["text"]["kl_tuned"]
        better = sum(1 for a, c in zip(kl_l, kl_t) if c < a)
        s = self.new_story(_short(m["model"]), f"Tuned lens is closer to the final output at {better} of {len(kl_l)} layers",
                           figure=dict(kl_logit=kl_l, kl_tuned=kl_t))
        e1 = s.add(f"KL to the final distribution on {m['text']['tokens']} held-out tokens: lower with the tuned lens at {better}/{len(kl_l)} layers", "read", better, src)
        ids = [e1]
        for ex in m.get("examples", []):
            ids.append(s.add(f"{ex['id']}: tracks activation patching at r = {ex['logit']['tracks_patching']} (logit) vs {ex['tuned']['tracks_patching']} (tuned)",
                             "measured", ex["tuned"]["tracks_patching"], src))
        s.claim("Better at matching the output is not the same as better at matching what matters causally.", *ids)
        s.caveats.append(f"Translators trained for {m['steps']} steps on {m['train_tokens']} tokens.")
        return s


@register
class NewestModels(Study):
    name, title = "newest_models", "Newest open models"
    question = "What did the most recent cycle find in newly released open models?"
    level, family, kind, bundles = "model", "survey", "measured", ("newest_index",)
    keywords = ("newest", "new model", "latest", "release", "recent", "cycle")
    code = "scripts/newest/"

    def results(self, store):
        b = store.get("newest_index")
        return [dict(id="newest_index", c=c) for c in sorted((b or {}).get("cycles", []), key=lambda c: c["date"], reverse=True) if c.get("studied")]

    def story(self, r):
        c = r["c"]
        s = self.new_story(f"cycle {c['date']}", f"{len(c.get('studied', []))} new models studied on {c['date']}")
        ids = [s.add(f"{_short(x['model'])}: {x['finding']}", "measured" if x.get("measured") else "read", None, x.get("bundle", "")) for x in c.get("studied", [])]
        for i, x in zip(ids, c.get("studied", [])):
            s.claim(f"{_short(x['model'])}: {x['finding']}", i)
        return s
