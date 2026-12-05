"""A council of LLM judges that explains a model from measured evidence, and is itself checked.

Language models are good at turning a pile of measurements into an explanation and bad at not
inventing things. So the judges never see the model: they see an **evidence packet**, a numbered
list of measured facts (E1, E2, ...) extracted from a sweep. Three judges with different briefs
read the same packet independently:

* the **mechanist** proposes how the model produces its answer;
* the **skeptic** looks for claims the evidence does not carry and for rival explanations;
* the **auditor** judges the methods themselves (exactness, sample size, which checks failed).

Every claim must cite evidence ids. ``ground`` then checks the judges mechanically: a claim that
cites an id that does not exist, or quotes a number that appears in none of the evidence it cites,
is flagged. A **chair** merges the three reports into one verdict per claim with the votes shown.

``council(bundle, llm)`` takes any ``llm(prompt) -> str``; ``provider_llm()`` returns one for
Anthropic or OpenAI when an API key is set.
"""
from __future__ import annotations

import json
import os
import re

ROLES = {
    "mechanist": "You are the MECHANIST. Propose the most specific account the evidence supports of HOW the model produces this answer: "
                 "which tokens matter, where the answer forms, which heads, experts and neurons write it, and in what order.",
    "skeptic": "You are the SKEPTIC. Find what the evidence does NOT establish. Point out claims that would overreach, measurements that "
               "disagree with each other, rival explanations the evidence cannot rule out, and what single extra measurement would settle each doubt.",
    "auditor": "You are the AUDITOR. Judge the methods, not the model: which numbers are exact and which are approximations, which built-in "
               "checks passed or failed, how small the sample is, and how much weight each kind of evidence can bear.",
}
SCHEMA = ('Reply with JSON only, no prose around it: {"summary": "<two sentences>", "claims": [{"claim": "<one sentence, plain words>", '
          '"evidence": ["E3", "E7"], "confidence": <0 to 1>}]} with 4 to 7 claims. Cite only ids from the packet. '
          'Quote numbers exactly as the packet gives them. Do not use outside knowledge about this model.')


def evidence_packet(b: dict, extras: dict | None = None) -> list:
    """Numbered, self-contained facts from a sweep bundle."""
    E = []

    def add(kind, text):
        E.append(dict(id=f"E{len(E) + 1}", kind=kind, text=text))

    f2 = lambda v: f"{v:+.2f}"
    mi, p = b["model"], b["predictions"]
    add("setup", f"Model {mi['name']} ({mi['arch']}, {mi['n_layers']} layers, {mi['n_heads']} heads per layer"
                 + (f", mixture-of-experts feed-forward with {mi['moe']['n_experts']} experts of which {mi['moe']['top_k']} are used per token" if "moe" in mi else "")
                 + f"). Prompt: {b['prompt']!r}. Tokens: {b['tokens']}.")
    for f in b["findings"]:
        if f.get("evidence") == "predictions":
            add("prediction", f["text"])
    d = b["dla"]
    add("exactness", f"Per-component credits sum to {d['sum_components']} and the model's own score is {p['metric']} "
                     f"(constant from the final normalisation: {d.get('constant', 0.0)}). Attention layers total {sum(d['attn']):+.2f}, feed-forward layers total {sum(d['mlp']):+.2f}, embedding {d['embed']:+.2f}.")
    L = len(d["heads"])
    heads = sorted(((v, l, h) for l, row in enumerate(d["heads"]) for h, v in enumerate(row)), key=lambda x: -abs(x[0]))[:6]
    att = {(a["layer"], a["head"]): a for a in (b.get("attention") or []) if isinstance(a, dict)}
    for v, l, h in heads:
        a = att.get((l, h))
        add("head", f"Head {l}.{h} writes {f2(v)} directly onto the answer score"
                    + (f"; from the final position it attends most to {a['attends_to'][0]['token']!r} (weight {a['attends_to'][0]['weight']:.2f})" if a and a.get("attends_to") else "") + ".")
    for l, v in sorted(enumerate(d["mlp"]), key=lambda x: -abs(x[1]))[:4]:
        add("layer", f"Feed-forward layer {l} writes {f2(v)} directly onto the answer score.")
    for l, v in sorted(enumerate(d["attn"]), key=lambda x: -abs(x[1]))[:3]:
        add("layer", f"Attention layer {l} as a whole writes {f2(v)} directly onto the answer score.")
    ll = b.get("logit_lens") or {}
    for f in b["findings"]:
        if f.get("evidence") in ("logit_lens", "patching", "head_patching", "circuit", "verification", "input_attribution", "attribution"):
            add(f["evidence"], f["text"])
    mo = b.get("moe")
    if mo:
        add("experts", f"Routing: each token goes to {mo['top_k']} of {mo['n_experts']} experts in every layer. Rebuilding each layer's output from its experts has relative error {mo['reconstruction_error']}.")
        cells = sorted(((v, l, e) for l, row in enumerate(mo["effect"]) for e, v in enumerate(row)), key=lambda x: -abs(x[0]))[:6]
        for v, l, e in cells:
            ly = mo["layers"][l]
            w = next((x["weight"] for x in ly["routing"][-1] if x["expert"] == e), None)
            add("expert", f"Layer {l} expert {e} writes {f2(v)} onto the answer score at the final position"
                          + (f" with routing weight {w:.2f}" if w is not None else "") + f"; it receives {100 * mo['usage'][l][e]:.0f}% of this prompt's tokens.")
        for v in mo["verification"]:
            add("expert_removal", f"Removing layer {v['layer']} expert {v['expert']} was predicted to change the answer score by {f2(v['predicted'])}; the measured change was {f2(v['measured'])}.")
        for lay in (extras or {}).get("expert_profiles", {}).get("layers", []):
            for x in lay["experts"]:
                if x.get("cited"):
                    add("expert_profile", f"Across a {extras['expert_profiles']['n_tokens']}-token mixed corpus, layer {lay['layer']} expert {x['expert']} receives {100 * x['share']:.0f}% of tokens; "
                                          f"its highest-weight tokens are {[t['token'] for t in x['tokens']]}"
                                          + (f"; over-represented kinds: " + ", ".join(f"{o['kind']} ({o['lift']}x the base rate)" for o in x["over"]) if x["over"] else "; no token kind is over-represented by more than 1.2x") + ".")
    de = (mi.get("moe") or {}).get("d_expert")
    for n in d["neurons"][:5]:
        where = f"Unit {n['index'] % de} of expert {n['index'] // de} in feed-forward layer {n['layer']}" if de else f"Unit {n['index']} in feed-forward layer {n['layer']}"
        add("neuron", f"{where} writes {f2(n['dla'])} onto the answer score; its activation here is {n['act']:+.2f}"
                      + (f"; when positive its output weights promote the tokens {n['promotes'][:5]} and suppress {n['suppresses'][:4]}" if n.get("promotes") else "") + ".")
    return E


def prompt_for(role: str, packet: list, question: str) -> str:
    return (f"{ROLES[role]}\n\nQuestion: {question}\n\nEvidence packet (measurements taken from the model; this is all you may use):\n"
            + "\n".join(f"{e['id']} [{e['kind']}] {e['text']}" for e in packet) + f"\n\n{SCHEMA}")


def chair_prompt(packet: list, reports: dict, question: str) -> str:
    return ("You are the CHAIR of a council of three judges who each read the same evidence packet about a language model. Merge their reports into one verdict. "
            "For every distinct claim made by any judge decide: 'supported' (the cited evidence carries it and no judge gave a sound objection), 'partly' "
            "(true in a weaker form; say which), or 'unsupported'. Record which judges back it and which object. Prefer the skeptic and the auditor when they "
            "cite evidence against a claim. Do not add facts that are not in the packet.\n\n"
            f"Question: {question}\n\nEvidence packet:\n" + "\n".join(f"{e['id']} [{e['kind']}] {e['text']}" for e in packet)
            + "\n\nReports:\n" + json.dumps(reports, indent=1)
            + '\n\nReply with JSON only: {"explanation": "<one paragraph a newcomer can follow: how the model gets its answer, and how sure we can be>", '
              '"verdicts": [{"claim": "...", "verdict": "supported|partly|unsupported", "backed_by": ["mechanist"], "objections": ["skeptic: ..."], "evidence": ["E1"]}], '
              '"open_questions": ["<a measurement that would settle a doubt>"]} with 5 to 8 verdicts.')


def parse(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("the judge did not return JSON")
    return json.loads(m.group(0))


_NUM = re.compile(r"(?<![A-Za-z0-9.])[-+−]?\d+(?:\.\d+)?%?")


def ground(claims: list, packet: list) -> list:
    """Mechanical check of each claim: do the cited ids exist, and does every number in the claim occur in the cited evidence?
    Small integers (layer and head indices, counts) are looked up as whole numbers in the cited text too."""
    by = {e["id"]: e["text"] for e in packet}
    nums = lambda s: {x.replace("−", "-").lstrip("+").rstrip("%") for x in _NUM.findall(s)}
    out = []
    for c in claims:
        cited = [i for i in c.get("evidence", []) if i in by]
        missing = [i for i in c.get("evidence", []) if i not in by]
        pool = set()
        for i in cited:
            pool |= nums(by[i])
        pool |= {x.lstrip("-") for x in pool}
        loose = [x for x in nums(c["claim"]) if x not in pool and x.lstrip("-") not in pool]
        out.append(dict(c, grounded=not missing and not loose and bool(cited), unknown_evidence=missing, unsupported_numbers=sorted(loose)))
    return out


def council(b: dict, llm, question: str = "How does this model produce its answer on this prompt, and how sure can we be?", extras: dict | None = None) -> dict:
    packet = evidence_packet(b, extras)
    reports = {}
    for role in ROLES:
        rep = parse(llm(prompt_for(role, packet, question)))
        rep["claims"] = ground(rep.get("claims", []), packet)
        reports[role] = rep
    verdict = parse(llm(chair_prompt(packet, {k: dict(summary=v.get("summary"), claims=[dict(claim=c["claim"], evidence=c.get("evidence", []), confidence=c.get("confidence")) for c in v["claims"]]) for k, v in reports.items()}, question)))
    verdict["verdicts"] = ground(verdict.get("verdicts", []), packet)
    return assemble(packet, reports, verdict, question)


def assemble(packet: list, reports: dict, verdict: dict, question: str, judge: str = "") -> dict:
    claims = [c for rep in reports.values() for c in rep["claims"]] + verdict["verdicts"]
    return dict(kind="council", question=question, judge=judge, packet=packet, reports=reports, verdict=verdict,
                grounding=dict(claims=len(claims), grounded=sum(c["grounded"] for c in claims),
                               unknown_evidence=sum(bool(c["unknown_evidence"]) for c in claims), unsupported_numbers=sum(bool(c["unsupported_numbers"]) for c in claims)))


def provider_llm(model: str | None = None):
    """An ``llm(prompt) -> str`` for whichever API key is set, or None."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        import anthropic
        client, name = anthropic.Anthropic(), model or os.environ.get("PRISM_JUDGE_MODEL", "claude-opus-5-5")

        def ask(prompt: str) -> str:
            msg = client.messages.create(model=name, max_tokens=16000, messages=[{"role": "user", "content": prompt}])
            if msg.stop_reason == "refusal":
                raise RuntimeError("the judge model declined this request")
            return "".join(b.text for b in msg.content if b.type == "text")       # thinking blocks may precede the text
        return ask
    if os.environ.get("OPENAI_API_KEY"):
        import openai
        client, name = openai.OpenAI(), model or os.environ.get("PRISM_JUDGE_MODEL", "gpt-4o")
        return lambda prompt: client.chat.completions.create(model=name, messages=[{"role": "user", "content": prompt}]).choices[0].message.content
    return None
