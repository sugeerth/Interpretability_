"""Retrieval trace: which retrieved passage did the model actually use?

For each question, four passages are retrieved by a plain lexical score (term overlap, as a cheap retriever would)
and placed in the prompt. Prism then measures, for each passage:
  - credited use: the share of the answer's integrated-gradients attribution that falls on the passage's tokens
  - measured use: how much the answer's score (logit of the right answer minus the distractor's) drops when the
    passage is removed and the model re-run (an intervention).
The retriever's ranking is then compared with what the model used.
    python scripts/build_rag_trace.py [model]   -> web/bundles/rag_trace.json
"""
import json, re, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from prism.backend import WhiteBoxModel
from prism.methods import make_task, input_attribution

CASES = [
    dict(q="In which city was the physicist Lise Meitner born?", answer="Vienna", distractor="Berlin", passages=[
        "Lise Meitner worked in Berlin for thirty years, where she led a physics section at the Kaiser Wilhelm Institute.",
        "The physicist Lise Meitner was born in 1878 in Vienna, then the capital of Austria-Hungary.",
        "Berlin is the capital of Germany and its largest city, known for its museums and research institutes.",
        "Nuclear fission was explained in 1939 by Meitner and her nephew Otto Frisch."]),
    dict(q="What metal is the Statue of Liberty's outer skin made of?", answer="copper", distractor="iron", passages=[
        "The Statue of Liberty stands on Liberty Island; its internal frame of iron was designed by Gustave Eiffel.",
        "Visitors to the Statue of Liberty can climb to the crown by reservation.",
        "The outer skin of the statue is made of thin copper sheets, which turned green as they weathered.",
        "Iron is the most common metal used in construction, usually as steel."]),
    dict(q="Which planet has the moon Titan?", answer="Saturn", distractor="Jupiter", passages=[
        "Jupiter's largest moon, Ganymede, is bigger than the planet Mercury; the moon Titan is the second largest moon.",
        "Titan, discovered by Christiaan Huygens in 1655, orbits Saturn and has a thick nitrogen atmosphere.",
        "The planet Jupiter has more than ninety known moons.",
        "Moons are natural satellites that orbit planets."]),
    dict(q="In what year did the Berlin Wall fall?", answer="1989", distractor="1961", passages=[
        "Construction of the Berlin Wall began in August 1961, dividing the city for decades.",
        "The wall fell on 9 November 1989, when border crossings were opened.",
        "Berlin today is home to many memorials to the divided city.",
        "Germany was formally reunified in October 1990."]),
]
STOP = set("the a an of in on at to is was what which who did and for by with its it as that this from".split())
terms = lambda t: [w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in STOP]


def lexical(q, p):
    qs, ps = set(terms(q)), terms(p)
    return round(sum(1 for w in ps if w in qs) / (len(ps) ** 0.5 or 1), 4)


def prompt_of(q, ps):
    return "Answer the question using the passages.\n" + "".join(f"[{i + 1}] {p}\n" for i, p in ps) + f"Question: {q}\nAnswer:"


def spans(m, q, ps):
    """Token span of each passage, from the token counts of growing prefixes."""
    head = "Answer the question using the passages.\n"; out = {}; text = head
    for i, p in ps:
        a = m.encode(text).shape[1]; text += f"[{i + 1}] {p}\n"; out[i] = (a, m.encode(text).shape[1])
    return out


def main(name="Qwen/Qwen3.5-0.8B-Base"):
    m = WhiteBoxModel.load(name, device="cpu")
    first = lambda w: " " + w
    res = dict(kind="rag_trace", date=time.strftime("%Y-%m-%d"), model=name, retriever="lexical term overlap (length-normalised)",
               method="credited use: share of integrated-gradients attribution on each passage's tokens; measured use: drop in the answer's score (logit of the answer minus the distractor) when the passage is removed and the model re-run.", cases=[])
    for c in CASES:
        scores = [lexical(c["q"], p) for p in c["passages"]]
        order = sorted(range(4), key=lambda i: -scores[i])
        ps = [(i, c["passages"][i]) for i in order]                     # prompt order = retriever's ranking
        prompt = prompt_of(c["q"], ps)
        task = make_task(m, prompt, target=first(c["answer"]), contrast=first(c["distractor"]))
        with torch.no_grad():
            lg = m.forward(task.ids).logits[0, -1].float(); pr = lg.softmax(-1)
        full = float(task.metric(m.forward(task.ids).logits))
        ia = input_attribution(m, task, steps=32, max_steps=128)
        ig = ia["integrated_gradients"]; tot = sum(abs(v) for v in ig) or 1
        sp = spans(m, c["q"], ps); rows = []
        for i, p in ps:
            a, b = sp[i]
            rest = [(j, pp) for j, pp in ps if j != i]
            t2 = make_task(m, prompt_of(c["q"], rest), target=first(c["answer"]), contrast=first(c["distractor"]))
            with torch.no_grad():
                l2 = m.forward(t2.ids).logits; v2 = float(t2.metric(l2)); p2 = float(l2[0, -1].float().softmax(-1)[t2.targets[0]])
            rows.append(dict(passage=i + 1, text=p, retriever_score=scores[i], retriever_rank=order.index(i) + 1,
                             has_answer=c["answer"].lower() in p.lower(), has_distractor=c["distractor"].lower() in p.lower(),
                             credited=round(sum(ig[a:b]) / tot, 4), credited_abs=round(sum(abs(v) for v in ig[a:b]) / tot, 4),
                             removed_score=round(v2, 4), score_drop=round(full - v2, 4), p_answer_removed=round(p2, 4)))
        used = max(rows, key=lambda r: r["score_drop"])
        res["cases"].append(dict(question=c["q"], answer=c["answer"], distractor=c["distractor"], prompt=prompt, score=round(full, 4),
                                 p_answer=round(float(pr[task.targets[0]]), 4), p_distractor=round(float(pr[task.contrasts[0]]), 4),
                                 top=m.tok.decode([int(lg.argmax())]), ig_relative_error=ia.get("ig_relative_error"), passages=rows,
                                 retriever_top=order[0] + 1, model_used=used["passage"], agree=order[0] + 1 == used["passage"]))
        print(c["q"], "| retriever top", order[0] + 1, "| model used", used["passage"], [(r["passage"], r["retriever_rank"], r["credited"], r["score_drop"]) for r in rows], flush=True)
    (ROOT / "web" / "bundles" / "rag_trace.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
