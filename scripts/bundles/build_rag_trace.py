"""Retrieval trace: which retrieved passage did the model actually use?

For each question, four passages are retrieved by a plain lexical score (term overlap, as a cheap retriever would)
and placed in the prompt. Prism then measures, for each passage:
  - credited use: the share of the answer position's attention (all layers and heads) that lands on the passage
  - measured use: how much the answer's score (logit of the right answer minus the distractor's) drops when the
    passage is removed and the model re-run (an intervention).
The retriever's ranking is then compared with what the model used.
    python scripts/bundles/build_rag_trace.py Qwen/Qwen2.5-1.5B-Instruct [question ...]   -> web/bundles/rag_trace.json
"""
import json, re, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from prism.backend import WhiteBoxModel
from prism.methods import make_task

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
    dict(q="Who wrote the novel Frankenstein?", answer="Mary", distractor="Percy", passages=[
        "Percy Shelley wrote the preface to the novel Frankenstein and edited the novel before it was printed.",
        "Frankenstein was written by Mary Shelley and published anonymously in 1818.",
        "The poet Percy Bysshe Shelley drowned in Italy in 1822.",
        "Gothic novels were popular in Britain in the early nineteenth century."]),
    dict(q="Which element has the chemical symbol K?", answer="Potassium", distractor="Krypton", passages=[
        "Krypton is a noble gas; its chemical symbol is Kr, and the element glows white in discharge tubes.",
        "The symbol K comes from kalium, the Latin name of potassium.",
        "Chemical symbols are one or two letters long.",
        "Potassium reacts violently with water."]),
    dict(q="What language is mostly spoken in Brazil?", answer="Portuguese", distractor="Spanish", passages=[
        "Spanish is spoken in most countries of South America, which surround Brazil on almost every side.",
        "Brazil was a colony of Portugal, and almost all Brazilians speak Portuguese.",
        "Brazil is the largest country in South America.",
        "Many languages are spoken by indigenous peoples of the Amazon."]),
    dict(q="At what temperature in Fahrenheit does water boil at sea level?", answer="212", distractor="100", passages=[
        "Water boils at 100 degrees Celsius at sea level, the temperature Celsius chose as a fixed point.",
        "On the Fahrenheit scale water freezes at 32 degrees and boils at 212 degrees.",
        "Daniel Fahrenheit proposed his temperature scale in 1724.",
        "At high altitude water boils at a lower temperature."]),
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


def split_answer(m, a, b):
    """Numbers like 1989 and 1961 share leading tokens; the prompt then carries the shared part and the
    comparison is made at the first token where the two answers differ."""
    ta, tb = m.tok(" " + a, add_special_tokens=False).input_ids, m.tok(" " + b, add_special_tokens=False).input_ids
    k = next(i for i in range(min(len(ta), len(tb))) if ta[i] != tb[i])
    return m.tok.decode(ta[:k]), m.tok.decode([ta[k]]), m.tok.decode([tb[k]])


def main(name="Qwen/Qwen3.5-0.8B-Base", only=None):
    m = WhiteBoxModel.load(name, device="cpu")
    out_path = ROOT / "web" / "bundles" / "rag_trace.json"
    old = {c["question"]: c for c in json.loads(out_path.read_text())["cases"]} if only and out_path.exists() else {}
    res = dict(kind="rag_trace", date=time.strftime("%Y-%m-%d"), model=name, retriever="lexical term overlap (length-normalised)",
               method="credited use: share of the answer position's attention (averaged over every layer and head) that lands on each passage, out of the attention on all passages; measured use: drop in the answer's score (logit of the answer minus the distractor) when the passage is removed and the model re-run.", cases=[])
    for c in CASES:
        if only and c["q"] not in only and c["q"] in old:
            res["cases"].append(old[c["q"]]); continue
        pre, ta, tb = split_answer(m, c["answer"], c["distractor"])
        scores = [lexical(c["q"], p) for p in c["passages"]]
        order = sorted(range(4), key=lambda i: -scores[i])
        ps = [(i, c["passages"][i]) for i in order]                     # prompt order = retriever's ranking
        prompt = prompt_of(c["q"], ps) + pre
        task = make_task(m, prompt, target=ta, contrast=tb)
        with torch.no_grad():
            out = m.forward(task.ids, cache=["attn"])
        lg = out.logits[0, -1].float(); pr = lg.softmax(-1)
        full = float(task.metric(out.logits))
        att = torch.stack([a[0, :, -1].float().mean(0) for a in out.attn]).mean(0)      # [T]: answer position's attention
        sp = spans(m, c["q"], ps); rows = []
        tot = float(sum(att[a:b].sum() for a, b in sp.values())) or 1
        for i, p in ps:
            a, b = sp[i]
            rest = [(j, pp) for j, pp in ps if j != i]
            t2 = make_task(m, prompt_of(c["q"], rest) + pre, target=ta, contrast=tb)
            with torch.no_grad():
                l2 = m.forward(t2.ids).logits; v2 = float(t2.metric(l2)); p2 = float(l2[0, -1].float().softmax(-1)[t2.targets[0]])
            rows.append(dict(passage=i + 1, text=p, retriever_score=scores[i], retriever_rank=order.index(i) + 1,
                             has_answer=c["answer"].lower() in p.lower(), has_distractor=c["distractor"].lower() in p.lower(),
                             credited=round(float(att[a:b].sum()) / tot, 4),
                             removed_score=round(v2, 4), score_drop=round(full - v2, 4), p_answer_removed=round(p2, 4)))
        used = max(rows, key=lambda r: r["score_drop"])
        res["cases"].append(dict(question=c["q"], answer=c["answer"], distractor=c["distractor"], prompt=prompt, compared=[pre + ta, pre + tb], score=round(full, 4),
                                 p_answer=round(float(pr[task.targets[0]]), 4), p_distractor=round(float(pr[task.contrasts[0]]), 4),
                                 top=m.tok.decode([int(lg.argmax())]), p_pair=round(float(pr[task.targets[0]] / (pr[task.targets[0]] + pr[task.contrasts[0]])), 4), passages=rows,
                                 retriever_top=order[0] + 1, model_used=used["passage"], agree=order[0] + 1 == used["passage"]))
        print(c["q"], "| retriever top", order[0] + 1, "| model used", used["passage"], [(r["passage"], r["retriever_rank"], r["credited"], r["score_drop"]) for r in rows], flush=True)
    out_path.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or None)
