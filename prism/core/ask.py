"""Ask an interpretability question; get an answer built only from Prism's studies, with every number's kind attached.

    from prism.core.ask import ask
    print(ask("why does the agent call send_email?").markdown())

Routing is deterministic: the question is matched against each study's question, title and keywords, and against the
subjects of its stories (model names, agent run ids). The best studies' matching stories are quoted with their
evidence ids and kinds (exact / measured / read / estimate). Nothing is generated that a study did not produce.

With ``llm=True`` and an API key set, a model rewrites the retrieved stories into one direct answer; it is told to
use only that evidence and to cite it as [study E#]. Without a key, or with llm=False, the answer is the quoted
stories themselves. ``export()`` writes the same index to ``web/bundles/stories.json`` so the page can answer
questions in the browser with the same routing (``web/ask.js``).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .study import BUNDLES, BundleStore, studies

STOP = set("a an the of to in on for and or is are was were be by with what whom how does do did can "
           "it its this that these those at as from into than then there their them they we you i me my your our model models agent "
           "agents prism about tell show please".split())


def words(text: str) -> list:
    return [w for w in re.findall(r"[a-z0-9_.*-]+", text.lower()) if w not in STOP and len(w) > 1]


def _study_score(q: list, qtext: str, s) -> float:
    score = 0.0
    for kw in s.keywords:                                   # phrases count when the whole phrase is in the question
        if " " in kw and kw in qtext:
            score += 4
    kws = set(w for k in s.keywords for w in words(k))
    for w in q:
        score += 3 * (w in kws) + 2 * (w in words(s.title)) + 1 * (w in words(s.question)) + 2 * (FAMILY_WORDS.get(w) == s.family)
    if s.level == "agent" and {"agent", "agents", "tool", "tools", "call", "calls"} & set(qtext.split()):
        score += 1
    return score


FAMILY_WORDS = {"why": "why", "because": "why", "cause": "why", "where": "where", "when": "where", "layer": "where", "who": "who", "which": "who"}


def _subject_score(q: list, subject: str) -> float:
    sw = set(words(subject.replace("-", " ").replace("·", " ")) + words(subject))
    return sum(2 for w in q if w in sw and not w.isdigit()) + sum(1 for w in q if w.isdigit() and w in sw)


def _story_score(q: list, st: dict) -> float:
    hw = set(words(st["headline"]))
    return _subject_score(q, st["subject"]) + sum(1 for w in q if w in hw and w not in FAMILY_WORDS)


@dataclass
class Answer:
    question: str
    studies: list = field(default_factory=list)       # [(name, score)]
    stories: list = field(default_factory=list)       # Story.to_dict()
    text: str = ""
    by: str = "routing"                               # "routing" or the LLM's name

    def to_dict(self):
        return dict(question=self.question, studies=self.studies, stories=self.stories, text=self.text, by=self.by)

    def markdown(self) -> str:
        if self.text:
            return self.text
        if not self.stories:
            return "No study answers that yet. Studies: " + ", ".join(s.name for s in studies())
        out = []
        for st in self.stories:
            out.append(f"**{st['headline']}** ({st['subject']}; `{st['study']}`, {st['kind']})")
            for c in st["claims"]:
                out.append(f"- {c['text']} [{', '.join(c['evidence'])}: {c['kind']}]")
            for e in st["evidence"]:
                out.append(f"  - {e['id']} ({e['kind']}): {e['text']}")
            for c in st["caveats"]:
                out.append(f"  - caveat: {c}")
            out.append("")
        return "\n".join(out).strip()


class Index:
    """Every study's stories, told once from the stored bundles."""

    def __init__(self, store: BundleStore | None = None):
        self.store = store or BundleStore()
        self.studies = studies()
        self.stories = {s.name: [x.to_dict() for x in s.stories(self.store)] for s in self.studies}

    def route(self, question: str, k_studies: int = 2, k_stories: int = 3) -> Answer:
        q, qtext = words(question), " " + question.lower() + " "
        best = {s.name: max((_story_score(q, st) for st in self.stories[s.name]), default=0) for s in self.studies}
        ranked = sorted(((s, _study_score(q, qtext, s) + min(4, best[s.name])) for s in self.studies), key=lambda x: -x[1])
        top = ranked[0][1] if ranked else 0
        ranked = [(s, sc) for s, sc in ranked if sc > 0 and sc >= 0.6 * top][:k_studies]
        ans = Answer(question, studies=[(s.name, round(sc, 1)) for s, sc in ranked])
        for s, _ in ranked:
            told = self.stories[s.name]
            subj = sorted(told, key=lambda st: -_story_score(q, st))
            hit = [st for st in subj if _story_score(q, st) > 0]
            ans.stories += (hit or subj)[:k_stories]
        return ans

    def export(self, path=None) -> dict:
        doc = dict(kind="stories", studies=[dict(s.describe(), n=len(self.stories[s.name])) for s in self.studies],
                   stories=[st for s in self.studies for st in self.stories[s.name]], stop=sorted(STOP))
        path = path or BUNDLES / "stories.json"
        with open(path, "w") as f:
            json.dump(doc, f, separators=(",", ":"))
        return doc


PROMPT = """You answer questions about the internals of language models and agents using ONLY the evidence below.
Each piece of evidence has a kind: exact (an identity that adds up), measured (the model was changed and re-run),
read (a readout with no intervention), estimate (a shortcut). Say which kind each number is. Cite evidence as
[study E#]. If the evidence does not answer the question, say so plainly and name the study that would.
Answer in at most 150 words.

Question: {question}

Evidence:
{evidence}"""


def ask(question: str, llm: bool = False, index: Index | None = None, **route) -> Answer:
    index = index or Index()
    ans = index.route(question, **route)
    if llm and ans.stories:
        from ..judge import provider_llm
        call = provider_llm()
        if call is not None:
            ans.text = call(PROMPT.format(question=question, evidence=json.dumps(ans.stories, indent=0)[:60000]))
            ans.by = "llm"
    return ans
