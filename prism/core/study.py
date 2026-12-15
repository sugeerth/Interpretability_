"""The one interface every Prism method implements.

A ``Study`` answers one question about a model or an agent and tells the answer as a ``Story``. It has two ways in:

* ``measure(subject, **kw)`` runs the method live on a loaded model (or an agent run) and returns a result dict;
* ``results(store)`` reads the same result dicts back from Prism's stored bundles, so every story can be told
  again later with no model loaded (this is what the static site and the Ask agent use).

Either way the result goes through ``story(result)``, which turns numbers into a headline, claims and evidence, and
``checks(result)``, which states what must hold for the result to be trusted (sums that must add up, counts that must
follow from the stored numbers). Subclasses fill in the class attributes and those methods; nothing else is required.

    class WhereAnswerForms(Study):
        name, question, level, family, kind = "logit_lens", "Where does the answer form?", "model", "where", "read"
        bundles = ("sweep",)
        def results(self, store): ...
        def story(self, r): ...

Studies register themselves with ``@register``; ``REGISTRY`` maps names to instances.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .story import KINDS, Story

ROOT = Path(__file__).resolve().parents[2]
BUNDLES = ROOT / "web" / "bundles"


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""


class BundleStore:
    """Read-only access to stored results: ``web/bundles/index.json`` and the bundles it lists."""

    def __init__(self, root: Path | str = BUNDLES):
        self.root = Path(root)
        self.index = json.loads((self.root / "index.json").read_text()) if (self.root / "index.json").exists() else []
        self._cache = {}

    def get(self, bid: str) -> dict | None:
        if bid not in self._cache:
            p = self.root / f"{bid}.json"
            self._cache[bid] = json.loads(p.read_text()) if p.exists() else None
        return self._cache[bid]

    def of_kind(self, *kinds: str):
        """(entry, bundle) for every stored bundle of the given kinds, in index order."""
        for x in self.index:
            if x.get("kind") in kinds:
                b = self.get(x["id"])
                if b is not None:
                    yield x, b


class Study:
    name: str = ""
    title: str = ""
    question: str = ""
    level: str = "model"          # "model": about a network's internals; "agent": about a multi-step tool-using run
    family: str = ""              # where / who / why / estimate / geometry / decision / ... (docs/METHODS.md)
    kind: str = "read"            # the strongest evidence this study produces
    bundles: tuple = ()           # stored bundle kinds it can tell stories from
    keywords: tuple = ()          # extra words the Ask agent matches questions against
    sources: tuple = ()           # papers the method comes from (title, url)
    code: str = ""                # where the live measurement lives

    # ---- the interface
    def measure(self, subject, **kw) -> dict:
        raise NotImplementedError(f"{self.name}: no live measurement; stories come from stored bundles ({', '.join(self.bundles)})")

    def results(self, store: BundleStore) -> list:
        return []

    def story(self, result: dict) -> Story:
        raise NotImplementedError

    def checks(self, result: dict) -> list:
        return []

    # ---- derived
    def stories(self, store: BundleStore | None = None) -> list:
        store = store or BundleStore()
        return [self.story(r) for r in self.results(store)]

    def new_story(self, subject: str, headline: str, **kw) -> Story:
        return Story(study=self.name, subject=subject, question=self.question, headline=headline, level=self.level,
                     tags=[self.family, self.level], **kw)

    def describe(self) -> dict:
        return dict(name=self.name, title=self.title, question=self.question, level=self.level, family=self.family,
                    kind=self.kind, bundles=list(self.bundles), keywords=list(self.keywords),
                    sources=[dict(title=t, url=u) for t, u in self.sources], code=self.code)

    def __repr__(self):
        return f"<{type(self).__name__} {self.name}: {self.question}>"


REGISTRY: dict = {}


def register(cls):
    """Class decorator: validate a Study subclass and add one instance to ``REGISTRY``."""
    inst = cls()
    assert inst.name and inst.question and inst.level in ("model", "agent") and inst.kind in KINDS, cls
    assert inst.name not in REGISTRY, f"duplicate study name {inst.name}"
    REGISTRY[inst.name] = inst
    return cls


def studies(level: str | None = None) -> list:
    _load()
    return [s for s in REGISTRY.values() if level in (None, s.level)]


def get(name: str) -> Study:
    _load()
    return REGISTRY[name]


def _load():
    from .. import studies as _  # noqa: F401  (importing the package registers every study)
