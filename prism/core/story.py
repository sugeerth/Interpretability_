"""What every study returns: a story, told from evidence, with each number labelled by how it was obtained.

A story is short on purpose: one question, one headline, a few claims, and the evidence behind each claim.
Every piece of evidence carries a *kind*, so a reader (or the Ask agent) never confuses a readout with a measurement:

    exact      an identity that holds by construction (a split that adds back up to the output)
    measured   the model was changed and re-run, and the change in its output was recorded (an intervention)
    read       a readout of internal state with no intervention (a lens, a probe, a weight statistic)
    estimate   a cheap stand-in for a measurement (a gradient approximation), graded elsewhere against it
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

KINDS = ("exact", "measured", "read", "estimate")


@dataclass
class Evidence:
    id: str
    text: str
    kind: str
    value: float | int | str | None = None
    source: str = ""                 # the stored bundle (or live run) the number comes from

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"evidence kind must be one of {KINDS}, not {self.kind!r}")


@dataclass
class Claim:
    text: str
    evidence: list                   # evidence ids
    kind: str = "read"               # the weakest kind among its evidence


@dataclass
class Story:
    study: str
    subject: str                     # a model name, or an agent run id
    question: str
    headline: str
    claims: list = field(default_factory=list)
    evidence: list = field(default_factory=list)
    caveats: list = field(default_factory=list)
    figure: dict | None = None       # data for one chart, rendered by the dashboard
    tags: list = field(default_factory=list)
    level: str = "model"             # "model" or "agent"

    # ---- building
    def add(self, text: str, kind: str, value=None, source: str = "") -> str:
        """Add one piece of evidence; returns its id (E1, E2, ...)."""
        eid = f"E{len(self.evidence) + 1}"
        self.evidence.append(Evidence(eid, text, kind, value, source))
        return eid

    def claim(self, text: str, *ids: str) -> None:
        kinds = [e.kind for e in self.evidence if e.id in ids]
        if len(kinds) != len(ids):
            raise ValueError(f"claim cites unknown evidence: {ids}")
        weakest = max(kinds, key=KINDS.index) if kinds else "read"
        self.claims.append(Claim(text, list(ids), weakest))

    # ---- reading
    @property
    def kind(self) -> str:
        """The strongest kind any claim rests on: what the headline can be trusted as."""
        return min((c.kind for c in self.claims), key=KINDS.index, default="read")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["kind"] = self.kind
        return d

    def markdown(self) -> str:
        lines = [f"**{self.headline}**", "", f"*{self.question}* — {self.subject}, study `{self.study}`", ""]
        for c in self.claims:
            lines.append(f"- {c.text} [{', '.join(c.evidence)}; {c.kind}]")
        if self.evidence:
            lines += ["", "Evidence:"] + [f"- {e.id} ({e.kind}): {e.text}" for e in self.evidence]
        if self.caveats:
            lines += ["", "Caveats:"] + [f"- {c}" for c in self.caveats]
        return "\n".join(lines)
