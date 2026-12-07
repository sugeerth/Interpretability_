"""The frontier investigator: an agent that examines a large open-weights model by running it and switching its parts off.

It works on a blackboard of the Cairn kind (facts, intents, hints): every measurement is a fact, every hypothesis to
test is an intent drawn from facts, and the investigation ends when every intent is concluded. Two boards:

    Board            in memory; the rule planner below proposes the intents (no API key, no server)
    CairnBoard       a running Cairn server (github.com/oritera/Cairn); Cairn's dispatcher can run Claude Code
                     workers as the reasoners that propose intents and decide when the goal is met, while this
                     process is the only worker that executes intents, because it holds the model

The instrument is ``prism.stream.StreamedModel``: the model runs with the library's own code, its weights fetched
layer by layer, so a model far larger than memory can be run and intervened on. Every fact carries one label:

    read                       from the configuration or the checkpoint headers
    measured identity          an exact equality the run must satisfy (the split adds up to the logit gap)
    measured readout           read off the run (the logit lens), no intervention
    credited                   a part's share of the logit gap under the exact split (a hypothesis, not a cause)
    measured by intervention   the part switched off at the answer position and the gap measured again

A credited share becomes a claim only after its switch-off: confirmed (the gap moves the predicted way by at least half
the credit), weaker than predicted, or refuted. Interventions act at the answer position only.
"""
from __future__ import annotations

import json
import re
import threading
import time
import urllib.request
from typing import Callable, Optional

from .analyst import _verdict

PART = re.compile(r"\b(attn|mlp) (\d+)\b|\bexpert (\d+)\.(\d+)\b")
NAMING = ("Start every intent with an 'OFF: <parts>;' clause listing exactly the parts to switch off together, written as "
          "'attn L' (layer L's attention output), 'mlp L' (layer L's whole feed-forward or expert block) or 'expert L.E' "
          "(expert E of layer L), joined by ' + ', e.g. 'OFF: mlp 32; ...' or 'OFF: attn 21 + expert 29.9; ...'. "
          "Parts named elsewhere in the text are not switched off. An expert's write is part of its layer's 'mlp L'.")


def parse_parts(text: str) -> list:
    """The parts an intent switches off. An ``OFF: ...;`` clause is authoritative; failing that, parts written in
    quotes; failing that, every part named. (Prose that only mentions a part must not switch it off.)"""
    m = re.search(r"OFF:\s*([^;\n]*)", text)
    if m:
        text = m.group(1)
    else:
        quoted = re.findall(r"['`\"]([^'`\"]{3,24})['`\"]", text)
        if any(PART.search(x) for x in quoted):
            text = " ".join(quoted)
    out = []
    for m in PART.finditer(text):
        p = (m.group(1), int(m.group(2))) if m.group(1) else ("expert", int(m.group(3)), int(m.group(4)))
        if p not in out:
            out.append(p)
    return out


def part_name(p) -> str:
    return f"expert {p[1]}.{p[2]}" if p[0] == "expert" else f"{p[0]} {p[1]}"


def verdict(predicted: float, measured: float, gap: float) -> str:
    """As the analyst's, except for a credit next to zero, whose claim is that the switch-off does little: confirmed if
    the measured change also stays within 5% of the gap, refuted otherwise."""
    if abs(predicted) < 0.02 * abs(gap):
        return "confirmed" if abs(measured) < 0.05 * abs(gap) else "refuted"
    return _verdict(predicted, measured)


# ------------------------------------------------------------------------------------------------ the instrument
class Instrument:
    def __init__(self, sm, prompt: str, target: Optional[str] = None, contrast: Optional[str] = None, chat: bool = False):
        self.sm, self.prompt = sm, prompt
        self.ids = list(prompt) if isinstance(prompt, (list, tuple)) else sm.encode(prompt, chat=chat)
        sm.prepare(self.ids)
        self.rec = sm.last()
        lg = self.rec["logits"]
        order = lg.argsort(descending=True)
        self.a = sm.token_id(target) if target else int(order[0])
        self.b = sm.token_id(contrast) if contrast else int(order[1] if int(order[0]) == self.a else order[0])
        self.credit = sm.credit(self.rec, self.a, self.b)
        self.gap = self.credit["gap"]

    def tok(self, i):
        return self.sm.tok.decode([i]) if self.sm.tok is not None else str(i)

    def top(self, lg, k=5):
        p = lg.float().softmax(-1); v, i = p.topk(k)
        return [dict(token=self.tok(int(j)), p=round(float(x), 4)) for x, j in zip(v, i)]

    def baseline(self) -> dict:
        c = self.credit
        cand = dict(c["parts"]); cand.pop("embed", None)
        cand.update(c["experts"])
        lens = self.sm.lens(self.rec, self.a, self.b)
        first = next((r["layer"] for r in lens if r["rank"] == 0 and all(x["rank"] == 0 for x in lens[r["layer"]:])), None)
        routing = {L: [p["expert"] for p in ps] for L, ps in self.rec["experts"].items()}
        return dict(prompt=self.prompt, tokens=[self.tok(i) for i in self.ids], target=self.tok(self.a), contrast=self.tok(self.b), target_id=self.a, contrast_id=self.b,
                    gap=round(self.gap, 4), top=self.top(self.rec["logits"]), split_error=abs(c["sum"] - c["gap"]),
                    credits={k: round(v, 4) for k, v in sorted(cand.items(), key=lambda kv: -abs(kv[1]))},
                    embed=round(c["parts"]["embed"], 4), lens=lens, readable_from=first, routing=routing)

    def knockout(self, parts: list) -> dict:
        t0 = time.time()
        r = self.sm.last(parts)
        g = float(r["logits"][self.a] - r["logits"][self.b])
        allc = dict(self.credit["parts"]); allc.update(self.credit["experts"])
        credited = sum(allc.get(part_name(p), 0.0) for p in parts)
        # the same removal with nothing downstream allowed to react: take the parts' writes out of the final residual
        # and apply the live final norm. credited -> this: the norm's rescaling; this -> measured: the later layers.
        x = self.rec["resid"][self.sm.n_layers - 1].clone()
        for p in parts:
            if p[0] == "expert":
                x -= next(q["vec"] for q in self.rec["experts"].get(p[1], []) if q["expert"] == p[2])
            else:
                x -= self.rec[p[0]][p[1]]
        lg0 = self.sm.logits(self.sm.final_norm(x[None])[0].float())
        no_down = float(lg0[self.a] - lg0[self.b]) - self.gap
        small = abs(credited) < 0.02 * abs(self.gap)          # credited next to nothing: the claim is "switching it off does little"
        return dict(parts=[part_name(p) for p in parts], gap_before=round(self.gap, 4), gap_after=round(g, 4),
                    measured=round(g - self.gap, 4), predicted=round(-credited, 4), live_norm_only=round(no_down, 4), near_zero_credit=small,
                    verdict=verdict(-credited, g - self.gap, self.gap),
                    top_after=self.top(r["logits"], 3), seconds=round(time.time() - t0, 1))


# ------------------------------------------------------------------------------------------------ boards
class Board:
    """In-memory blackboard with Cairn's three primitives."""

    def __init__(self, origin: str, goal: str):
        self.facts = [dict(id="origin", text=origin), dict(id="goal", text=goal)]
        self.intents, self.hints, self.done = [], [], None

    def add_fact(self, text, data=None, label="", src=("origin",), creator="prism"):
        """An intent drawn from ``src`` and concluded at once by this worker (how Cairn records a direct measurement)."""
        i = self.propose(text.split(":")[0].split("[")[0].strip(), src, creator, data=None)
        return self.conclude(i, text, data, label)

    def propose(self, text, src, creator, data=None):
        iid = f"i{len(self.intents) + 1:03d}"
        self.intents.append(dict(id=iid, frm=list(src), text=text, creator=creator, data=data, to=None))
        return iid

    def conclude(self, iid, text, data=None, label=""):
        fid = f"f{len(self.facts) - 1:03d}"
        self.facts.append(dict(id=fid, text=text, label=label, data=data))
        next(i for i in self.intents if i["id"] == iid)["to"] = fid
        return fid

    def open_intents(self):
        return [i for i in self.intents if i["to"] is None]

    def complete(self, src, text):
        self.done = dict(frm=list(src), text=text)

    def export(self):
        return dict(facts=self.facts, intents=self.intents, hints=self.hints, complete=self.done)


class CairnBoard(Board):
    """The same board on a Cairn server. Facts and intents live on the server; this process keeps the measurement data."""

    def __init__(self, server: str, title: str, origin: str, goal: str, worker: str = "prism-instrument", hints=()):
        self.server, self.worker = server.rstrip("/"), worker
        p = self._req("POST", "/projects", dict(title=title, origin=origin, goal=goal, bootstrap_enabled=False,
                                               hints=[dict(content=h, creator="prism") for h in hints] or None))
        self.pid = p["project"]["id"]
        self.local = {}                     # fact id -> (label, data)
        self.done = None

    def _req(self, method, path, body=None):
        req = urllib.request.Request(self.server + path, method=method, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"content-type": "application/json"})
        return json.loads(urllib.request.urlopen(req, timeout=60).read() or b"null")

    def state(self):
        return self._req("GET", f"/projects/{self.pid}")

    @property
    def facts(self):
        return [dict(id=f["id"], text=f["description"], **dict(zip(("label", "data"), self.local.get(f["id"], ("", None))))) for f in self.state()["facts"]]

    @property
    def intents(self):
        return [dict(id=i["id"], frm=i["from"], text=i["description"], creator=i["creator"], worker=i.get("worker"), to=i["to"]) for i in self.state()["intents"]]

    def propose(self, text, src, creator, data=None, claim=False):
        body = {"from": list(src), "description": text, "creator": creator}
        if claim:
            body["worker"] = self.worker
        return self._req("POST", f"/projects/{self.pid}/intents", body)["id"]

    def add_fact(self, text, data=None, label="", src=("origin",), creator="prism"):
        iid = self.propose(text.split(":")[0].split("[")[0].strip(), src, self.worker, claim=True)
        return self.conclude(iid, text, data, label)

    def claim(self, iid):
        self._req("POST", f"/projects/{self.pid}/intents/{iid}/heartbeat", dict(worker=self.worker))

    def conclude(self, iid, text, data=None, label=""):
        r = self._req("POST", f"/projects/{self.pid}/intents/{iid}/conclude", dict(worker=self.worker, description=text))
        fid = (r.get("fact") or {}).get("id") or r.get("to") or r.get("intent", {}).get("to")
        self.local[fid] = (label, data)
        return fid

    def open_intents(self):
        return [i for i in self.intents if i["to"] is None and i["to"] != "goal"]

    def complete(self, src, text):
        self._req("POST", f"/projects/{self.pid}/complete", {"from": list(src), "description": text, "worker": self.worker})
        self.done = dict(frm=list(src), text=text)

    def project_status(self):
        return self.state()["project"].get("status")

    def export(self):
        s = self.state()
        return dict(cairn_project=self.pid, facts=self.facts, intents=self.intents, hints=s.get("hints", []),
                    status=s["project"].get("status"), complete=self.done)


# ------------------------------------------------------------------------------------------------ texts
def origin_text(repo, prompt, n_layers, is_moe, extra=""):
    return (f"Model {repo} ({n_layers} layers{', mixture of experts' if is_moe else ''}), run by Prism with its weights streamed "
            f"layer by layer. Prompt: {prompt!r}. The question: which parts of the model produce its answer at the last position, "
            f"shown by switching them off. {NAMING} {extra}").strip()


GOAL = ("Every credited part that matters has been switched off at the answer position and labelled confirmed, weaker than "
        "predicted, or refuted by the measured change in the logit gap; the strongest claims are stated with their numbers.")


def baseline_text(b, card):
    top = ", ".join(f"{t['token']!r} {t['p']:.2f}" for t in b["top"][:3])
    cr = ", ".join(f"{k} {v:+.2f}" for k, v in list(b["credits"].items())[:8])
    lens = (f"[measured readout] the answer leads from layer {b['readable_from']} on (logit lens). " if b['readable_from'] is not None else
            f"[measured readout] {b['target']!r} is not the top token at any depth (logit lens). ")
    return (f"Baseline [measured]: next token {top}. Logit gap {b['target']!r} over {b['contrast']!r} = {b['gap']:.3f}. "
            f"[measured identity] the exact split adds up to the gap within {b['split_error']:.1e}. " + lens +
            f"[credited, not yet tested] largest shares: {cr}; embedding {b['embed']:+.2f}. "
            f"[read] {card}")


def test_intent(parts, credits, gap, why=""):
    names = [part_name(p) for p in parts]
    c = sum(credits.get(n, 0.0) for n in names)
    return (f"OFF: {' + '.join(names)}; switch {'them' if len(names) > 1 else 'it'} off at the answer position. "
            f"Credited {c:+.2f} of the {gap:.2f} gap, so the gap should change by about {-c:+.2f}{' if the credit is causal' if c else ''}. {why}").strip()


def result_text(k):
    lead = ", ".join(f"{t['token']!r} {t['p']:.2f}" for t in k["top_after"])
    v = k["verdict"]
    why = (f" Without later layers reacting (final norm live) the change would be {k['live_norm_only']:+.2f}, so the norm accounts for "
           f"{k['live_norm_only'] - k['predicted']:+.2f} and later layers for {k['measured'] - k['live_norm_only']:+.2f}.")
    return (f"[measured by intervention] {' + '.join(k['parts'])} off at the answer position: gap {k['gap_before']:.2f} -> {k['gap_after']:.2f} "
            f"(change {k['measured']:+.2f}; credited change {k['predicted']:+.2f}). Verdict: {v}.{why} Next token afterwards: {lead}.")


# ------------------------------------------------------------------------------------------------ the rule planner
def plan(base: dict, tested: set, budget: int, rng_seed: int = 0) -> list:
    """Intents from the baseline: the largest credited layer parts and experts one at a time, the top five together,
    and one control with a credit near zero (it should do nearly nothing)."""
    cr = base["credits"]
    layer_parts = [k for k in cr if not k.startswith("expert")]
    experts = [k for k in cr if k.startswith("expert")]
    out = []
    for k in layer_parts[:4] + experts[:3]:
        out.append(([parse_parts(k)[0]], f"Largest credited {'expert' if k.startswith('expert') else 'layer part'}."))
    out.append(([parse_parts(k)[0] for k in layer_parts[:5]], "The five largest layer parts together."))
    quiet = [k for k in layer_parts if abs(cr[k]) < 0.02 * abs(base["gap"]) + 1e-6]
    if quiet:
        out.append(([parse_parts(quiet[len(quiet) // 2])[0]], "Control: credited almost nothing, so switching it off should change little."))
    out = [(p, w) for p, w in out if tuple(map(tuple, p)) not in tested]
    return out[:budget]


def follow_up(k: dict, credits: dict) -> list:
    """A credited expert that did less than predicted: test its whole block, to see whether the others make up for it."""
    out = []
    if k["verdict"] in ("weaker than predicted", "refuted") and len(k["parts"]) == 1 and k["parts"][0].startswith("expert"):
        L = int(k["parts"][0].split()[1].split(".")[0])
        out.append(([("mlp", L)], f"Follow-up: {k['parts'][0]} did less than credited; does its whole block?"))
    return out


# ------------------------------------------------------------------------------------------------ the loop
def card_text(sm) -> str:
    try:
        t = sm.src.total_parameters()
        size = f"{t['parameters'] / 1e9:.1f}B parameters in {t['shards']} shards ({t['bytes'] / 1e9:.0f} GB)"
    except Exception:
        size = "size unknown"
    E = getattr(sm.cfg, "num_local_experts", None) or getattr(sm.cfg, "num_experts", None) or getattr(sm.cfg, "n_routed_experts", None)
    k = getattr(sm.cfg, "num_experts_per_tok", None)
    return f"{sm.cfg.model_type}, {size}" + (f", {E} experts per layer, {k} per token" if E else "") + "."


def investigate(sm, prompt: str, target=None, contrast=None, budget: int = 10, board: Optional[Board] = None,
                reasoner: str = "rules", wait_for_reasoner: float = 600.0, say: Callable = print, chat: bool = False) -> dict:
    """Run one investigation. ``reasoner='rules'``: this process proposes the intents and completes the project.
    ``reasoner='cairn'``: Cairn's dispatcher (Claude Code workers) proposes intents and completes it; this process only
    executes intents, and stops when the project is completed, nothing is open for ``wait_for_reasoner`` seconds,
    or ``budget`` tests have run."""
    t0 = time.time()
    card = card_text(sm)
    say("card:", card)
    inst = Instrument(sm, prompt, target, contrast, chat=chat)
    if callable(board):                      # open the board only once the model has run, so reasoners start from a measurement
        board = board()
    if board is None:
        board = Board(origin_text(sm.repo, prompt, sm.n_layers, sm.is_moe), GOAL)
    base = inst.baseline()
    f_base = board.add_fact(baseline_text(base, card), data=base, label="baseline")
    say("baseline:", baseline_text(base, card))
    results, tested, n = [], set(), 0

    def run_intent(i):
        nonlocal n
        parts = parse_parts(i["text"])
        if not parts:
            return board.conclude(i["id"], "No part could be read from this intent, so nothing was switched off. " + NAMING, label="unparsed")
        if isinstance(board, CairnBoard):
            board.claim(i["id"])
            stop = threading.Event()
            threading.Thread(target=lambda: [board.claim(i["id"]) for _ in iter(lambda: stop.wait(5), True)], daemon=True).start()
        try:
            k = inst.knockout(parts)
        finally:
            if isinstance(board, CairnBoard):
                stop.set()
        n += 1
        tested.add(tuple(map(tuple, parts)))
        results.append(dict(k, intent=i["text"], by=i.get("creator")))
        say(result_text(k))
        return board.conclude(i["id"], result_text(k), data=k, label="intervention")

    if reasoner == "rules":
        queue = plan(base, tested, budget)
        for parts, why in queue:
            board.propose(test_intent(parts, base["credits"], base["gap"], why), [f_base], "prism-rules")
        while board.open_intents() and n < budget:
            i = board.open_intents()[0]
            fid = run_intent(i)
            for parts, why in follow_up(results[-1], base["credits"]) if results else []:
                if tuple(map(tuple, parts)) not in tested and n + len(board.open_intents()) < budget:
                    board.propose(test_intent(parts, base["credits"], base["gap"], why), [fid], "prism-rules")
        board.complete([f["id"] for f in board.facts if f.get("label") == "intervention"][:20] or [f_base], summary(base, results))
    else:
        idle = time.time()
        while n < budget:
            if board.project_status() not in (None, "active", "running"):
                break
            todo = [i for i in board.open_intents() if not i.get("worker") or i.get("worker") == board.worker]
            if not todo:
                if time.time() - idle > wait_for_reasoner:
                    break
                time.sleep(3)
                continue
            run_intent(todo[0]); idle = time.time()
    out = dict(kind="frontier_investigation", model=sm.repo, card=card, reasoner=reasoner, baseline=base, tests=results,
               board=board.export(), summary=summary(base, results), seconds=round(time.time() - t0),
               fetched_gb=round(sm.src.bytes_read / 1e9, 2), fetch_seconds=round(sm.fetch_seconds))
    return out


def summary(base: dict, results: list) -> str:
    if not results:
        return "No part was switched off."
    conf = [r for r in results if r["verdict"] == "confirmed"]
    weak = [r for r in results if r["verdict"] == "weaker than predicted"]
    ref = [r for r in results if r["verdict"] == "refuted"]
    ctl = [r for r in results if r.get("near_zero_credit")]
    big = max(results, key=lambda r: abs(r["measured"]))
    s = (f"{len(results)} switch-offs on {base['target']!r} over {base['contrast']!r} (gap {base['gap']:.2f}): "
         f"{len(conf)} confirmed, {len(weak)} weaker than predicted, {len(ref)} refuted ({len(ctl)} of the tests had a credit near zero). "
         f"Largest measured effect: {' + '.join(big['parts'])}, change {big['measured']:+.2f} (credited {big['predicted']:+.2f}).")
    return s
