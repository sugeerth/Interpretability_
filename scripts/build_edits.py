"""Edit small models by activation and by weight on the prompts their stored sweeps explain; write web/bundles/edits.json.

For each sweep: the parts it names (largest heads by exact head patching, largest neurons by direct logit attribution)
are edited one way at a time and together, and the model is run again. Every number in the output is measured.
Run: python3 scripts/build_edits.py   (CPU, a few minutes; models load with trust_remote_code=False)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prism import edit as E  # noqa: E402
from prism.backend import WhiteBoxModel  # noqa: E402

SWEEPS = ["capital", "ioi", "greater", "ioi-pythia", "m-smollm2-135m"]


def q(tok: str) -> str:
    return json.dumps(tok)


def plan(b: dict) -> list:
    H = b["head_patching"]["heads"]
    heads = sorted(((v, l, h) for l, row in enumerate(H) for h, v in enumerate(row) if v is not None), key=lambda x: -abs(x[0]))[:3]
    pos = sorted((n for n in b["dla"]["neurons"] if n["dla"] > 0), key=lambda n: -n["dla"])[:3]
    neg = sorted((n for n in b["dla"]["neurons"] if n["dla"] < 0), key=lambda n: n["dla"])[:1]
    tgt = b["predictions"]["target"]["token"]
    con = b["predictions"]["contrast"]["token"]
    (v0, l0, h0), n0 = heads[0], pos[0]
    N = lambda n: f"{n['layer']}.{n['index']}"  # noqa: E731
    out = [
        ("Switch off the largest head (activation)", [f"act:head:{l0}.{h0}*0"]),
        ("The same head, switched off in its weights", [f"w:head_out:{l0}.{h0}*0"]),
        ("Switch off the 3 largest heads", [f"act:head:{l}.{h}*0" for _, l, h in heads]),
        ("Switch off the neuron that writes the answer most (activation)", [f"act:neuron:{N(n0)}*0"]),
        ("Flip that neuron's activation", [f"act:neuron:{N(n0)}*-1"]),
        ("Triple what that neuron writes (weights)", [f"w:neuron_out:{N(n0)}*3"]),
        ("Cut what that neuron reads (input weights)", [f"w:neuron_in:{N(n0)}*0"]),
        (f"Remove {q(tgt)} from what the top 3 neurons write", [f"w:neuron_out:{N(n)}-{q(tgt)}" for n in pos]),
        (f"Make the top 3 neurons write {q(con)} instead", [f"w:neuron_out:{N(n)}-{q(tgt)}" for n in pos] + [f"w:neuron_out:{N(n)}+{q(con)}*4" for n in pos]),
        ("Switch off the 3 largest heads and 3 top neurons", [f"act:head:{l}.{h}*0" for _, l, h in heads] + [f"act:neuron:{N(n)}*0" for n in pos]),
    ]
    if neg:
        out.insert(7, ("Switch off the neuron that pushes against the answer most", [f"act:neuron:{N(neg[0])}*0"]))
    return out


def main():
    res, models = [], {}
    for sid in SWEEPS:
        b = json.loads((ROOT / "web/bundles" / f"{sid}.json").read_text())
        name = b["model"]["name"]
        m = models.get(name) or WhiteBoxModel.load(name, device="cpu", trust_remote_code=False)
        models = {name: m}
        req = b["request"]
        rows = []
        for title, specs in plan(b):
            r = E.run(m, b["prompt"], specs, req.get("target"), req.get("contrast"), k=6, generate=10)
            rows.append(dict(title=title, edits=r["edits"], before=r["before"], after=r["after"], kl=r["kl"]))
            print(sid, "|", title, "|", r["before"]["metric"], "->", r["after"]["metric"], "|", r["after"]["top"][0]["token"], flush=True)
        n0 = next(n for n in sorted(b["dla"]["neurons"], key=lambda n: -n["dla"]))
        l0, h0 = max(((v, l, h) for l, row in enumerate(b["head_patching"]["heads"]) for h, v in enumerate(row) if v is not None), key=lambda x: abs(x[0]))[1:]
        eq = dict(neuron=E.equivalence(m, b["prompt"], n0["layer"], n0["index"], 0.0, "neuron"), head=E.equivalence(m, b["prompt"], l0, h0, 0.0, "head"))
        res.append(dict(sweep=sid, model=name, prompt=b["prompt"], target=rows[0] and E.run(m, b["prompt"], [], req.get("target"), req.get("contrast"), generate=0)["target"],
                        contrast=b["predictions"]["contrast"]["token"], edits=rows, equivalence=eq))
    out = dict(kind="edits", about="Each row: the model run again with the listed edits (measured). act: edits change activations during the run; "
               "w: edits change the weights, which are restored afterwards. equivalence = largest logit difference between switching a part off "
               "by activation and by weight (0 up to float error).", runs=res)
    (ROOT / "web/bundles/edits.json").write_text(json.dumps(out, allow_nan=False))
    print("wrote web/bundles/edits.json")


if __name__ == "__main__":
    main()
