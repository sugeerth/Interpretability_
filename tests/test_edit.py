"""Editing a model by activations and by weights (prism/edit.py)."""
import pytest
import torch

from prism import edit as E


def test_parse_round_trips_and_rejects_bad_specs():
    for s in ["act:mlp:2*0", "act:attn:1*0.5", "act:neuron:2.7*0", "act:neuron:1.3=2.5", "act:head:0.1*1.5", "w:neuron_out:2.7*2", "w:neuron_in:0.4*0", "w:head_out:1.2*0"]:
        assert str(E.parse(s)) == s
    e = E.parse("w:neuron_out:1.5+\" b\"*2")
    assert (e.op, e.token, e.value) == ("add_token", " b", 2.0)
    assert E.parse("w:neuron_out:1.5- b").op == "remove_token"
    for bad in ["act:mlp:2.1*0", "w:mlp:2*0", "neuron:1.2*0", "act:mlp:1.2*0", "w:neuron_out:1.2=3", "act:head:1.2+x", "act:neuron:1*0"]:
        with pytest.raises(ValueError):
            E.parse(bad)


@pytest.mark.parametrize("unit,idx", [("neuron", 17), ("head", 2)])
def test_activation_and_weight_edits_are_the_same_edit(model, unit, idx):
    assert E.equivalence(model, "abcabcab", 1, idx, 0.0, unit) < 1e-5
    assert E.equivalence(model, "abcabcab", 2, idx, 2.5, unit) < 1e-4


def test_weight_edits_are_undone_and_a_scale_of_one_changes_nothing(model):
    before = {n: p.detach().clone() for n, p in model.model.named_parameters()}
    out = E.run(model, "abcab", ["w:neuron_out:1.3*0", "w:neuron_in:2.5*3", "w:head_out:0.1*0", "w:neuron_out:2.2- c"], generate=3)
    assert out["kind"] == "measured" and len(out["edits"]) == 4
    assert all(torch.equal(p, before[n]) for n, p in model.model.named_parameters())
    same = E.run(model, "abcab", ["act:neuron:1.3*1", "w:head_out:0.1*1"], generate=3)
    assert same["before"] == same["after"] and same["kl"] == 0


def test_removing_a_token_direction_leaves_the_neuron_blind_to_it(model):
    u = E._token_dir(model, " c")
    with E.weight_edits(model, [E.parse("w:neuron_out:2.9- c")]):
        assert abs(float(model.mlp_proj_matrix(2)[9].float() @ u)) < 1e-5
    with E.weight_edits(model, [E.parse("w:neuron_out:2.9+ c*1")]):
        row = model.mlp_proj_matrix(2)[9].float()
    assert float(row @ u) != 0


def test_saved_checkpoint_reproduces_the_activation_edit(model, tmp_path):
    from transformers import GPT2LMHeadModel
    E.save_edited(model, ["act:neuron:1.11*0", "act:head:2.3*0.5"], str(tmp_path))
    ids = model.encode("abcabc")
    with torch.no_grad():
        want = model.forward(ids, hooks=E.hooks(model, [E.parse("act:neuron:1.11*0"), E.parse("act:head:2.3*0.5")])).logits
        got = GPT2LMHeadModel.from_pretrained(str(tmp_path), attn_implementation="eager")(ids).logits
    assert float((want - got).abs().max()) < 1e-4
    with pytest.raises(ValueError):
        E.save_edited(model, ["act:neuron:1.1=3"], str(tmp_path))


def test_stored_edit_runs_hold_together():
    """web/bundles/edits.json (scripts/build_edits.py): the same edit by activation and by weight gave the same run."""
    import json
    from pathlib import Path
    d = json.loads((Path(__file__).resolve().parents[1] / "web/bundles/edits.json").read_text())
    assert {r["sweep"] for r in d["runs"]} == {"capital", "ioi", "greater", "ioi-pythia", "m-smollm2-135m"}
    for r in d["runs"]:
        act, w = r["edits"][0], r["edits"][1]
        assert act["edits"][0].startswith("act:head") and w["edits"][0].startswith("w:head_out")
        assert act["after"] == w["after"] and r["equivalence"]["neuron"] < 1e-3 and r["equivalence"]["head"] < 1e-3
        assert all(e["before"] == r["edits"][0]["before"] for e in r["edits"])
        for e in r["edits"]:
            [E.parse(s) for s in e["edits"]]
    cap = next(r for r in d["runs"] if r["sweep"] == "capital")
    rome = next(e for e in cap["edits"] if "Rome" in e["title"])
    assert rome["after"]["top"][0]["token"] == " Rome" and rome["after"]["metric"] < 0 < rome["before"]["metric"]


def test_switching_off_every_head_equals_switching_off_the_attention_layer(model):
    """With the out-projection bias at zero (as in the tiny model), the layer's attention output is the sum of its heads."""
    assert float(model._attn_proj(model.blocks[1]).bias.abs().max()) == 0
    ids = model.encode("abcabcab")
    with torch.no_grad():
        a = model.forward(ids, hooks=E.hooks(model, [E.parse(f"act:head:1.{h}*0") for h in range(model.n_heads)])).logits
        b = model.forward(ids, hooks=E.hooks(model, [E.parse("act:attn:1*0")])).logits
        c = model.forward(ids).logits
    assert float((a - b).abs().max()) < 1e-5 and float((b - c).abs().max()) > 1e-4


def test_stored_knockout_bundle():
    """Each map's ranked knockout starts at the stored score, removes parts in credit order, and the capital map's
    top-credited parts beat every random draw of the same size."""
    import json, pathlib
    p = pathlib.Path(__file__).resolve().parents[1] / "web" / "bundles" / "knockout.json"
    d = json.loads(p.read_text())
    assert d["kind"] == "knockout" and d["maps"]
    for sid, x in d["maps"].items():
        R = x["ranked"]
        assert abs(R[0]["metric"] - x["metric_stored"]) < 1e-3, sid
        assert all(R[k]["parts"] == R[-1]["parts"][:k] for k in range(len(R))), sid
        cred = [s["credited"] for s in x["single"]]
        assert cred == sorted(cred, reverse=True) and all(c > 0 for c in cred), sid
        assert all(len(r["metric"]) == len(R) and r["metric"][0] == R[0]["metric"] for r in x["random"]), sid
    cap = d["maps"]["capital"]
    assert cap["ranked"][-1]["metric"] < 0 < cap["ranked"][0]["metric"]
    assert all(cap["ranked"][-1]["metric"] < r["metric"][-1] for r in cap["random"])


def test_stored_circuit_lab_bundle():
    """Keep-only (sufficiency) and every-part knockout runs: internally consistent, and on GPT-2's capital map the parts
    the model needs restore far more of the answer than the parts the map credits."""
    import json, pathlib
    d = json.loads((pathlib.Path(__file__).resolve().parents[1] / "web" / "bundles" / "circuitlab.json").read_text())
    assert d["kind"] == "circuitlab" and d["maps"]
    for sid, x in d["maps"].items():
        assert abs(x["clean"]["metric"] - x["metric_stored"]) < 1e-3, sid
        lo, hi = x["none_kept"]["metric"], x["clean"]["metric"]
        for curve in (x["keep"], x["keep_needed"]):
            assert curve[0]["restored"] == 0 and all(c["parts"] == curve[-1]["parts"][:c["k"]] for c in curve), sid
            for c in curve[1:]:
                assert abs(c["restored"] - (c["metric"] - lo) / (hi - lo)) < 2e-3, sid
        assert len(x["single"]) == x["parts"] and all(len(r["restored"]) == len(x["keep"]) for r in x["random"]), sid
        need = [p for p in sorted(x["single"], key=lambda p: x["single"][p]["noised"])][:len(x["keep_needed"]) - 1]
        assert [x["single"][p]["noised"] for p in need] == [x["single"][p]["noised"] for p in x["keep_needed"][-1]["parts"]], sid
    cap = d["maps"]["capital"]
    assert abs(cap["none_kept"]["metric"] - cap["corrupted_run"]) < 1e-3   # every head and MLP corrupted = the corrupted run
    assert cap["keep_needed"][-1]["restored"] > 0.5 > 0.1 > cap["keep"][-1]["restored"]
    assert all(cap["keep_needed"][-1]["restored"] > r["restored"][-1] for r in cap["random"])
