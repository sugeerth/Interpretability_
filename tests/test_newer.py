"""AtP* (GradDrop) and the token-identity patchscope."""
import torch

from prism import methods as M
from prism.newer import _head_atp, atp_star, patchscope


def _task(model):
    return M.make_task(model, "hello world", "a", "b"), model.encode("jello wurld")


def test_atp_without_drop_matches_attribution_patching(model):
    t, cor = _task(model)
    ap = M.activation_patching(model, t, cor)
    clean = model.forward(t.ids, cache=["z"])
    denom = ap["clean_metric"] - ap["corrupt_metric"]
    est = _head_atp(model, t, [z.detach() for z in clean.z], cor, denom)
    assert torch.allclose(est, torch.tensor(ap["attribution_heads"]), rtol=1e-2, atol=2e-3)  # stored metrics are rounded


def test_graddrop_cuts_the_dropped_layer(model):
    t, cor = _task(model)
    clean = model.forward(t.ids, cache=["z"])
    for layer in range(model.n_layers):
        est = _head_atp(model, t, [z.detach() for z in clean.z], cor, 1.0, drop=layer)
        assert torch.all(est[layer] == 0)                  # the only route out of a head is its own layer's output
        if layer < model.n_layers - 1:
            assert est[-1].abs().sum() > 0                  # later layers still get a gradient


def test_atp_star_grades_a_perfect_estimate(model):
    t, cor = _task(model)
    clean = model.forward(t.ids, cache=["z"])
    m_clean = float(t.metric(clean.logits)); m_cor = float(t.metric(model.forward(cor).logits))
    perfect = _head_atp(model, t, [z.detach() for z in clean.z], cor, m_clean - m_cor).tolist()
    r = atp_star(model, t, cor, exact=perfect, k=4, large=0.0)
    assert r["atp"]["spearman"] > 0.999 and r["atp"]["top_k_found"] == 4 and not r["atp"]["missed"]
    assert r["passes"]["atp_star"] == 2 + model.n_layers and len(r["top"]) == 4
    exact = M.head_patching(model, t, cor)["heads"]
    r2 = atp_star(model, t, cor)                            # computes the exact grid itself
    assert r2["top"][0]["exact"] == max((v for row in exact for v in row), key=abs)


def test_patchscope_of_its_own_placeholder_changes_nothing(model):
    prompt = "ab -> ab\ncd -> cd\nX ->"
    t = M.make_task(model, prompt, "a", "b")
    p0 = patchscope(model, t, inspect=prompt, pos=0)
    place = p0["placeholder"]
    p = patchscope(model, t, inspect=prompt, pos=place)      # the placeholder's own state copied onto itself
    plain = model.forward(t.ids).logits[0, -1]
    rank = int((plain > plain[t.target]).sum())
    assert p["scope_rank"] == [rank] * model.n_layers
    assert len(p["lens_rank"]) == model.n_layers and p["current_readable"]["n"] <= model.n_layers


def test_stored_newer_methods_bundle_is_consistent():
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "web" / "bundles"
    d = json.loads((root / "newer_methods.json").read_text())
    sweeps = {x["id"] for x in json.loads((root / "index.json").read_text()) if x["kind"] == "sweep" and not x.get("gpu")}
    assert {x["id"] for x in d["examples"]} == sweeps                 # every stored example is graded
    fewer = 0
    for x in d["examples"]:
        a, p = x["atp"], x["patchscope"]
        for g in (a["atp"], a["atp_star"]):
            assert 0 < g["checks_to_find_all_large"] <= a["n_heads"] and g["top_k_found"] + len(g["missed"]) == a["k"]
        assert a["passes"]["atp_star"] == 2 + p["layers"] and len(p["lens_rank"]) == p["layers"]
        assert p["current_readable"]["n"] == sum(v == 0 for v in p["scope_current_rank"])
        tops = sorted((abs(v) for row in json.loads((root / f"{x['id']}.json").read_text())["head_patching"]["heads"]
                       for v in row if v is not None), reverse=True)
        if json.loads((root / f"{x['id']}.json").read_text())["head_patching"]["measured"] == a["n_heads"]:
            assert abs(abs(a["top"][0]["exact"]) - tops[0]) < 1e-3   # graded against the stored exact grid
        fewer += a["atp_star"]["checks_to_find_all_large"] < a["atp"]["checks_to_find_all_large"]
    assert fewer == 11                                                # quoted in docs/METHODS.md and the research log


def test_stored_grids_reproduce_the_stored_grades():
    import json
    from pathlib import Path
    b = json.loads((Path(__file__).resolve().parents[1] / "web" / "bundles" / "newer_methods.json").read_text())
    for x in b["examples"]:
        a, g = x["atp"], x["atp"]["grids"]
        flat = lambda G: [abs(v) for row in G for v in row]
        big = [i for i, v in enumerate(flat(g["exact"])) if v >= a["large"]]
        assert len(big) == a["n_large"]
        for name in ("atp", "atp_star"):
            e = flat(g[name])
            last = min(e[i] for i in big)                  # the large head the ranking reaches last
            ahead = sum(v > last for v in e)               # heads ranked strictly before it
            tied = sum(v == last for v in e)               # stored values can tie; any order among them is allowed
            assert ahead + 1 <= a[name]["checks_to_find_all_large"] <= ahead + tied, (x["id"], name)
