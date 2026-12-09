"""Tuned lens: starts as the logit lens, training lowers KL, readouts match the logit lens where they should."""
import torch

from prism import methods as M
from prism import tunedlens as T

TEXTS = ["hello world this is a test of the lens", "another line of text for the tuned lens to fit",
         "abcdefghijklmnopqrstuvwxyz and more letters", "the quick brown fox jumps over the lazy dog"] * 3


def test_untrained_tuned_lens_is_the_logit_lens(model):
    H, Hf = T.collect(model, TEXTS, 200)
    g = T.grade_text(model, T.TunedLens(model.n_layers, model.d_model), H, Hf)
    assert g["kl_tuned"] == g["kl_logit"] and g["top1_tuned"] == g["top1_logit"]
    lens_kl = []
    for layer in range(model.n_layers):
        p = torch.log_softmax(model.lens(H[layer]), -1); q = torch.log_softmax(model.lens(Hf), -1)
        lens_kl.append(float(torch.nn.functional.kl_div(p, q, log_target=True, reduction="batchmean")))
    assert all(abs(a - b) < 2e-3 for a, b in zip(g["kl_logit"], lens_kl))


def test_training_lowers_kl(model):
    H, Hf = T.collect(model, TEXTS, 200)
    before = [p.requires_grad for p in model.unembed.parameters()]
    lens = T.train(model, H, Hf, steps=40, batch=32, lr=1e-2)
    g = T.grade_text(model, lens, H, Hf)
    assert sum(g["kl_tuned"]) < sum(g["kl_logit"])
    assert [p.requires_grad for p in model.unembed.parameters()] == before   # the model is left as it was


def test_example_readout_matches_logit_lens(model):
    t = M.make_task(model, "hello world", "a", "b")
    ll = M.logit_lens(model, t)
    r = T.grade_example(model, T.TunedLens(model.n_layers, model.d_model), t, [0.0, 0.5, 1.0])
    assert r["logit"]["metric"] == r["tuned"]["metric"]
    assert all(abs(a - row[-1]) < 2e-3 for a, row in zip(r["logit"]["metric"], ll["grid"]))
    assert r["logit"]["rank"] == ll["target_rank"][:model.n_layers]


def test_stored_tuned_lens_bundle_is_consistent():
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "web" / "bundles"
    b = json.loads((root / "tuned_lens.json").read_text())
    assert b["kind"] == "tuned_lens" and len(b["models"]) >= 10
    for m in b["models"]:
        g, L = m["text"], m["layers"]
        assert all(len(g[k]) == L for k in ("kl_logit", "kl_tuned", "top1_logit", "top1_tuned"))
        assert all(v >= 0 for v in g["kl_logit"] + g["kl_tuned"]) and all(0 <= v <= 1 for v in g["top1_tuned"])
        for e in m["examples"]:
            assert len(e["patching_last"]) == len(e["logit"]["metric"]) == len(e["tuned"]["metric"]) == L
            r = T._pearson(e["patching_last"], e["logit"]["metric"])
            assert r is None or abs(r - e["logit"]["tracks_patching"]) < 2e-3
