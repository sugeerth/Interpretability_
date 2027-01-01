"""HeadVis-style head finder and the ICA lens, on the tiny model."""
import torch

from prism.headvis import head_finder, scores
from prism.icalens import fastica, lens


def test_head_scores_are_attention_shares(model):
    s = scores(model, n=12, batch=4)
    assert len(s["heads"]) == model.n_layers * model.n_heads
    for h in s["heads"]:
        for k in ("induction", "duplicate", "previous", "first", "self", "sharpness"):
            assert 0 <= h[k] <= 1 + 1e-6


def test_head_finder_runs_the_test(model):
    s = head_finder(model, k=2, controls=2)
    t = s["test"]
    assert len(t["heads"]) == 2 and len(t["random_runs"]) == 2 and t["loss_second_copy"] > 0


def test_fastica_unmixes_two_sources():
    g = torch.Generator().manual_seed(0)
    N = 4000
    S = torch.stack([torch.sign(torch.randn(N, generator=g)) * torch.rand(N, generator=g), torch.rand(N, generator=g) * 2 - 1])
    A = torch.tensor([[1.0, 0.6], [0.4, 1.0]])
    X = A @ S; X = X - X.mean(1, keepdim=True)
    d, E = torch.linalg.eigh(X @ X.T / N)
    Z = (E / d.sqrt()).T @ X
    Y = fastica(Z.double()).float() @ Z
    C = torch.corrcoef(torch.cat([Y, S]))[:2, 2:].abs()
    assert float(C.max(1).values.min()) > 0.95                  # each recovered component matches one source


def test_ica_lens_shapes(model):
    texts = ["the cat sat on the mat and the dog sat on the log " * 3, "a b c d e f g a b c d e f g " * 3] * 4
    out = lens(model, 1, k=8, texts=texts, show=4)
    assert out["k"] == 8 and len(out["components"]) == 4
    assert set(out["concentration"]) == {"ica", "pca", "random"}
