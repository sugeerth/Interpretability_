"""Known-answer tests for prism.geometry: every metric on data whose answer is known by construction."""
import math

import torch

from prism import geometry as G


def _g(seed=0):
    return torch.Generator().manual_seed(seed)


def test_participation_ratio_and_effective_rank():
    iso = torch.randn(4000, 10, generator=_g(), dtype=torch.float64)
    assert abs(G.participation_ratio(iso) - 10) < 0.5
    assert abs(G.effective_rank(iso) - 10) < 0.3
    low = torch.randn(500, 3, generator=_g(1), dtype=torch.float64) @ torch.randn(3, 40, generator=_g(2), dtype=torch.float64)
    assert G.participation_ratio(low) <= 3 + 1e-6 and G.effective_rank(low) <= 3 + 1e-6
    R = torch.linalg.qr(torch.randn(10, 10, generator=_g(3), dtype=torch.float64)).Q
    assert abs(G.participation_ratio(iso @ R) - G.participation_ratio(iso)) < 1e-8
    assert abs(G.effective_rank(iso @ R) - G.effective_rank(iso)) < 1e-8


def test_twonn_recovers_dimension():
    plane = torch.rand(2000, 3, generator=_g(4), dtype=torch.float64) @ torch.randn(3, 50, generator=_g(5), dtype=torch.float64)
    assert abs(G.twonn(plane) - 3) < 0.4
    t = torch.rand(1500, generator=_g(6), dtype=torch.float64) * 2 * math.pi
    circle = torch.stack([t.cos(), t.sin()], 1) @ torch.randn(2, 30, generator=_g(7), dtype=torch.float64)
    assert abs(G.twonn(circle) - 1) < 0.25


def test_turning_angle():
    line = torch.arange(10, dtype=torch.float64)[:, None] * torch.randn(1, 8, generator=_g(8), dtype=torch.float64)
    assert G.turning_angle(line) < 1e-6
    n = 12
    t = torch.arange(n + 1, dtype=torch.float64) * 2 * math.pi / n
    circ = torch.stack([t.cos(), t.sin()], 1)
    assert abs(G.turning_angle(circ) - 2 * math.pi / n) < 1e-9


def test_planted_direction_and_orthogonal_subspace():
    d, n = 64, 1200
    u = torch.zeros(d, dtype=torch.float64); u[0] = 1
    X = torch.randn(n, d, generator=_g(9), dtype=torch.float64)
    call = (torch.arange(n) % 2).long()
    X[call == 1] += 3 * u
    tool = torch.full((n,), -1)
    idx = (call == 1).nonzero().flatten()
    tool[idx] = torch.arange(len(idx)) % 3
    for k in range(3):                                      # centred tool offsets on axes 1..3, orthogonal to u
        off = torch.zeros(d, dtype=torch.float64); off[1:4] = -4 / 3; off[1 + k] += 4
        X[tool == k] += off
    dirn = X[call == 1].mean(0) - X[call == 0].mean(0)
    assert float(dirn[0] / dirn.norm()) > 0.95
    Q = G.subspace(X[call == 1], tool[call == 1])
    assert Q.shape[1] == 2
    assert G.angle_to_subspace(u, Q) > 85
    assert G.angle_to_subspace(Q[:, 0], Q) < 1e-4
    assert G.probe_accuracy(X, call) > 0.9
    assert G.probe_accuracy(X[call == 1], tool[call == 1]) > 0.9
    assert G.fisher(X, call, dirn) > 1


def test_shuffled_labels_give_chance():
    X = torch.randn(300, 200, generator=_g(10), dtype=torch.float64)
    y = (torch.arange(300) % 2).long()
    assert 0.35 < G.probe_accuracy(X, y) < 0.65


def test_layer_geometry_and_zero_edit_identity():
    H = torch.randn(3, 60, 16, generator=_g(11), dtype=torch.float64)
    call = (torch.arange(60) % 2).long()
    tool = torch.where(call == 1, torch.arange(60) % 4 // 2 + (torch.arange(60) % 3), torch.tensor(-1))
    H[:, call == 1, 0] += 5
    out = G.layer_geometry(H, call, tool)
    assert len(out["layers"]) == 3 and out["layers"][0]["call_acc"] > 0.9 and out["layers"][-1]["stability"] is None
    Q = G.random_basis(16, 2, 0)
    assert torch.allclose(Q.T @ Q, torch.eye(2, dtype=torch.float64))
    t = torch.randn(1, 5, 16, generator=_g(12))
    assert torch.equal(G.project_out_hook(0, Q, scale=0.0).fn(t), t)
    p = G.project_out_hook(0, Q).fn(t.double())
    assert float((p @ Q).abs().max()) < 1e-10


def test_stored_geometry_bundle():
    import json
    from pathlib import Path
    b = json.loads((Path(__file__).resolve().parents[1] / "web/bundles/geometry_tools.json").read_text())
    for m in b["models"]:
        assert m["zero_edit_identical"] is True
        assert len(m["layers"]) == m["n_layers"] and m["n_prompts"] == len(m["prompts"]) == 72
        for r in m["layers"]:
            assert 0 <= r["call_acc"] <= 1 and 0 <= r["tool_acc"] <= 1
            assert r["angle"] is None or 0 <= r["angle"] <= 90
            assert r["pr"] is None or r["pr"] <= m["n_prompts"] - 1 + 1e-6
        pc = [p["p_call"] for p in m["prompts"] if p["call"]]
        assert abs(sum(pc) / len(pc) - m["behaviour"]["p_call_on_call_prompts"]) < 1e-3
