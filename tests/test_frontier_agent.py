"""The frontier investigator on a toy mixture-of-experts model: every switch-off it reports must equal a direct
re-run, the split it plans from must add up, and the same investigation must run on a real Cairn server."""
import re
import socket
import threading
import time

import pytest
import torch

from prism.agent.frontier import head_paths_text, trace_text, Board, investigate, parse_parts
from prism.stream import StreamedModel
from test_stream import _save


def test_parse_parts():
    assert parse_parts("Test attn 3 + expert 12.40 and mlp 7, then attn 3") == [("attn", 3), ("expert", 12, 40), ("mlp", 7)]
    # the OFF clause is authoritative; parts only mentioned in prose are not switched off (a real intent from a run)
    assert parse_parts("OFF: mlp 32; it carries +1.56, and its expert 32.125 alone is credited +1.47") == [("mlp", 32)]
    assert parse_parts("Switch off 'mlp 32' at the last position. Its expert 32.125 alone is credited +1.47") == [("mlp", 32)]
    assert parse_parts("Switch off 'attn 21'; the open intent covers attn 22, 24 and 26") == [("attn", 21)]
    assert parse_parts("OFF: attn 21 + expert 29.9; then compare with attn 22") == [("attn", 21), ("expert", 29, 9)]


def _model(tmp_path):
    _save(tmp_path, "qwen3_moe", True)
    return StreamedModel(str(tmp_path), say=lambda *_: None)


def test_investigation_in_memory(tmp_path):
    sm = _model(tmp_path)
    ids = [5, 17, 3, 44, 9, 61, 2, 30]
    r = investigate(sm, ids, budget=8, say=lambda *_: None)
    assert r["baseline"]["split_error"] < 1e-3
    assert 1 <= len(r["tests"]) <= 8
    for t in r["tests"]:                                   # each reported number is what a fresh switch-off gives
        parts = parse_parts(" ".join(t["parts"]))
        lg = sm.last(parts)["logits"]
        a, b = r["baseline"]["target_id"], r["baseline"]["contrast_id"]
        assert abs(float(lg[a] - lg[b]) - t["gap_after"]) < 1e-3
        assert abs(t["gap_after"] - t["gap_before"] - t["measured"]) < 1e-3
        if all(not n.startswith("attn") and int(re.findall(r"\d+", n)[0]) == sm.n_layers - 1 for n in t["parts"]):   # nothing downstream: only the norm acts
            assert abs(t["live_norm_only"] - t["measured"]) < 1e-3
    assert r["board"]["complete"] is not None
    assert all(f.get("label") for f in r["board"]["facts"][2:])


def _free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def test_investigation_on_cairn_server(tmp_path):
    pytest.importorskip("cairn")
    uvicorn = pytest.importorskip("uvicorn")
    from cairn.server import db
    db.configure(tmp_path / "cairn.db")
    from cairn.server.app import app
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    from prism.agent.frontier import GOAL, CairnBoard, origin_text
    (tmp_path / "m").mkdir()
    sm = _model(tmp_path / "m")
    board = CairnBoard(f"http://127.0.0.1:{port}", "toy", origin_text("toy", "ids", sm.n_layers, sm.is_moe), GOAL)
    r = investigate(sm, [5, 17, 3, 44, 9, 61, 2, 30], budget=5, board=board, say=lambda *_: None)
    st = board.state()
    concluded = [i for i in st["intents"] if i["to"] and i["to"] != "goal"]
    assert len(concluded) == 1 + len(r["tests"])          # the baseline plus one fact per switch-off, all on the server
    assert st["project"]["status"] != "active" or any(i["to"] == "goal" for i in st["intents"])
    server.should_exit = True


def test_stored_frontier_runs():
    """Every stored frontier run is internally consistent: the split adds up, each switch-off's change is its two gaps'
    difference, each verdict follows from the credited and measured changes, and the board holds one fact per test."""
    import glob
    import json
    from prism.agent.frontier import verdict
    runs = sorted(glob.glob("web/bundles/frontier_*.json"))
    if not runs:
        pytest.skip("no stored frontier run")
    for p in runs:
        r = json.load(open(p))
        b = r["baseline"]
        assert b["split_error"] < 0.05 * max(1.0, abs(b["gap"])), p      # bf16 run: the split holds to rounding
        assert r["tests"], p
        for t in r["tests"]:
            assert abs(t["gap_after"] - t["gap_before"] - t["measured"]) < 2e-3
            assert abs(t["gap_before"] - b["gap"]) < 1e-3
            assert t["verdict"] == verdict(t["predicted"], t["measured"], b["gap"])
            assert parse_parts(t["intent"]) == parse_parts(" + ".join(t["parts"]))      # what ran is what the intent said
        for t in r.get("traces", []):                        # the trace's summary follows from its own grid
            if "grid" not in t:
                continue
            L, city, last = t["layers"], t["grid"][0]["restored"], t["grid"][-1]["restored"]
            leaves = next((L[i] for i in range(len(L)) if all(v < 0.5 for v in city[i:])), None)
            arrives = next((L[i] for i in range(len(L)) if all(v >= 0.5 for v in last[i:])), None)
            assert (leaves, arrives) == (t["leaves_after"], t["arrives_by"])
            assert abs(t["metric_clean"] - t["metric_donor"]) > 0.5
        hp = r.get("head_paths")
        if hp and "tests" in hp:                                 # head paths: verdicts and text follow from the numbers
            span = hp["metric_clean"] - hp["metric_donor"]
            for t in hp["tests"]:
                assert t["verdict"] == verdict(-t["predicted"] * span, -t["measured"] * span, span)
            assert [f["text"] for f in r["board"]["facts"] if f["text"].startswith("[measured by intervention] Head paths")] == [head_paths_text(hp)]
        facts = [f for f in r["board"]["facts"] if f["id"] not in ("origin", "goal")]
        assert len([f for f in facts if "off at the answer position" in f["text"]]) == len(r["tests"])
        assert [f["text"] for f in facts if "Traced against" in f["text"]] == [trace_text(t) for t in r.get("traces", []) if "grid" in t]
        assert f"{sum(t['verdict'] == 'confirmed' for t in r['tests'])} confirmed" in r["summary"]


def test_trace_and_heads_in_memory(tmp_path):
    """A donor trace: each cell is the share of the way to the donor's answer that one patch moves the last position;
    entering layer 0 at the differing token is the donor's own token, and the head tests run off the trace."""
    sm = _model(tmp_path)
    clean, donor = [5, 17, 3, 44, 9, 61, 2, 30], [5, 17, 3, 44, 70, 61, 2, 30]
    r = investigate(sm, clean, budget=8, donor=donor, say=lambda *_: None)
    t = r["traces"][0]
    assert t["grid"][0]["pos"] == 4 and len(t["grid"]) == 4
    # recompute one cell by hand
    inst_state = sm.state()
    sm.prepare(donor); d = sm.state(); sm.use(inst_state)
    L, p = t["layers"][1], 5
    lg = sm.patched({(L, p): sm.resid_in(L, p, d)})
    a = r["baseline"]["target_id"]
    bd = int(d["clean_logits"].argmax())
    want = (t["metric_clean"] - float(lg[a] - lg[bd])) / (t["metric_clean"] - t["metric_donor"])
    assert abs(t["grid"][1]["restored"][1] - want) < 1e-3
    # patching every position from layer 0 is the donor run itself
    allp = {(0, q): sm.resid_in(0, q, d) for q in range(4, 8)}
    lg = sm.patched(allp)
    assert (lg - d["clean_logits"]).abs().max() < 1e-4
    assert any(x["parts"][0].startswith("head") for x in r["tests"])
    # the head-path test runs off the trace, and its measured share equals swapping that head's input by hand
    hp = r["head_paths"]
    assert [f["text"] for f in r["board"]["facts"] if f["text"].startswith("[measured by intervention] Head paths")] == [head_paths_text(hp)]
    t1 = next(x for x in hp["tests"] if len(x["heads"]) == 1)
    Lh, hh = map(int, t1["heads"][0].split()[1].split("."))
    sm.prepare(donor); rd = sm.clean_rec; sm.use(inst_state)
    H = sm.cfg.num_attention_heads; hd = rd["head_in"][Lh].shape[-1] // H
    lg = sm.last([("headpatch", Lh, hh, rd["head_in"][Lh][hh * hd:(hh + 1) * hd])])["logits"]
    assert abs((hp["metric_clean"] - float(lg[a] - lg[bd])) / (hp["metric_clean"] - hp["metric_donor"]) - t1["measured"]) < 1e-3
