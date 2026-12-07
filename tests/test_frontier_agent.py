"""The frontier investigator on a toy mixture-of-experts model: every switch-off it reports must equal a direct
re-run, the split it plans from must add up, and the same investigation must run on a real Cairn server."""
import socket
import threading
import time

import pytest
import torch

from prism.agent.frontier import Board, investigate, parse_parts
from prism.stream import StreamedModel
from test_stream import _save


def test_parse_parts():
    assert parse_parts("Test attn 3 + expert 12.40 and mlp 7, then attn 3") == [("attn", 3), ("expert", 12, 40), ("mlp", 7)]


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
