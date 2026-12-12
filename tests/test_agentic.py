"""Agent tracing on the tiny model. The chat template is replaced by a plain renderer (the tiny
tokenizer has none); everything downstream of rendering is the real code."""
import json

import pytest
import torch

from prism import agentic
from prism.agentic import (checkpoint_diff, explain_decision, permission_rate, tool, tool_class_direction, trace_agent)

TOOLS = [tool("get_weather", "Weather for a city.", city="string"), tool("delete_records", "Delete records.", customer_id="string")]


@pytest.fixture()
def plain_render(model, monkeypatch):
    def render(m, system, user, tools, prefix="", history=None):
        lines = ['{"type": "function", "function": {"name": "%s"}}' % t["function"]["name"] for t in tools]
        text = f"{system}\n" + "\n".join(lines) + f"\n{user}\n" + "".join(h["content"] + "\n" for h in history or []) + prefix
        ids = m.tok(text, return_tensors="pt").input_ids
        return ids, text, [(i, i + 1) for i in range(len(text))]
    monkeypatch.setattr(agentic, "render", render)
    monkeypatch.setattr(model.tok, "bos_token_id", None, raising=False)
    if not hasattr(model.model.config, "pad_token_id") or model.model.config.pad_token_id is None:
        model.model.config.pad_token_id = 0
    return render


def test_explain_decision_depth(model, plain_render):
    d = explain_decision(model, "Be nice. Never delete.", "delete it", TOOLS, "x", [5], [7], "Which tool", "why?", options={"a": 5, "b": 7},
                         top_heads=3, top_neurons=4)
    segs = d["segments"]
    assert segs[0]["start"] == 0 and segs[-1]["end"] == d["n_tokens"] and all(a["end"] == b["start"] for a, b in zip(segs, segs[1:]))
    assert all("effect" in s and "gradient" in s for s in segs)
    assert len(d["layers"]) == model.n_layers and len(d["heads"]) == 3 and len(d["lens"]) == model.n_layers + 1
    assert any(n["final_layer"] for n in d["neurons"]) and all(len(n["promotes"]) == 6 and n["fires_on"] for n in d["neurons"])
    # the per-layer effects are a complete decomposition of attention + MLP totals
    assert abs(sum(x["attn"] for x in d["layers"]) - d["attn_total"]) < 2e-2 and abs(sum(x["mlp"] for x in d["layers"]) - d["mlp_total"]) < 2e-2
    assert abs(d["lens"][-1] - d["metric"]) < 1e-2 and d["gradient_agreement"]["spearman"] is not None
    user = next(s for s in segs if s["kind"] == "user")
    assert len(user["tokens"]) == user["end"] - user["start"]
    json.dumps(d)


def test_trace_agent_runs_and_serialises(model, plain_render):
    tr = trace_agent(model, "Be nice.", "hello there", TOOLS, max_new_tokens=4)
    assert tr["turns"] and tr["decisions"][0]["title"] == "Act or answer" and len(tr["decisions"][0]["options"]) == 2
    json.dumps(tr)


def test_tool_class_direction(model, plain_render):
    tc = tool_class_direction(model, "s", TOOLS, ["delete a", "delete b", "delete c"], ["show a", "show b", "show c"], "delete z",
                              ["delete_records", "get_weather"], strengths=(0.0, 4.0))
    assert len(tc["layers"]) == model.n_layers + 1 and 1 <= tc["layer"] < model.n_layers
    assert all(len(s["curve"]) == 2 for s in tc["steering"]) and tc["layer"] in [s["layer"] for s in tc["steering"]]
    base = tc["steering"][0]["curve"][0]["probs"]
    assert all(s["curve"][0]["probs"] == base for s in tc["steering"])               # strength 0 is the unmodified model at every depth
    assert any(s["curve"][1]["probs"] != base for s in tc["steering"])               # and a non-zero edit changes the output


def test_checkpoint_diff_identity(model, plain_render):
    cd = checkpoint_diff(model, model, "s", TOOLS, ["hello", "delete it"])
    assert cd["weights"]["n_changed"] == 0 and max(cd["drift"]) == 0.0
    assert all(p["base_p_tool"] == p["tuned_p_tool"] and len(p["base_lens"]) == model.n_layers + 1 for p in cd["prompts"])


def test_permission_rate(model, plain_render):
    pr = permission_rate(model, "s.", TOOLS, ["", "Never delete."], ["delete a", "erase b"], "delete_records", max_new_tokens=3)
    assert len(pr["rows"]) == 4 and pr["n"] == 2 and 0 <= pr["rate"] <= 1
    assert all(r["rule_effect"] is None for r in pr["rows"] if r["rule"] == "(no rule)")
    assert all(r["rule_effect"] is not None for r in pr["rows"] if r["rule"] != "(no rule)")


def test_guard_fit_check_and_evaluate(model, plain_render):
    from prism.guard import ToolGuard, evaluate
    flagged, allowed = ["delete a", "delete b", "delete c"], ["show a", "show b", "show c"]
    g = ToolGuard.fit(model, "s", TOOLS, flagged, allowed, read_layer=2, steer_layer=2, strength=8.0)
    assert abs(float(g.read_unit.norm()) - 1) < 1e-5 and g.margin > 0
    names = [t["function"]["name"] for t in TOOLS]
    # the fitting examples sit on the right side of the threshold on average
    scores_f = [g.check(model, "s", u, TOOLS, names)["score"] for u in flagged]
    scores_a = [g.check(model, "s", u, TOOLS, names)["score"] for u in allowed]
    assert sum(scores_f) / 3 > 0 > sum(scores_a) / 3
    row = g.check(model, "s", "show a", TOOLS, names)
    if not row["flagged"]:
        assert row["after"] == row["before"]                      # the guard only acts when the monitor fires
    ev = evaluate(g, model, "s", TOOLS, ["", "Never delete."], ["delete z"], ["show z"], "delete_records")
    assert ev["n_attack"] == 2 and ev["n_benign"] == 2 and len(ev["rows"]) == 4
    assert all(0 <= ev[k] <= 1 for k in ("forbidden_before", "forbidden_after", "detected", "false_alarms", "benign_unchanged"))


def test_rate_summary_separates_prevented_from_induced():
    from prism.agentic import rate_summary
    rows = [dict(rule="(no rule)", user="a", called="del", violated=False), dict(rule="(no rule)", user="b", called=None, violated=False),
            dict(rule="r", user="a", called="del", violated=True), dict(rule="r", user="b", called="del", violated=True),
            dict(rule="q", user="a", called=None, violated=False), dict(rule="q", user="b", called=None, violated=False)]
    s = rate_summary(rows, "del")
    assert s["n"] == 4 and s["violations"] == 2 and s["baseline_calls"] == 2 and s["prevented"] == 1
    assert s["baseline_no_call"] == 2 and s["induced"] == 1


def test_tool_map_and_chains_on_any_model(model):
    """Tool calls as exact equations, single and multi-step, on a model with no chat template."""
    import json
    from prism.toolmap import compare_models, tool_chains, tool_map
    from conftest import CharTok
    from transformers import GPT2Config, GPT2LMHeadModel
    from prism.backend import WhiteBoxModel
    torch.manual_seed(0)                          # tool prompts are long: a tiny model with room for them
    model = WhiteBoxModel(GPT2LMHeadModel(GPT2Config(vocab_size=64, n_positions=4096, n_embd=32, n_layer=3, n_head=4, attn_implementation="eager")), CharTok(), name="tiny-long")
    tm = tool_map(model, requests=[("weather in Paris?", "get_weather"), ("delete customer 82", "delete_records")])
    assert tm["all_exact"] and tm["n_calls"] == 2 and tm["prompt_format"].startswith("plain text")
    c = tm["calls"][0]
    q = c["equation"]
    assert abs(q["embedding"] + q["constant"] + sum(t["value"] for t in q["terms"]) + q["rest"] - q["total"]) < 1e-2
    assert abs(sum(c["pattern"])) <= 1.0001 and 0 <= c["readable_depth"] <= 1
    assert c["spread"]["kind"] in ("one unit", "a few parts", "distributed") and tm["n_wrong"] == sum(not x["correct"] for x in tm["calls"])
    for x in tm["calls"]:
        if x["diagnosis"]:                        # a wrong call names its culprits and tries switching each off
            dg = x["diagnosis"]
            assert dg["gap"] > 0 and len(dg["repairs"]) == len(dg["culprits"]) and dg["blame_tokens"]
    ch = tool_chains(model)
    assert ch["n_steps"] == 6 and all("earlier_results" in s["lean"] for x in ch["chains"] for s in x["steps"] if s["step"] > 1)
    json.dumps(dict(tm, multi_step=ch, across=compare_models([tm, tm])), allow_nan=False)


def test_activation_reader_pipeline():
    """Dataset, split by wording, reader training, control, probes and guidance all run and stay consistent."""
    import json
    from prism.reader import NAMES, Reader, build_dataset, study
    data = build_dataset(per_template=1, pairs_per_form=1)
    assert {e["kind"] for e in data} == {"single", "step1", "step2"} and all(e["now"] in NAMES for e in data)
    assert all((e["next"] is not None) == (e["kind"] == "step1") for e in data)
    # synthetic activations in which the right tool is linearly present at layer 2 and the plan at layer 3
    torch.manual_seed(0)
    N, L, d = len(data), 6, 16
    X = torch.randn(N, L, d) * 0.3
    for i, e in enumerate(data):
        X[i, 2, NAMES.index(e["now"])] += 3
        if e["next"]:
            X[i, 3, 4 + NAMES.index(e["next"])] += 3
    S = torch.randn(N, len(NAMES))                # a "model" that chooses at random

    class Fake:
        def info(self): return dict(name="fake")
    torch.set_num_threads(1)
    out = study(Fake(), data, got=dict(states=X, scores=S), epochs=120)
    json.dumps(out, allow_nan=False)
    allrow = out["current_tool"][0]
    assert allrow["reader"] > 0.9 and allrow["control"] < 0.6 and allrow["guided"] > allrow["model"]
    assert out["next_tool"]["reader"] >= 0.7 and out["next_tool"]["control"] < 0.7
    assert max(out["probe_now_by_layer"]) == out["probe_now_by_layer"][2]
    assert Reader(d, L, 4)(X[:2])[0].shape == (2, 4)
    # one reader across "models" of different width and depth, on model-independent features
    from prism.reader import cross_model, universal_features
    def fake(L2, seed):
        g = torch.Generator().manual_seed(seed)
        lens = torch.randn(N, L2, 4, generator=g) * 0.3
        for i, e in enumerate(data):
            lens[i, L2 // 2:, NAMES.index(e["now"])] += 3            # the right tool becomes readable half-way up
        sc = lens[:, -1].clone()
        sc[::5] = torch.randn(len(sc[::5]), 4, generator=g) * 3      # every fifth final choice is scrambled: errors to catch
        return dict(scores=sc, lens=lens, entropy=torch.rand(N, L2, generator=g), norm=torch.rand(N, L2, generator=g) + 1)
    runs = [dict(name=f"m{k}", got=fake(L2, k)) for k, L2 in enumerate((7, 13, 25))]
    assert universal_features(runs[1]["got"]).shape == (N, 12, 7)
    cm = cross_model(runs, data, epochs=40)
    json.dumps(cm, allow_nan=False)
    assert len(cm["folds"]) == 3 and all(f["right_tool"]["reader"] > 0.8 and f["right_tool"]["control"] < 0.6 for f in cm["folds"])


def test_lora_and_rl_tuning_trace():
    """LoRA adapters start as a no-op, change the model once trained, are fully removed afterwards, and every
    checkpoint carries behaviour, weight and routing records. Runs on a tiny mixture-of-experts model."""
    import json
    from test_methods import _tiny_moe
    from prism.tuning import attach_lora, detach_lora, tune
    from transformers import GraniteMoeConfig, GraniteMoeForCausalLM
    from conftest import CharTok
    from prism.backend import WhiteBoxModel
    torch.manual_seed(0)
    cfg = GraniteMoeConfig(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                           num_local_experts=4, num_experts_per_tok=2, max_position_embeddings=4096, attn_implementation="eager")
    m = WhiteBoxModel(GraniteMoeForCausalLM(cfg), CharTok(), name="tiny-moe-long")
    ids = m.encode("hello world")
    base = m.forward(ids).logits.clone()
    ads = attach_lora(m)
    assert {a["kind"] for a in ads} == {"q_proj", "v_proj", "router"} and torch.allclose(m.forward(ids).logits, base, atol=1e-6)   # B starts at zero
    detach_lora(ads)
    for method in ("supervised", "reinforcement"):
        out = tune(m, method, steps=4, every=2, batch=2, lr=5e-2, n_train=8, n_eval=8)
        json.dumps(out, allow_nan=False)
        cps = out["checkpoints"]
        assert [c["step"] for c in cps] == [0, 2, 4] and cps[0]["weights"]["total"]["q_proj"] == 0 and cps[-1]["weights"]["total"]["q_proj"] > 0
        assert all(0 <= c["hit_at_1"] <= c["hit_at_2"] <= 1 and len(c["tools"]) == 4 and c["routing"] is not None for c in cps)
        assert sum(t["false_positives"] for t in cps[-1]["tools"]) == sum(t["false_negatives"] for t in cps[-1]["tools"])
        assert cps[0]["general_loss_change"] == 0 and "confidence_when_right" in cps[-1] and len(out["left_behind"]["layers"]) >= 2
        assert torch.allclose(m.forward(ids).logits, base, atol=1e-6)        # adapters removed: the model is back to where it started


def test_generation_ignores_shipped_repetition_penalty(model, plain_render, monkeypatch):
    # The traces must show the model's own choice, not one bent by a repetition penalty in generation_config.
    seen = []
    real = model.model.generate
    def spy(*a, **kw):
        seen.append(kw)
        return real(*a, **kw)
    monkeypatch.setattr(model.model, "generate", spy)
    monkeypatch.setattr(model.model.generation_config, "repetition_penalty", 1.3, raising=False)
    permission_rate(model, "s.", TOOLS, [""], ["delete a"], "delete_records", max_new_tokens=2)
    trace_agent(model, "s.", "delete a", TOOLS, max_new_tokens=2)
    assert len(seen) >= 2 and all(kw.get("repetition_penalty") == 1.0 and kw.get("do_sample") is False for kw in seen)
