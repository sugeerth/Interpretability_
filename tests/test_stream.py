"""The streamed executor must reproduce the library's own in-memory forward exactly, on each architecture family it
claims, from both checkpoint layouts (experts fused in one tensor, or one tensor per expert)."""
import json

import pytest
import torch

from prism.stream import StreamedModel

transformers = pytest.importorskip("transformers")
safetensors = pytest.importorskip("safetensors.torch")


def _toy(kind):
    from transformers import GptOssConfig, Qwen3Config, Qwen3MoeConfig
    if kind == "qwen3_moe":
        return Qwen3MoeConfig(vocab_size=97, hidden_size=48, intermediate_size=64, moe_intermediate_size=24, num_hidden_layers=3,
                              num_attention_heads=4, num_key_value_heads=2, head_dim=12, num_experts=8, num_experts_per_tok=2,
                              norm_topk_prob=True, max_position_embeddings=64, tie_word_embeddings=False)
    if kind == "gpt_oss":
        return GptOssConfig(vocab_size=97, hidden_size=48, intermediate_size=24, num_hidden_layers=2, num_attention_heads=4,
                            num_key_value_heads=2, head_dim=12, num_local_experts=8, num_experts_per_tok=2, sliding_window=4,
                            layer_types=["sliding_attention", "full_attention"], max_position_embeddings=64, tie_word_embeddings=False)
    return Qwen3Config(vocab_size=97, hidden_size=48, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4,
                       num_key_value_heads=2, head_dim=12, max_position_embeddings=64, tie_word_embeddings=False)


def _save(tmp, kind, per_expert):
    from transformers import AutoModelForCausalLM
    cfg = _toy(kind); cfg._attn_implementation = "eager"
    torch.manual_seed(0)
    m = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.2) if p.dim() > 1 else p.uniform_(0.5, 1.5)
    sd = {k: v.contiguous().clone() for k, v in m.state_dict().items()}
    if per_expert:
        for k in [k for k in sd if k.endswith("experts.gate_up_proj")]:
            g = sd.pop(k); d = sd.pop(k.replace("gate_up_proj", "down_proj")); I = g.shape[1] // 2
            for e in range(g.shape[0]):
                sd[k.replace("gate_up_proj", f"{e}.gate_proj.weight")] = g[e, :I].contiguous()
                sd[k.replace("gate_up_proj", f"{e}.up_proj.weight")] = g[e, I:].contiguous()
                sd[k.replace("gate_up_proj", f"{e}.down_proj.weight")] = d[e].contiguous()
    safetensors.save_file(sd, str(tmp / "model.safetensors"))
    cfg.save_pretrained(tmp)
    return m


@pytest.mark.parametrize("kind,per_expert", [("qwen3_moe", True), ("qwen3_moe", False), ("gpt_oss", False), ("qwen3", False)])
def test_streamed_matches_in_memory(tmp_path, kind, per_expert):
    ref = _save(tmp_path, kind, per_expert)
    ids = [5, 17, 3, 44, 9, 61, 2, 30]
    with torch.no_grad():
        want = ref(torch.tensor([ids])).logits[0, -1]
    sm = StreamedModel(str(tmp_path), say=lambda *_: None)
    sm.prepare(ids)
    rec = sm.last()
    assert (rec["logits"] - want).abs().max() < 1e-4
    a, b = int(want.argmax()), int(want.argsort()[-2])
    c = sm.credit(rec, a, b)
    assert abs(c["sum"] - c["gap"]) < 1e-3                                 # the split is exact
    if sm.is_moe:
        for L in range(sm.n_layers):                                        # experts add up to their layer's feed-forward
            assert abs(sum(v for k, v in c["experts"].items() if k.startswith(f"expert {L}.")) - c["parts"][f"mlp {L}"]) < 1e-3
    # switching off the last layer's feed-forward at the last position: only the final norm stands between it and the logits
    L = sm.n_layers - 1
    ko = sm.last([("mlp", L)])
    x = rec["resid"][L] - rec["mlp"][L]
    manual = sm.logits(sm.final_norm(x[None])[0])
    assert (ko["logits"] - manual).abs().max() < 1e-4
    if sm.is_moe:                                                           # switching off an expert removes exactly its write
        e = sm.last([("expert", L, int(rec["experts"][L][0]["expert"]))])
        x = rec["resid"][L] - rec["experts"][L][0]["vec"]
        assert (e["logits"] - sm.logits(sm.final_norm(x[None])[0])).abs().max() < 1e-4


def test_mxfp4_slice_equals_full():
    from transformers.integrations.mxfp4 import convert_moe_packed_tensors
    g = torch.Generator().manual_seed(0)
    blocks = torch.randint(0, 256, (4, 6, 3, 16), dtype=torch.uint8, generator=g)
    scales = torch.randint(120, 134, (4, 6, 3), dtype=torch.uint8, generator=g)
    full = convert_moe_packed_tensors(blocks, scales, dtype=torch.float32)
    for e in range(4):
        assert torch.equal(convert_moe_packed_tensors(blocks[e:e + 1], scales[e:e + 1], dtype=torch.float32)[0], full[e])


@pytest.mark.parametrize("kind,per_expert", [("qwen3_moe", True), ("gpt_oss", False), ("qwen3", False)])
def test_patched_matches_in_memory(tmp_path, kind, per_expert):
    """Replacing the residual stream entering layer L at position p with another prompt's must give the same logits as
    doing it inside the library's own full forward."""
    ref = _save(tmp_path, kind, per_expert)
    clean, donor = [5, 17, 3, 44, 9, 61, 2, 30], [5, 17, 3, 44, 70, 61, 2, 30]
    sm = StreamedModel(str(tmp_path), say=lambda *_: None)
    sm.prepare(donor); d = sm.state()
    sm.prepare(clean)
    with torch.no_grad():
        want_clean = ref(torch.tensor([clean])).logits[0, -1]
        hs = ref(torch.tensor([donor]), output_hidden_states=True).hidden_states     # hs[L] enters layer L
    assert (sm.clean_logits - want_clean).abs().max() < 1e-4
    assert (sm.patched({(1, 4): sm.resid_in(1, 4)}) - want_clean).abs().max() < 1e-4      # patching itself changes nothing
    for L, p in [(0, 4), (1, 4), (sm.n_layers - 1, 4), (1, 7), (min(2, sm.n_layers - 1), 5)]:   # hs[n_layers] is after the final norm
        v = sm.resid_in(L, p, d)
        assert (v - hs[L][0, p]).abs().max() < 1e-5
        def pre(m, args, kwargs, p=p, v=v):
            h = (args[0] if args else kwargs["hidden_states"]).clone(); h[0, p] = v
            return ((h,) + tuple(args[1:]), kwargs) if args else (args, dict(kwargs, hidden_states=h))
        if L == 0:
            e = ref.model.embed_tokens(torch.tensor([clean])).clone(); e[0, p] = v
            with torch.no_grad():
                want = ref(inputs_embeds=e).logits[0, -1]
        else:
            hk = ref.model.layers[L].register_forward_pre_hook(pre, with_kwargs=True)
            with torch.no_grad():
                want = ref(torch.tensor([clean])).logits[0, -1]
            hk.remove()
        assert (sm.patched({(L, p): v}) - want).abs().max() < 1e-4, (L, p)


@pytest.mark.parametrize("kind", ["qwen3_moe", "gpt_oss"])
def test_heads_split_and_switch_off(tmp_path, kind):
    """Head writes add up to the attention output (less its bias), and switching a head off in the last layer
    removes exactly its write before the feed-forward reacts."""
    _save(tmp_path, kind, False)
    sm = StreamedModel(str(tmp_path), say=lambda *_: None)
    sm.prepare([5, 17, 3, 44, 9, 61, 2, 30]); rec = sm.last()
    for L in range(sm.n_layers):
        o = sm.layer_cache[L].get("self_attn.o_proj.bias")
        tot = rec["heads"][L].sum(0) + (o.float() if o is not None else 0)
        assert (tot - rec["attn"][L]).abs().max() < 1e-4
    L = sm.n_layers - 1
    ko = sm.last([("head", L, 2)])
    assert (ko["attn"][L] - (rec["attn"][L] - rec["heads"][L][2])).abs().max() < 1e-4


@pytest.mark.parametrize("kind", ["qwen3_moe", "gpt_oss"])
def test_head_patch_and_attention_match_in_memory(tmp_path, kind):
    """Swapping one head's input to the output projection at the last position for a donor's equals doing the same
    inside the library's forward; the recorded attention row equals the library's own attention weights."""
    ref = _save(tmp_path, kind, False)
    clean, donor = [5, 17, 3, 44, 9, 61, 2, 30], [5, 17, 3, 44, 70, 61, 2, 30]
    sm = StreamedModel(str(tmp_path), say=lambda *_: None)
    sm.prepare(donor); rd = sm.clean_rec
    sm.prepare(clean); rc = sm.clean_rec
    H = sm.cfg.num_attention_heads; L, h = sm.n_layers - 1, 1
    hd = rd["head_in"][L].shape[-1] // H
    v = rd["head_in"][L][h * hd:(h + 1) * hd]
    got = sm.last([("headpatch", L, h, v)])["logits"]
    def pre(m, args):
        x = args[0].clone(); x[0, -1, h * hd:(h + 1) * hd] = v
        return (x,)
    hk = ref.model.layers[L].self_attn.o_proj.register_forward_pre_hook(pre)
    with torch.no_grad():
        want = ref(torch.tensor([clean])).logits[0, -1]
    hk.remove()
    assert (got - want).abs().max() < 1e-4
    with torch.no_grad():
        att = ref(torch.tensor([clean]), output_attentions=True).attentions
    for l in range(sm.n_layers):
        w = att[l][0, :, -1, :]
        if rc["attnw"][l].shape[-1] == w.shape[-1]:
            assert (rc["attnw"][l] - w).abs().max() < 1e-5
