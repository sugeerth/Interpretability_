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
