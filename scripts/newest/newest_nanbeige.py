"""Newest models, Dec 9 2026: Nanbeige4.3-3B runs its 22 layers twice. Does the second pass matter?

The repository ships its own modeling code; it was read as text and never run (trust_remote_code stays False).
Read that way, each layer is a standard Llama decoder layer and a loop is: all 22 layers, then the final norm.
The model runs two loops, feeding the normed output of loop 1 into loop 2; attention sees only states of its own loop.
So we rebuild it from transformers' built-in Llama classes and run the shared layers ourselves, loop by loop.

Running 1, 2 or 3 loops is an intervention on the computation; everything else is a readout of those runs:
- loss on 30 ordinary texts and accuracy on 30 one-word facts after each loop (measured);
- the logit lens at every one of the 66 virtual layers (approximate readout);
- how much each loop moves the state (exact, from the runs).
    python scripts/newest/newest_nanbeige.py   -> web/bundles/newest_nanbeige.json
"""
import json
import sys
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from prism.moe_deep import ROUTING_TEXTS  # noqa: E402
import ast  # noqa: E402
# the fact list from the earlier looped study, read without running that script
FACTS = ast.literal_eval(next(n.value for n in ast.parse((ROOT / "scripts/newest/newest_looped.py").read_text()).body
                              if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "FACTS"))

REPO = "Nanbeige/Nanbeige4.3-3B"
LOOPS = 3          # the model was trained for 2; the third is an extrapolation
torch.set_num_threads(4)


def build():
    path = Path(snapshot_download(REPO, allow_patterns=["*.safetensors", "*.json", "tokenizer.model"]))
    c = json.loads((path / "config.json").read_text())
    assert c["num_loops"] == 2 and not c["skip_loop_final_norm"] and not c["loop_loss_weights"] and c["rope_scaling"] is None
    cfg = LlamaConfig(vocab_size=c["vocab_size"], hidden_size=c["hidden_size"], intermediate_size=c["intermediate_size"],
                      num_hidden_layers=c["num_hidden_layers"], num_attention_heads=c["num_attention_heads"],
                      num_key_value_heads=c["num_key_value_heads"], head_dim=c["head_dim"], hidden_act=c["hidden_act"],
                      rms_norm_eps=c["rms_norm_eps"], rope_theta=c["rope_theta"], max_position_embeddings=4096,
                      attention_bias=c["attention_bias"], tie_word_embeddings=c["tie_word_embeddings"])
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        m = LlamaForCausalLM(cfg)
    sd = {}
    for f in sorted(path.glob("model-*.safetensors")):
        sd.update(load_file(f))
    missing, unexpected = m.load_state_dict(sd, strict=False, assign=True)
    assert not unexpected and all("rotary" in k for k in missing), (missing, unexpected)
    m.model.rotary_emb = type(m.model.rotary_emb)(cfg)            # rebuild the non-persistent buffers on CPU
    m = m.to(torch.bfloat16).eval()
    tok = AutoTokenizer.from_pretrained(path)
    return m, tok, c


@torch.no_grad()
def run(m, ids, loops=LOOPS):
    """Per loop: the normed loop output (what feeds the next loop) and the residual after every layer."""
    x = m.model.embed_tokens(ids)
    pos = torch.arange(ids.shape[1])[None]
    pe = m.model.rotary_emb(x, pos)
    out = []
    for _ in range(loops):
        states = []
        for layer in m.model.layers:
            o = layer(x, attention_mask=None, position_ids=pos, position_embeddings=pe)
            x = o[0] if isinstance(o, tuple) else o
            states.append(x)
        x = m.model.norm(x)
        out.append(dict(normed=x, states=states))
    return out


def logits(m, h):
    return m.lm_head(h).float()


def main():
    t0 = time.time()
    m, tok, c = build()
    L = c["num_hidden_layers"]
    enc = lambda s: tok(s, return_tensors="pt").input_ids
    # ---- ordinary text: next-token loss after each loop
    nll, n = torch.zeros(LOOPS), 0
    move = torch.zeros(LOOPS)          # relative change of the normed state across a loop, averaged over tokens
    for t in ROUTING_TEXTS:
        ids = enc(t)[:, :128]
        r = run(m, ids)
        tgt = ids[0, 1:]
        for k in range(LOOPS):
            lp = torch.log_softmax(logits(m, r[k]["normed"][0, :-1]), -1)
            nll[k] += -lp.gather(1, tgt[:, None]).sum()
        prev = m.model.norm(m.model.embed_tokens(ids)).float()
        for k in range(LOOPS):
            cur = r[k]["normed"].float()
            move[k] += ((cur - prev).norm(dim=-1) / prev.norm(dim=-1)).mean()
            prev = cur
        n += len(tgt)
    loss = (nll / n).tolist()
    move = (move / len(ROUTING_TEXTS)).tolist()
    # ---- facts: right answer on top after each loop; logit lens at every virtual layer
    right = [0] * LOOPS
    p_ans = [0.0] * LOOPS
    first_top = []
    per_fact = []
    for prompt, ans in FACTS:
        ids = enc(prompt)
        a = tok(ans, add_special_tokens=False).input_ids[0]
        r = run(m, ids)
        row = dict(prompt=prompt, answer=ans, top=[], p=[])
        for k in range(LOOPS):
            lg = logits(m, r[k]["normed"][0, -1])
            pr = torch.softmax(lg, -1)
            ok = int(lg.argmax()) == a
            right[k] += ok
            p_ans[k] += float(pr[a])
            row["top"].append(tok.decode([int(lg.argmax())]))
            row["p"].append(round(float(pr[a]), 4))
        lens = [int(logits(m, m.model.norm(s[0, -1])).argmax()) == a for k in range(2) for s in r[k]["states"]]
        first = next((i for i, v in enumerate(lens) if v), None)
        row["first_top1_virtual_layer"] = first
        first_top.append(first)
        per_fact.append(row)
    found = [f for f in first_top if f is not None]
    in_loop1 = sum(f < L for f in found)
    out = dict(kind="newest_nanbeige", date="2026-12-09", model=REPO, layers=L, loops_trained=c["num_loops"],
               config=dict(hidden=c["hidden_size"], heads=c["num_attention_heads"], kv_heads=c["num_key_value_heads"],
                           ffn=c["intermediate_size"], vocab=c["vocab_size"], rope_theta=c["rope_theta"],
                           max_positions=c["max_position_embeddings"], params=sum(p.numel() for p in m.parameters())),
               method="rebuilt from transformers' Llama classes (the repository's own code read, never run); loops run by hand",
               texts=len(ROUTING_TEXTS), text_tokens=n, facts=len(FACTS),
               loss_after_loop=[round(v, 4) for v in loss], facts_right_after_loop=right,
               mean_p_answer_after_loop=[round(v / len(FACTS), 4) for v in p_ans],
               state_move_per_loop=[round(v, 4) for v in move],
               lens=dict(found=len(found), first_top1_in_loop1=in_loop1, first_top1_in_loop2=len(found) - in_loop1,
                         median_first_virtual_layer=sorted(found)[len(found) // 2] if found else None),
               per_fact=per_fact, seconds=round(time.time() - t0))
    (ROOT / "web" / "bundles" / "newest_nanbeige.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "per_fact"}, indent=1))


if __name__ == "__main__":
    main()
