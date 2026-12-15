"""From raw weights to a prediction to an RL environment, on one model (web/bundles/journey.json).

1. Raw weights: the safetensors file is opened as bytes: its header, every tensor's offset, and the first bytes of one
   tensor decoded by hand (bf16 = the top 16 bits of a float32).
2. A forward pass written from those tensors alone (no transformers): RMSNorm, rotary positions, grouped-query
   attention, SwiGLU. Checked against transformers' own logits.
3. How the prediction forms: logit lens after every layer; the target logit split exactly into embedding + every
   attention and MLP output (final norm scale frozen); the biggest parts zeroed to test them (measured).
4. The same model as an agent: tool choice read layer by layer (from web/bundles/agent_map.json).
5. An RL environment: requests in, a tool out, reward 1 for the right tool. LoRA adapters trained with REINFORCE;
   held-out accuracy before and after; adapters removed from the most-changed layers to test where the gain sits.
6. Back to the weights: how much RL moved each matrix, relative to the raw weights of stage 1.

    python scripts/bundles/build_journey.py            # about 15 minutes on 4 CPU cores
"""
import json
import mmap
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NAME = "Qwen/Qwen2.5-0.5B-Instruct"
PROMPT, TARGET = "The Eiffel Tower is in the city of", " Paris"
r = lambda x, k=4: round(float(x), k)


def read_safetensors(path):
    f = open(path, "rb"); mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    n = struct.unpack("<Q", mm[:8])[0]
    head = json.loads(mm[8:8 + n]); meta = head.pop("__metadata__", {})
    base = 8 + n

    def tensor(name):
        h = head[name]; a, b = h["data_offsets"]
        raw = np.frombuffer(mm[base + a: base + b], dtype=np.uint16)
        assert h["dtype"] == "BF16"
        return torch.from_numpy((raw.astype(np.uint32) << 16).view(np.float32).reshape(h["shape"]).copy())
    return mm, n, head, meta, base, tensor


def main():
    t_start = time.time()
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(NAME, "model.safetensors"); cfg = json.load(open(hf_hub_download(NAME, "config.json")))
    mm, n_head, head, meta, base, T = read_safetensors(path)
    size = Path(path).stat().st_size
    out = dict(kind="journey", date=time.strftime("%Y-%m-%d"), model=NAME, prompt=PROMPT, target=TARGET)

    # 1. raw weights ------------------------------------------------------------------------------------------------
    L, D, H, KV = cfg["num_hidden_layers"], cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"]
    hd, eps, theta = D // H, cfg["rms_norm_eps"], cfg["rope_theta"]
    groups = {}
    for k, h in head.items():
        g = "embedding" if "embed" in k else "final norm" if k == "model.norm.weight" else ("attention" if "self_attn" in k else "MLP" if "mlp" in k else "layer norms")
        c = int(np.prod(h["shape"])); groups[g] = groups.get(g, 0) + c
    first = "model.layers.0.self_attn.q_proj.weight"; a0 = head[first]["data_offsets"][0]
    raw16 = mm[base + a0: base + a0 + 16]
    vals = [r(v, 6) for v in T(first).flatten()[:8].tolist()]
    kinds = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    W = {}
    norms = {k: [] for k in kinds}
    for l in range(L):
        for k in kinds:
            sub = "self_attn" if k in kinds[:4] else "mlp"
            w = T(f"model.layers.{l}.{sub}.{k}.weight"); W[(l, k)] = w
            norms[k].append(r(w.norm(), 3))
        for b in ("q_proj", "k_proj", "v_proj"):
            W[(l, b + ".bias")] = T(f"model.layers.{l}.self_attn.{b}.bias")
        W[(l, "ln1")] = T(f"model.layers.{l}.input_layernorm.weight"); W[(l, "ln2")] = T(f"model.layers.{l}.post_attention_layernorm.weight")
    E, NW = T("model.embed_tokens.weight"), T("model.norm.weight")
    sv = torch.linalg.svdvals(W[(L // 2, "q_proj")])
    out["raw"] = dict(file_bytes=size, header_bytes=n_head, n_tensors=len(head), dtype="bf16", tied_embeddings="lm_head.weight" not in head,
                      params=sum(groups.values()), groups={k: groups[k] for k in sorted(groups, key=lambda x: -groups[x])},
                      config=dict(layers=L, d_model=D, heads=H, kv_heads=KV, head_dim=hd, d_mlp=cfg["intermediate_size"], vocab=cfg["vocab_size"], rope_theta=theta, rms_eps=eps),
                      example=dict(tensor=first, shape=head[first]["shape"], offset=base + a0, bytes_hex=raw16.hex(" "), values=vals),
                      header_sample=[dict(name=k, dtype=head[k]["dtype"], shape=head[k]["shape"], offsets=head[k]["data_offsets"]) for k in list(head)[:6]],
                      frob_norm=norms, ln_gain_mean=dict(attn=[r(W[(l, "ln1")].mean(), 3) for l in range(L)], mlp=[r(W[(l, "ln2")].mean(), 3) for l in range(L)]),
                      q_mid_participation_ratio=r(sv.sum() ** 2 / sv.pow(2).sum(), 1), q_mid_dims=min(W[(L // 2, "q_proj")].shape),
                      embed_norm_mean=r(E.norm(dim=-1).mean(), 3))
    print("raw", out["raw"]["params"], round(time.time() - t_start), "s", flush=True)

    # 2. forward pass from the raw tensors --------------------------------------------------------------------------
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(NAME)
    ids = tok(PROMPT, return_tensors="pt").input_ids[0]
    tgt = tok(TARGET, add_special_tokens=False).input_ids[0]
    S = len(ids)
    inv = 1.0 / theta ** (torch.arange(0, hd, 2).float() / hd)
    ang = torch.outer(torch.arange(S).float(), inv); cos, sin = torch.cat([ang.cos()] * 2, -1), torch.cat([ang.sin()] * 2, -1)
    rot = lambda x: torch.cat([-x[..., hd // 2:], x[..., :hd // 2]], -1)
    rms = lambda x, w: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w

    def forward(zero=()):
        x = E[ids].clone(); parts = [("embedding", x.clone())]; states, attn_last = [], []
        mask = torch.full((S, S), float("-inf")).triu(1)
        for l in range(L):
            h = rms(x, W[(l, "ln1")])
            q = (h @ W[(l, "q_proj")].T + W[(l, "q_proj.bias")]).view(S, H, hd).transpose(0, 1)
            k = (h @ W[(l, "k_proj")].T + W[(l, "k_proj.bias")]).view(S, KV, hd).transpose(0, 1)
            v = (h @ W[(l, "v_proj")].T + W[(l, "v_proj.bias")]).view(S, KV, hd).transpose(0, 1)
            q, k = q * cos + rot(q) * sin, k * cos + rot(k) * sin
            k, v = k.repeat_interleave(H // KV, 0), v.repeat_interleave(H // KV, 0)
            p = ((q @ k.transpose(1, 2)) / hd ** 0.5 + mask).softmax(-1)
            attn_last.append(p[:, -1].mean(0))
            a = (p @ v).transpose(0, 1).reshape(S, D) @ W[(l, "o_proj")].T
            if ("attn", l) in zero:
                a = torch.zeros_like(a)
            x = x + a; parts.append((f"attn {l}", a))
            h = rms(x, W[(l, "ln2")])
            f = (torch.nn.functional.silu(h @ W[(l, "gate_proj")].T) * (h @ W[(l, "up_proj")].T)) @ W[(l, "down_proj")].T
            if ("mlp", l) in zero:
                f = torch.zeros_like(f)
            x = x + f; parts.append((f"mlp {l}", f)); states.append(x.clone())
        return rms(x, NW) @ E.T, x, parts, states, attn_last

    with torch.no_grad():
        t0 = time.time(); logits, xf, parts, states, attn_last = forward(); hand_s = time.time() - t0
        ref = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.float32)
        ref_logits = ref(ids[None]).logits[0]
        del ref
    lp = logits[-1].log_softmax(-1); top = lp.topk(5)
    out["forward"] = dict(tokens=[tok.decode([int(t)]) for t in ids], max_abs_diff=r((logits - ref_logits).abs().max(), 6),
                          same_top5=top.indices.tolist() == ref_logits[-1].topk(5).indices.tolist(), seconds=r(hand_s, 2),
                          top5=[dict(token=tok.decode([int(i)]), p=r(v.exp(), 4)) for v, i in zip(top.values, top.indices)],
                          steps=["token ids → rows of the embedding matrix", "per layer: RMSNorm → q, k, v (+bias) → rotary positions → 14 query heads share 2 key/value heads → softmax(qk/√64) → o_proj → add",
                                 "per layer: RMSNorm → SwiGLU: down(silu(gate·x) × up·x) → add", "final RMSNorm → × embedding matrix (tied) → logits"])
    print("forward diff", out["forward"]["max_abs_diff"], out["forward"]["top5"][0], flush=True)

    # 3. how the prediction forms -----------------------------------------------------------------------------------
    with torch.no_grad():
        lens = []
        for l, s in enumerate(states):
            q_ = (rms(s[-1], NW) @ E.T).log_softmax(-1)
            lens.append(dict(layer=l, top=tok.decode([int(q_.argmax())]), p_target=r(q_[tgt].exp(), 4), rank=int((q_ > q_[tgt]).sum())))
        scale = torch.rsqrt(xf[-1].pow(2).mean() + eps)
        u = NW * E[tgt] * scale
        contrib = [(nm, float(c[-1] @ u)) for nm, c in parts]
        total = sum(v for _, v in contrib)
        tested = []
        order = sorted([c for c in contrib if c[0] != "embedding"], key=lambda c: -c[1])
        p0 = float(lp[tgt].exp())
        for nm, v in order[:4] + order[-2:]:
            kind, l = nm.split(); lg, *_ = forward(zero={(kind, int(l))})
            q_ = lg[-1].log_softmax(-1)
            tested.append(dict(part=nm, credited=r(v, 3), p_after=r(q_[tgt].exp(), 4), p_before=r(p0, 4), top_after=tok.decode([int(q_.argmax())])))
        best_attn = max(range(L), key=lambda l: dict(contrib)[f"attn {l}"])
        al = attn_last[best_attn]
    out["prediction"] = dict(lens=lens, contributions=[dict(part=nm, value=r(v, 3)) for nm, v in contrib], logit=r(logits[-1, tgt], 3),
                             sum_of_parts=r(total, 3), tested=tested, best_attn_layer=best_attn,
                             best_attn_reads=sorted([dict(token=tok.decode([int(ids[i])]), weight=r(al[i], 3)) for i in range(S)], key=lambda d: -d["weight"])[:4],
                             first_top_layer=next((d["layer"] for d in lens if all(e["rank"] == 0 for e in lens[d["layer"]:])), None))
    print("prediction tested", tested[:2], flush=True)

    # 4. as an agent (stored run) -----------------------------------------------------------------------------------
    am = json.loads((ROOT / "web/bundles/agent_map.json").read_text())
    mrow = next(x for x in am["models"] if x["model"] == NAME)
    run = next(x for x in mrow["runs"] if x["id"] == "lookup-email")
    st = next(s for s in run["steps"] if s.get("kind") == "call")
    ti = am["tools"].index(st["tool"])
    out["agent"] = dict(task=run["title"], user=run["user"], tool=st["tool"], args=st.get("args"), lead_layer=st["lead_layer"], margin=st["margin"],
                        share_by_layer=[r(s_[ti], 3) for s_ in st["shares"]], tools=am["tools"],
                        why=sorted([dict(part=w["unit"], text=w["text"], effect=w["effect"]) for w in st["why"]], key=lambda d: -abs(d["effect"]))[:4],
                        argument=(st.get("arguments") or [{}])[0], acted=run["acted"], called=run["called"], expected=run["expected"])

    # 5. RL environment ---------------------------------------------------------------------------------------------
    from prism.backend import WhiteBoxModel
    from prism.tuning import detach_lora, evaluate, tune
    m = WhiteBoxModel.load(NAME, device="cpu")
    t0 = time.time()
    res = tune(m, "reinforcement", steps=40, every=10, batch=4, lr=1e-3, say=lambda s: print(s, round(time.time() - t0), "s", flush=True), keep=True)
    ads, (test, ids_te, first_tok) = res.pop("_adapters"), res.pop("_eval")
    upd = res["checkpoints"][-1]["weights"]["relative_update"]
    per_layer = [sum(upd[k][l] for k in upd) for l in range(L)]
    topL = sorted(range(L), key=lambda l: -per_layer[l])[:6]
    botL = sorted(range(L), key=lambda l: per_layer[l])[:6]

    def acc_without(layers):
        saved = []
        for a in ads:
            if a["layer"] in layers:
                saved.append((a, a["adapter"].B.data.clone())); a["adapter"].B.data.zero_()
        with torch.no_grad():
            acc = evaluate(m, test, ids_te, first_tok, routes=False)["accuracy"]
        for a, b in saved:
            a["adapter"].B.data.copy_(b)
        return acc
    ablate = dict(top_layers=topL, bottom_layers=botL, acc_full=res["checkpoints"][-1]["accuracy"], acc_base=res["checkpoints"][0]["accuracy"],
                  acc_without_top=acc_without(set(topL)), acc_without_bottom=acc_without(set(botL)), acc_without_all=acc_without(set(range(L))))
    detach_lora(ads)
    ck = res["checkpoints"]
    out["rl"] = dict(method="REINFORCE with a running-mean baseline", reward="1 if the sampled tool is the right one, else 0", steps=res["steps"], batch=res["batch"], lr=res["lr"],
                     rank=res["rank"], trainable_parameters=res["trainable_parameters"], n_train=res["n_train"], n_eval=res["n_eval"], tools=["get_weather", "query_database", "delete_records", "send_email"] if False else None,
                     reward_curve=[x["reward"] for x in res["log"]], checkpoints=[dict(step=c["step"], accuracy=c["accuracy"], hit_at_2=c["hit_at_2"], general_loss_change=c["general_loss_change"],
                                                                                        fixed=c["fixed"], broken=c["broken"], groups=c["groups"]) for c in ck],
                     examples=[f for f in ck[-1]["flips"] if f["outcome"] in ("fixed", "broken")][:6], ablate=ablate, left_behind=res["left_behind"]["layers"][:2])
    from prism.reader import NAMES
    out["rl"]["tools"] = NAMES

    # 6. back to the weights ----------------------------------------------------------------------------------------
    out["weights_after"] = dict(relative_update=upd, effective_rank=ck[-1]["weights"]["effective_rank"], per_layer=[r(v, 5) for v in per_layer],
                                mean_relative=r(sum(per_layer) / (2 * L), 5))
    out["seconds"] = round(time.time() - t_start)
    (ROOT / "web/bundles/journey.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    print("done", out["seconds"], "s", ablate, flush=True)


if __name__ == "__main__":
    main()
