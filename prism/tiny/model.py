"""A small GPT that reads characters. About 0.8M parameters: small enough to train on a laptop CPU in minutes, to
read head by head, and to run in a web page.

Same parts as any decoder-only transformer: token and position embeddings, pre-norm blocks of causal self-attention
and an MLP, a final norm, and an output head tied to the token embedding.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

CHARS = "\n" + "".join(chr(i) for i in range(32, 127))       # newline and printable ASCII
STOI = {c: i for i, c in enumerate(CHARS)}
PL = 256                                                    # every prompt is left-padded with newlines to this length,
                                                            # so the answer always starts at the same position


def encode(s):
    return [STOI.get(c, STOI["?"]) for c in s]


def pad_prompt(p):
    i = encode(p)[-PL:]
    return [0] * (PL - len(i)) + i                              # newline is id 0


def decode(ids):
    return "".join(CHARS[i] for i in ids)


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.up, self.down = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x, cache=None, head_mask=None, keep_attn=False):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(D, dim=2)
        q, k, v = (t.view(B, T, self.h, D // self.h).transpose(1, 2) for t in (q, k, v))
        if cache is not None:
            if cache.get("k") is not None:
                k = torch.cat([cache["k"], k], 2); v = torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
        S = k.shape[2]
        att = (q @ k.transpose(-2, -1)) / math.sqrt(D // self.h)
        mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(S - T)
        att = att.masked_fill(~mask, float("-inf")).softmax(-1)
        self.attn = att.detach() if keep_attn else None
        y = att @ v                                                # B, h, T, dh
        if head_mask is not None:
            y = y * head_mask.to(y.device).view(1, -1, 1, 1)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, D))
        return x + self.down(F.gelu(self.up(self.ln2(x))))


class TinyGPT(nn.Module):
    def __init__(self, n_layer=4, n_head=4, d=128, ctx=288, vocab=len(CHARS)):
        super().__init__()
        self.cfg = dict(n_layer=n_layer, n_head=n_head, d=d, ctx=ctx, vocab=vocab)
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, n_head) for _ in range(n_layer))
        self.ln = nn.LayerNorm(d)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, ids, caches=None, start=0, head_mask=None, keep_attn=False):
        T = ids.shape[1]
        x = self.tok(ids) + self.pos(torch.arange(start, start + T, device=ids.device))
        for i, b in enumerate(self.blocks):
            x = b(x, None if caches is None else caches[i], None if head_mask is None else head_mask[i], keep_attn)
        return self.ln(x) @ self.tok.weight.T

    @torch.no_grad()
    def generate(self, prompts, max_new=28, temperature=0.0, stop="\n", head_mask=None):
        """Answers for a batch of prompt strings: greedy at temperature 0, sampled otherwise. Runs in chunks of 256."""
        if len(prompts) > 256:
            return [t for i in range(0, len(prompts), 256)
                    for t in self.generate(prompts[i:i + 256], max_new, temperature, stop, head_mask)]
        dev = self.tok.weight.device
        x = torch.tensor([pad_prompt(p) for p in prompts], device=dev)
        L = PL
        caches = [dict() for _ in self.blocks]
        logits = self(x, caches, 0, head_mask)[:, -1]
        out = torch.zeros(len(prompts), 0, dtype=torch.long, device=dev)
        done = torch.zeros(len(prompts), dtype=torch.bool, device=dev)
        sid = STOI[stop]
        for t in range(max_new):
            if temperature > 0:
                nxt = torch.multinomial((logits / temperature).softmax(-1), 1)[:, 0]
            else:
                nxt = logits.argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, sid), nxt)
            out = torch.cat([out, nxt[:, None]], 1)
            done |= nxt == sid
            if done.all() or L + t + 1 >= self.cfg["ctx"]:
                break
            logits = self(nxt[:, None], caches, L + t, head_mask)[:, -1]
        texts = []
        for row in out.tolist():
            s = decode(row)
            texts.append(s.split(stop)[0] + stop if stop in s else s)
        return texts

    def n_params(self):
        return sum(p.numel() for p in self.parameters()) - self.pos.weight.numel()
