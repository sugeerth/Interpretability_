"""A tiny random GPT-2 with a character tokenizer, identical in every process (fixed seed); no network needed."""
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from ..backend import WhiteBoxModel


class CharTok:
    bos_token_id = 0

    def __call__(self, text, return_tensors=None, add_special_tokens=True):
        ids = [1 + (ord(c) % 60) for c in text]

        class R:
            pass
        r = R()
        r.input_ids = torch.tensor([ids]) if return_tensors == "pt" else ids
        return r

    def decode(self, ids, **kw):
        return "".join("<bos>" if i == 0 else chr(96 + (int(i) % 26)) for i in ids)


def tiny_model():
    torch.manual_seed(0)
    cfg = GPT2Config(vocab_size=64, n_positions=256, n_embd=32, n_layer=3, n_head=4, attn_implementation="eager")
    return WhiteBoxModel(GPT2LMHeadModel(cfg).eval(), CharTok(), name="prism:tiny")
