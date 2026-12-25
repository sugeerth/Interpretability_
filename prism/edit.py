"""Edit a model by its neuron activations, its head outputs, or its weights; re-run and compare.

One edit per string:

  act:neuron:L.I*s         scale neuron I of layer L (its post-nonlinearity activation, every position) by s
  act:neuron:L.I=v         set that activation to v
  act:head:L.H*s           scale head H's output (before the attention out-projection) by s
  act:attn:L*s             scale everything layer L's attention writes into the residual stream
  act:mlp:L*s              scale everything layer L's MLP (or expert layer) writes into the residual stream
  w:neuron_out:L.I*s       scale the neuron's output weights (what it writes). Same effect as act:neuron *s, exactly
  w:neuron_in:L.I*s        scale the neuron's input weights and bias (what it reads)
  w:head_out:L.H*s         scale the head's rows of the attention out-projection. Same as act:head *s, exactly
  w:neuron_out:L.I+TOK*a   add a x |row| along TOK's unembedding direction to what the neuron writes
  w:neuron_out:L.I-TOK     remove TOK's unembedding direction from what the neuron writes

TOK may be quoted: w:neuron_out:9.123+" Rome"*2. Activation edits are hooks. Weight edits change the parameters
in place inside ``weight_edits(...)`` and are undone on exit; ``save_edited`` writes the edited checkpoint.
Every result is a measurement: the model is run again with the edit.
"""
from __future__ import annotations

import contextlib
import re
from dataclasses import asdict, dataclass
from typing import Optional

import torch

from .backend import Hook, WhiteBoxModel, _first

UNITS = {"act": ("neuron", "head", "attn", "mlp"), "w": ("neuron_out", "neuron_in", "head_out")}


@dataclass
class Edit:
    mode: str                 # act | w
    unit: str                 # neuron | head | neuron_out | neuron_in | head_out
    layer: int
    index: int
    op: str = "scale"         # scale | set | add_token | remove_token
    value: float = 0.0
    token: Optional[str] = None

    def __str__(self):
        if self.unit in ("attn", "mlp"):
            return f"{self.mode}:{self.unit}:{self.layer}*{self.value:g}"
        tail = {"scale": f"*{self.value:g}", "set": f"={self.value:g}", "add_token": f"+{self.token!r}*{self.value:g}",
                "remove_token": f"-{self.token!r}"}[self.op]
        return f"{self.mode}:{self.unit}:{self.layer}.{self.index}{tail}"


def _unquote(s: str) -> str:
    return s[1:-1] if len(s) >= 2 and s[0] == s[-1] and s[0] in "'\"" else s


def parse(spec: str) -> Edit:
    try:
        mode, unit, rest = spec.split(":", 2)
    except ValueError:
        raise ValueError(f"edit {spec!r}: expected mode:unit:L.I<op>, e.g. act:neuron:5.12*0") from None
    if mode not in UNITS or unit not in UNITS[mode]:
        raise ValueError(f"edit {spec!r}: unit must be one of {', '.join(f'{k}:{u}' for k, v in UNITS.items() for u in v)}")
    if unit in ("attn", "mlp"):
        m = re.match(r"(\d+)([*].*)$", rest, re.S)
        if not m:
            raise ValueError(f"edit {spec!r}: whole layers take act:{unit}:L*s")
        return Edit(mode, unit, int(m[1]), 0, "scale", float(m[2][1:]))
    m = re.match(r"(\d+)\.(\d+)(.*)$", rest, re.S)
    if not m:
        raise ValueError(f"edit {spec!r}: expected L.I after the unit")
    layer, index, tail = int(m[1]), int(m[2]), m[3]
    if tail[:1] in "*=" and tail:
        op = "scale" if tail[0] == "*" else "set"
        if op == "set" and mode != "act":
            raise ValueError(f"edit {spec!r}: '=' sets an activation; weights take *s or +TOK / -TOK")
        return Edit(mode, unit, layer, index, op, float(tail[1:]))
    if tail[:1] in "+-" and tail:
        if unit != "neuron_out":
            raise ValueError(f"edit {spec!r}: token directions apply to w:neuron_out")
        body, value = tail[1:], 1.0
        mm = re.match(r"(.*)\*(-?[\d.]+(?:e-?\d+)?)$", body, re.S)
        if mm and tail[0] == "+":
            body, value = mm[1], float(mm[2])
        return Edit(mode, unit, layer, index, "add_token" if tail[0] == "+" else "remove_token", value, _unquote(body))
    raise ValueError(f"edit {spec!r}: expected *s, =v, +TOK[*a] or -TOK after L.I")


def _check(m: WhiteBoxModel, e: Edit):
    if not 0 <= e.layer < m.n_layers:
        raise ValueError(f"{e}: layer must be 0..{m.n_layers - 1}")
    n = 1 if e.unit in ("attn", "mlp") else m.n_heads if "head" in e.unit else m.d_mlp
    if not 0 <= e.index < n:
        raise ValueError(f"{e}: index must be 0..{n - 1}")
    if e.mode == "w" and (m.is_moe or getattr(m, "coarse_mlp", False) and "neuron" in e.unit or getattr(m, "coarse_attn", False) and "head" in e.unit):
        raise ValueError(f"{e}: weight edits need a dense layout with separate neurons and heads; use an act: edit")


def hooks(m: WhiteBoxModel, edits: list) -> list:
    """Hooks for the activation edits."""
    out, dh = [], m.d_z // m.n_heads if m.n_heads else 0
    for e in edits:
        if e.mode != "act":
            continue
        _check(m, e)
        if e.unit in ("attn", "mlp"):
            out.append(Hook(e.unit + "_out", e.layer, lambda t, e=e: t * e.value))
        elif e.unit == "neuron":
            def f(t, e=e):
                t = t.clone()
                t[..., e.index] = t[..., e.index] * e.value if e.op == "scale" else e.value
                return t
            out.append(Hook("neurons", e.layer, f))
        else:
            if e.op != "scale":
                raise ValueError(f"{e}: heads take *s")
            def g(t, e=e):
                t = t.clone()
                t[..., e.index * dh:(e.index + 1) * dh] *= e.value
                return t
            out.append(Hook("z", e.layer, g))
    return out


def _token_dir(m: WhiteBoxModel, tok: str) -> torch.Tensor:
    u = m.W_U()[m.token_id(tok)].detach().float()
    return u / u.norm()


@contextlib.contextmanager
def weight_edits(m: WhiteBoxModel, edits: list):
    """Apply the weight edits in place; restore the original weights on exit."""
    saved = []
    try:
        with torch.no_grad():
            for e in edits:
                if e.mode != "w":
                    continue
                _check(m, e)
                if e.unit == "neuron_out":
                    W = m.mlp_proj_matrix(e.layer)                     # [d_mlp, d], a view of the parameter
                    row = W[e.index]
                    saved.append((row, row.clone()))
                    if e.op == "scale":
                        row.mul_(e.value)
                    else:
                        u = _token_dir(m, e.token).to(row.dtype).to(row.device)
                        row.add_(e.value * row.norm() * u if e.op == "add_token" else -(row @ u) * u)
                elif e.unit == "neuron_in":
                    mod = _first(m._mlp(m.blocks[e.layer]), ["c_fc", "up_proj", "fc1", "dense_h_to_4h", "fc_in"])
                    W = m.mlp_in_matrix(e.layer)                        # [d, d_mlp]
                    if W is None or mod is None:
                        raise ValueError(f"{e}: input weights of this MLP layout are not recognised")
                    col = W[:, e.index]
                    saved.append((col, col.clone()))
                    col.mul_(e.value)
                    if getattr(mod, "bias", None) is not None:
                        b = mod.bias[e.index:e.index + 1]
                        saved.append((b, b.clone()))
                        b.mul_(e.value)
                else:
                    W, dh = m.attn_proj_matrix(e.layer), m.d_z // m.n_heads   # [H*d_head, d]
                    rows = W[e.index * dh:(e.index + 1) * dh]
                    saved.append((rows, rows.clone()))
                    rows.mul_(e.value)
        yield
    finally:
        with torch.no_grad():
            for view, orig in reversed(saved):
                view.copy_(orig)


def _greedy(m: WhiteBoxModel, ids: torch.Tensor, hk: list, n: int) -> str:
    out = ids
    with torch.no_grad():
        for _ in range(n):
            nxt = m.forward(out, hooks=hk).logits[0, -1].argmax()
            out = torch.cat([out, nxt.view(1, 1).to(out.device)], 1)
    return m.tok.decode(out[0, ids.shape[1]:].tolist())


def run(m: WhiteBoxModel, prompt: str, specs: list, target=None, contrast=None, k: int = 8, generate: int = 12) -> dict:
    """The prompt before and after the edits: top tokens, target probability, metric, KL, and a greedy continuation."""
    from . import methods as M
    edits = [parse(s) if isinstance(s, str) else s for s in specs]
    for e in edits:
        _check(m, e)
    task = M.make_task(m, prompt, target, contrast)
    hk = hooks(m, edits)

    def side(h, edited):
        with weight_edits(m, edits) if edited else contextlib.nullcontext():
            with torch.no_grad():
                logits = m.forward(task.ids, hooks=h).logits
            text = _greedy(m, task.ids, h, generate) if generate else ""
        p = logits[0, -1].float().softmax(-1)
        top = p.topk(k)
        return logits, p, dict(metric=M.r(float(task.metric(logits))), target_prob=M.r(float(p[task.target])), continuation=text,
                               top=[dict(token=m.tok.decode([int(i)]), prob=M.r(float(v))) for v, i in zip(top.values, top.indices)])

    _, pb, before = side([], False)
    _, pa, after = side(hk, True)
    kl = float((pb * (pb.clamp_min(1e-12).log() - pa.clamp_min(1e-12).log())).sum())
    return dict(model=m.name, prompt=prompt, edits=[str(e) for e in edits], edit_fields=[asdict(e) for e in edits],
                target=m.tok.decode([task.target]), contrast=None if task.contrast is None else m.tok.decode([task.contrast]),
                before=before, after=after, kl=M.r(kl), kind="measured")


def equivalence(m: WhiteBoxModel, prompt: str, layer: int, index: int, scale: float, unit: str = "neuron") -> float:
    """Largest logit difference between an activation edit and the matching weight edit (0 up to float error)."""
    ids = m.encode(prompt)
    act = Edit("act", unit, layer, index, "scale", scale)
    w = Edit("w", "neuron_out" if unit == "neuron" else "head_out", layer, index, "scale", scale)
    with torch.no_grad():
        a = m.forward(ids, hooks=hooks(m, [act])).logits
        with weight_edits(m, [w]):
            b = m.forward(ids).logits
    return float((a - b).abs().max())


def save_edited(m: WhiteBoxModel, specs: list, out_dir: str) -> list:
    """Write the edited model as a checkpoint. Activation scalings are written as the equivalent weight edits;
    an activation set to a value other than 0 has no weight form and is refused."""
    edits = []
    for e in (parse(s) if isinstance(s, str) else s for s in specs):
        if e.mode == "act":
            if e.op == "set" and e.value != 0:
                raise ValueError(f"{e}: setting an activation to a constant has no weight equivalent")
            e = Edit("w", "neuron_out" if e.unit == "neuron" else "head_out", e.layer, e.index, "scale", 0.0 if e.op == "set" else e.value)
        edits.append(e)
    with weight_edits(m, edits):
        m.model.save_pretrained(out_dir)
        m.tok.save_pretrained(out_dir) if hasattr(m.tok, "save_pretrained") else None
    return [str(e) for e in edits]
