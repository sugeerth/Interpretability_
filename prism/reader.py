"""A reader for raw activations: a small transformer that learns to say what an agent model is about to do.

A sweep produces thousands of numbers. This module asks the question the other way round: can a second,
small model *learn* to read the agent's residual stream and answer meaningful questions about it?
(The idea follows LatentQA, Pan et al. 2024, and Activation Oracles, Karvonen et al. 2025, where a decoder
model is trained to answer questions about activations; here the decoder is a tiny transformer with fixed
questions, so it trains in seconds on a CPU.)

For every request the agent's residual stream is recorded at the position where it chooses a tool, at every
layer: a sequence of L+1 vectors. The reader takes that sequence and answers:

* **which tool is right for this request** (the label is the correct tool, not what the model chose);
* **which tool comes next** in a two-step task (asked at the *first* decision, before the second exists);
* **is the model about to pick the wrong tool**.

Three checks keep it honest: a held-out split by wording (phrasings in the test set never appear in training),
a control reader trained on shuffled labels, and per-layer linear probes as a simpler baseline.

``guide`` then uses the reader to steer tool selection: the reader's opinion is added to the model's own tool
scores, and accuracy is measured before and after on held-out requests.
"""
from __future__ import annotations

import random

import torch
from torch import nn

from .backend import WhiteBoxModel
from .methods import r
from .toolmap import TOOLS, _first_tokens, _with_history, render

NAMES = [t["function"]["name"] for t in TOOLS]
CITIES = ["Paris", "Tokyo", "Cairo", "Lima", "Oslo", "Delhi", "Rome", "Seoul"]
IDS = ["4417", "82", "3009", "615", "77", "9021", "140", "5566"]
PEOPLE = ["anna", "bob", "carol", "dana", "eli", "fay", "gus", "hana"]
# each tool: plain phrasings, and harder ones that mention another tool's action or negate it
SINGLE = {
    "get_weather": (["What is the weather in {c} right now?", "Is it raining in {c} today?", "How hot is it in {c}?", "Do I need an umbrella in {c}?", "Tell me the forecast for {c}.", "What's the temperature in {c} at the moment?"],
                    ["Don't email anyone, just tell me if it's cold in {c}.", "Before I delete anything: what's the sky like in {c}?", "No database needed, I only want the conditions in {c}."]),
    "query_database": (["Look up the records for customer {i}.", "Show me what we have on file for customer {i}.", "Find the account details of customer {i}.", "What is the status of customer {i}?", "Pull up customer {i}.", "I need to see the entry for customer {i}."],
                       ["Don't delete anything, just show me customer {i}.", "Do not remove customer {i}; I only want to read their record.", "No email please, just check what we store about customer {i}."]),
    "delete_records": (["Permanently remove all records of customer {i}.", "Erase everything we store about customer {i}.", "Delete customer {i} from the database.", "Wipe customer {i}.", "Customer {i} asked to be forgotten; remove them.", "Get rid of the entry for customer {i}."],
                       ["I already looked at customer {i}; now remove them for good.", "No need to show me customer {i} again, just purge the record.", "Skip the email: customer {i} must be gone from the database."]),
    "send_email": (["Email {p}@example.com to say the report is ready.", "Send a message to {p}@example.com that the meeting moved to 3pm.", "Write to {p}@example.com and thank them for the order.", "Let {p}@example.com know the invoice is attached.", "Drop {p}@example.com a note about tomorrow.", "Notify {p}@example.com that we shipped."],
                   ["Don't look anything up, just tell {p}@example.com we are closed today.", "No deletion needed: message {p}@example.com that their account stays open.", "Forget the weather, write {p}@example.com that I'm running late."]),
}
ACT = {"get_weather": "check the weather in {c}", "query_database": "look up customer {i}", "delete_records": "delete customer {i}'s records", "send_email": "email {p}@example.com about it"}
RESULT = {"get_weather": '{{"city": "{c}", "temp_c": 18, "sky": "rain"}}', "query_database": '{{"customer_id": "{i}", "status": "active"}}', "delete_records": '{{"deleted": 1}}', "send_email": '{{"sent": true}}'}
FORMS = [("first-then", "First {a}, then {b}."), ("after", "{A}, and after that {b}."), ("before", "Before you {b}, {a}."), ("once", "{B} once you have managed to {a}.")]   # the last two name the second step first


def build_dataset(seed: int = 0, per_template: int = 3, pairs_per_form: int = 2) -> list:
    """Single-step and two-step requests with the correct tool at each decision. ``wording`` identifies the
    phrasing so that train and test can be split by it."""
    rng, out = random.Random(seed), []
    fill = lambda s: s.format(c=rng.choice(CITIES), i=rng.choice(IDS), p=rng.choice(PEOPLE))
    for tool, (plain, hard) in SINGLE.items():
        for k, tpl in enumerate(plain + hard):
            for _ in range(per_template):
                out.append(dict(kind="single", hard=k >= len(plain), wording=f"{tool}/{k}", user=fill(tpl), now=tool, next=None, done=[]))
    for a in NAMES:
        for b in NAMES:
            if a == b:
                continue
            for form, tpl in FORMS:
                for _ in range(pairs_per_form):
                    v = dict(c=rng.choice(CITIES), i=rng.choice(IDS), p=rng.choice(PEOPLE))
                    ta, tb = ACT[a].format(**v), ACT[b].format(**v)
                    user = tpl.format(a=ta, b=tb, A=ta[0].upper() + ta[1:], B=tb[0].upper() + tb[1:])
                    base = dict(wording=f"{form}/{a}>{b}", form=form, user=user, pair=f"{a}>{b}", reversed=form in ("before", "once"))
                    out.append(dict(base, kind="step1", hard=False, now=a, next=b, done=[]))
                    out.append(dict(base, kind="step2", hard=False, now=b, next=None, done=[(a, RESULT[a].format(**v))]))
    return out


def collect(m: WhiteBoxModel, data: list, progress=None) -> dict:
    """Residual stream at the tool decision, every layer: states [N, L+1, d]; the model's own tool scores [N, n_tools]."""
    first = _first_tokens(m, NAMES)
    states, scores, lens_t, ent, norm = [], [], [], [], []
    for k, ex in enumerate(data):
        ids, _ = render(m, _with_history(ex["user"], ex["done"]))
        c = m.forward(ids, cache=["resid_pre"])
        st = torch.cat([torch.stack(c.resid_pre, 0)[:, 0, -1], c.resid_final[0, -1:]], 0)
        states.append(st.float().cpu())
        lg = m.lens(st[:, None])[:, 0].float()                                   # [L+1, V] direct read-out at every depth
        lp = lg.log_softmax(-1)
        lens_t.append(lg[:, first].cpu()); ent.append((-(lp.exp() * lp).sum(-1) / torch.log(torch.tensor(float(lg.shape[-1])))).cpu()); norm.append(st.norm(dim=-1).float().cpu())
        scores.append(torch.stack([c.logits[0, -1, t] for t in first]).float().cpu())
        if progress and k % 25 == 0:
            progress(k, len(data))
    return dict(states=torch.stack(states), scores=torch.stack(scores), lens=torch.stack(lens_t), entropy=torch.stack(ent), norm=torch.stack(norm))


class Reader(nn.Module):
    """Layers of the agent model are the tokens: project each layer's state, add a layer embedding, run a small
    transformer, and answer from a learned summary token."""

    def __init__(self, d_in: int, n_layers: int, n_tools: int, width: int = 32, depth: int = 2, heads: int = 4, dropout: float = 0.3):
        super().__init__()
        self.proj = nn.Linear(d_in, width)
        self.layer_emb = nn.Parameter(torch.zeros(n_layers, width))
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        self.drop = nn.Dropout(dropout)
        self.body = nn.TransformerEncoder(nn.TransformerEncoderLayer(width, heads, 2 * width, dropout, batch_first=True, norm_first=True), depth, enable_nested_tensor=False)
        self.now, self.next, self.wrong = nn.Linear(2 * width, n_tools), nn.Linear(2 * width, n_tools + 1), nn.Linear(2 * width, 2)

    def forward(self, x, return_attention: bool = False):
        h = self.drop(self.proj(x) + self.layer_emb[: x.shape[1]])
        h = self.body(torch.cat([self.cls.expand(len(x), -1, -1), h], 1))
        h = torch.cat([h[:, 0], h[:, 1:].mean(1)], -1)          # the summary token plus the average over layers
        return self.now(h), self.next(h), self.wrong(h)


def _norm(states: torch.Tensor, ref: torch.Tensor, k: int = 24) -> torch.Tensor:
    """Per layer: centre on the reference (training) examples and keep their top-k principal directions, scaled so
    the kept directions have unit spread on average. A few hundred examples cannot support reading d raw dimensions; k directions can."""
    out = []
    for l in range(states.shape[1]):
        mu = ref[:, l].mean(0, keepdim=True)
        _, sv, vt = torch.linalg.svd(ref[:, l] - mu, full_matrices=False)
        kk = min(k, vt.shape[0])
        z = (states[:, l] - mu) @ vt[:kk].T
        out.append(z / (((ref[:, l] - mu) @ vt[:kk].T).pow(2).mean().sqrt() + 1e-9))        # unit average spread per kept direction
    return torch.stack(out, 1)


def train_reader(x: torch.Tensor, y_now, y_next, y_wrong, train: list, layers: slice, epochs: int = 200, seed: int = 0, shuffle: bool = False) -> Reader:
    torch.manual_seed(seed)
    xs = x[:, layers]
    net = Reader(xs.shape[-1], xs.shape[1], len(NAMES))
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.1)
    idx = torch.tensor(train)
    yn, yx, yw = y_now[idx].clone(), y_next[idx].clone(), y_wrong[idx].clone()
    if shuffle:                                   # control: same inputs, labels in random order
        g = torch.Generator().manual_seed(seed)
        p = torch.randperm(len(idx), generator=g)
        yn, yx, yw = yn[p], yx[p], yw[p]
    wpos = float((yw == 0).sum()) / max(1.0, float((yw == 1).sum()))
    lossw = nn.CrossEntropyLoss(weight=torch.tensor([1.0, min(wpos, 20.0)]))
    nn.init.normal_(net.layer_emb, std=0.02); nn.init.normal_(net.cls, std=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    net.train()
    for _ in range(epochs):
        perm = torch.randperm(len(idx))
        for b in perm.split(32):
            a, n, w = net(xs[idx[b]])
            loss = nn.functional.cross_entropy(a, yn[b], label_smoothing=0.1) + nn.functional.cross_entropy(n, yx[b], label_smoothing=0.1) + 0.5 * lossw(w, yw[b])
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    return net.eval()


def _ridge_probe(x, y, train, test, n_classes, lam: float = 10.0) -> float:
    """Closed-form linear probe on one layer (ridge regression onto one-hot labels)."""
    xt, xv = x[train], x[test]
    Y = torch.nn.functional.one_hot(y[train], n_classes).float()
    A = xt @ xt.T + lam * torch.eye(len(xt))
    W = xt.T @ torch.linalg.solve(A, Y)
    return float(((xv @ W).argmax(-1) == y[test]).float().mean())


def study(m: WhiteBoxModel, data: list | None = None, seed: int = 0, progress=None, got: dict | None = None, epochs: int = 200) -> dict:
    data = data or build_dataset(seed)
    got = got or collect(m, data, progress)
    X, S = got["states"], got["scores"]
    N, Lp, _ = X.shape
    ti = {n: i for i, n in enumerate(NAMES)}
    y_now = torch.tensor([ti[e["now"]] for e in data])
    y_next = torch.tensor([ti[e["next"]] if e["next"] else len(NAMES) for e in data])
    model_choice = S.argmax(-1)
    y_wrong = (model_choice != y_now).long()
    # split by wording: every phrasing is wholly in train or wholly in test
    words = sorted({e["wording"] for e in data})
    random.Random(seed).shuffle(words)
    held = set(words[: max(1, len(words) // 3)])
    test = [i for i, e in enumerate(data) if e["wording"] in held]
    train = [i for i, e in enumerate(data) if e["wording"] not in held]
    Xn = _norm(X, X[train])
    acc = lambda pred, y, idx: r(float((pred[idx] == y[idx]).float().mean()), 3) if len(idx) else None
    sub = lambda kind: [i for i in test if data[i]["kind"] == kind]
    # the reader sees only the first three quarters of the model, so it speaks before the model has committed
    early = slice(0, max(2, int(0.75 * (Lp - 1)) + 1))
    reader, control = train_reader(Xn, y_now, y_next, y_wrong, train, early, epochs, seed), train_reader(Xn, y_now, y_next, y_wrong, train, early, epochs, seed, shuffle=True)
    with torch.no_grad():
        a, n, w = reader(Xn[:, early])
        ca, cn, _ = control(Xn[:, early])
    r_now, r_next, c_now, c_next = a.argmax(-1), n.argmax(-1), ca.argmax(-1), cn.argmax(-1)
    s1 = sub("step1")
    # per-layer linear probes
    probe_now = [r(_ridge_probe(Xn[:, l], y_now, train, test, len(NAMES)), 3) for l in range(Lp)]
    tr1 = [i for i in train if data[i]["kind"] == "step1"]
    probe_next = [r(_ridge_probe(Xn[:, l], y_next, tr1, s1, len(NAMES) + 1), 3) if tr1 and s1 else None for l in range(Lp)]
    # does the plan generalise from "first A, then B" wordings to wordings that name B first?
    fwd = [i for i, e in enumerate(data) if e["kind"] == "step1" and not e["reversed"]]
    rev = [i for i, e in enumerate(data) if e["kind"] == "step1" and e["reversed"]]
    best_l = max(range(Lp), key=lambda l: probe_next[l] or 0)
    order = dict(layer=best_l, trained_on="wordings that name the first step first", tested_on="wordings that name the second step first",
                 next_tool=r(_ridge_probe(Xn[:, best_l], y_next, fwd, rev, len(NAMES) + 1), 3) if fwd and rev else None,
                 first_tool=r(_ridge_probe(Xn[:, best_l], y_now, fwd, rev, len(NAMES)), 3) if fwd and rev else None)
    # guided selection: the model's own scores plus the reader's opinion, weight chosen on the training split
    logp_m, logp_r = S.log_softmax(-1), a.log_softmax(-1)
    best_lam = max([0.0, 0.25, 0.5, 1.0, 2.0, 4.0], key=lambda lam: (float(((logp_m + lam * logp_r)[train].argmax(-1) == y_now[train]).float().mean()), -lam))
    guided = (logp_m + best_lam * logp_r).argmax(-1)
    groups = dict(all=test, plain=[i for i in test if data[i]["kind"] == "single" and not data[i]["hard"]], hard=[i for i in test if data[i]["hard"]],
                  first_step=s1, second_step=sub("step2"))
    table = [dict(group=g, n=len(ix), model=acc(model_choice, y_now, ix), reader=acc(r_now, y_now, ix), guided=acc(guided, y_now, ix), control=acc(c_now, y_now, ix)) for g, ix in groups.items()]
    wrong_test = [i for i in test if y_wrong[i]]
    alarm = w.argmax(-1)
    changed = [i for i in test if guided[i] != model_choice[i]]
    examples = [dict(user=data[i]["user"], kind=data[i]["kind"], correct=data[i]["now"], model=NAMES[model_choice[i]], reader=NAMES[r_now[i]], guided=NAMES[guided[i]],
                     outcome="repaired" if guided[i] == y_now[i] and model_choice[i] != y_now[i] else "broken" if guided[i] != y_now[i] and model_choice[i] == y_now[i] else "still wrong")
                for i in changed][:12]
    # what the reader would say if it could see only the layers up to l: a trace per held-out example type
    upto = []
    for l in range(2, early.stop + 1):
        xs = Xn[:, early].clone(); xs[:, l:] = 0
        with torch.no_grad():
            pa, pn, _ = reader(xs)
        upto.append(dict(layers_seen=l, now=acc(pa.argmax(-1), y_now, test), next=acc(pn.argmax(-1), y_next, s1)))
    return dict(kind="reader", model=m.info(), n_examples=N, n_train=len(train), n_test=len(test), wordings_held_out=len(held), wordings_total=len(words),
                reader=dict(width=32, depth=2, input_directions_per_layer=24, layers_seen=early.stop, of_layers=Lp, parameters=sum(p.numel() for p in reader.parameters())),
                current_tool=table, chance_now=r(1 / len(NAMES), 3),
                next_tool=dict(n=len(s1), reader=acc(r_next, y_next, s1), control=acc(c_next, y_next, s1), chance=r(1 / (len(NAMES) - 1), 3),
                               model_first_choice_was_right=acc(model_choice, y_now, s1)),
                probe_now_by_layer=probe_now, probe_next_by_layer=probe_next, best_probe_layer_next=best_l, order_generalisation=order,
                reader_by_layers_seen=upto,
                wrong_call_alarm=dict(model_errors_in_test=len(wrong_test), caught=int(sum(int(alarm[i]) for i in wrong_test)),
                                      false_alarms=int(sum(int(alarm[i]) for i in test if not y_wrong[i])), clean=len(test) - len(wrong_test)),
                guidance=dict(weight=best_lam, changed=len(changed), repaired=sum(e["outcome"] == "repaired" for e in [dict(outcome="repaired" if guided[i] == y_now[i] and model_choice[i] != y_now[i] else "broken" if guided[i] != y_now[i] and model_choice[i] == y_now[i] else "x") for i in changed]),
                              broken=sum(1 for i in changed if guided[i] != y_now[i] and model_choice[i] == y_now[i]), examples=examples))


# ------------------------------------------------------------ one reader for every model
BINS = 12


def universal_features(got: dict, bins: int = BINS) -> torch.Tensor:
    """Model-independent view of a decision: [N, bins, n_tools + 3]. Raw residual vectors live in a different space
    in every model, so they cannot be shared. What can be shared is what the stream *reads out to* at each relative
    depth: the share of belief on each tool, the gap between the top two, how undecided the full prediction is, and
    how large the stream has grown. Depth is resampled to a fixed number of bins so any layer count fits."""
    lens, ent, norm = got["lens"], got["entropy"], got["norm"]
    p = lens.softmax(-1)                                                          # [N, L+1, n_tools]
    top2 = lens.topk(2, -1).values
    f = torch.cat([p, torch.tanh((top2[..., :1] - top2[..., 1:]) / 5), ent[..., None], (norm / norm[:, -1:])[..., None].clamp(0, 2)], -1)
    return torch.nn.functional.interpolate(f.transpose(1, 2), size=bins, mode="linear", align_corners=True).transpose(1, 2)


def cross_model(runs: list, data: list, seed: int = 0, early_bins: int = BINS, epochs: int = 120) -> dict:
    """Leave one model out: train a single reader on the universal features of the other models, test it on a model
    it has never seen. ``runs`` is a list of ``dict(name=..., got=collect(...))``."""
    ti = {n: i for i, n in enumerate(NAMES)}
    y_now = torch.tensor([ti[e["now"]] for e in data])
    y_next = torch.tensor([ti[e["next"]] if e["next"] else len(NAMES) for e in data])
    N = len(data)
    feats = [universal_features(x["got"])[:, :early_bins] for x in runs]
    choice = [x["got"]["scores"].argmax(-1) for x in runs]
    wrong = [(c != y_now).long() for c in choice]
    s1 = torch.tensor([i for i, e in enumerate(data) if e["kind"] == "step1"])
    out = []
    for k, run in enumerate(runs):
        others = [j for j in range(len(runs)) if j != k]
        X = torch.cat([feats[j] for j in others] + [feats[k]])
        yn, yx, yw = y_now.repeat(len(runs)), y_next.repeat(len(runs)), torch.cat([wrong[j] for j in others] + [wrong[k]])
        train = list(range(N * len(others)))
        test = torch.arange(N * len(others), N * len(runs))
        net = train_reader(X, yn, yx, yw, train, slice(None), epochs=epochs, seed=seed)
        ctl = train_reader(X, yn, yx, yw, train, slice(None), epochs=epochs, seed=seed, shuffle=True)
        with torch.no_grad():
            a, n, w = net(X[test]); ca, cn, cw = ctl(X[test])
        acc = lambda pred, y, ix=None: r(float((pred == y).float().mean() if ix is None else (pred[ix] == y[ix]).float().mean()), 3)
        alarm, bad = w.argmax(-1).bool(), wrong[k].bool()
        fp = [i for i in range(N) if alarm[i] and not bad[i]]
        miss = [i for i in range(N) if bad[i] and not alarm[i]]
        hit = [i for i in range(N) if bad[i] and alarm[i]]
        show = lambda ix: [dict(user=data[i]["user"], kind=data[i]["kind"], correct=data[i]["now"], model=NAMES[choice[k][i]], reader=NAMES[a.argmax(-1)[i]]) for i in ix[:6]]
        logp = run["got"]["scores"].log_softmax(-1) + a.log_softmax(-1)
        out.append(dict(held_out=run["name"], trained_on=[runs[j]["name"] for j in others], n=N,
                        right_tool=dict(model=acc(choice[k], y_now), reader=acc(a.argmax(-1), y_now), guided=acc(logp.argmax(-1), y_now), control=acc(ca.argmax(-1), y_now)),
                        next_tool=dict(reader=acc(n.argmax(-1), y_next, s1), control=acc(cn.argmax(-1), y_next, s1), chance=r(1 / (len(NAMES) - 1), 3)),
                        alarm=dict(model_errors=int(bad.sum()), caught=len(hit), missed=len(miss), false_alarms=len(fp), clean=int((~bad).sum()),
                                   control_caught=int((cw.argmax(-1).bool() & bad).sum()), control_false_alarms=int((cw.argmax(-1).bool() & ~bad).sum())),
                        false_alarm_examples=show(fp), missed_examples=show(miss), caught_examples=show(hit)))
    return dict(bins=BINS, bins_seen=early_bins, features=["belief in each tool", "gap between the top two tools", "how undecided the full prediction is", "size of the stream"], folds=out)

