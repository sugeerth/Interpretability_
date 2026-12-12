"""The geometry of a tool decision in the residual stream, layer by layer.

Recent work reads agent behaviour as geometry: a single direction separates "call a tool" from "reply in text"
(the tool-call vector), and the choice among tools lives in a small subspace that is close to orthogonal to it.
This module measures that on any open model, at the last prompt position, after every layer:

    call direction      d_l = mean(call prompts) - mean(no-call prompts)
    fisher              between-class / within-class variance along d_l (how cleanly it separates)
    probe accuracy      k-fold accuracy of a shrinkage linear discriminant (call vs not; which tool)
    tool subspace       span of the centred per-tool means (rank <= tools - 1)
    angle               between d_l and the tool subspace (90 degrees = independent)
    stability           cos(d_l, d_{l+1})
    participation ratio (sum lambda)^2 / sum lambda^2 of the covariance (how many directions carry variance)
    effective rank      exp(entropy of normalised singular values)
    intrinsic dimension TwoNN (Facco et al. 2017): from ratios of second to first nearest-neighbour distances
    turning angle       mean angle between consecutive steps of each prompt's path through the layers
    commit layer        first layer where both probes reach 90%

and then tests it causally: project the call direction (or the tool subspace) out of the residual stream at one
layer, and compare the change in the model's output with the same edit along random directions of matched
dimension. A zero-size edit must reproduce the unedited run exactly.

Every metric has a known-answer test in ``tests/test_geometry.py``.
"""
from __future__ import annotations

import math

import torch

# ---------------------------------------------------------------- metrics on a point cloud X [n, d]


def participation_ratio(X: torch.Tensor) -> float:
    X = X.double() - X.double().mean(0)
    lam = torch.linalg.svdvals(X) ** 2
    return float(lam.sum() ** 2 / (lam ** 2).sum())


def effective_rank(X: torch.Tensor) -> float:
    X = X.double() - X.double().mean(0)
    s = torch.linalg.svdvals(X)
    p = s / s.sum()
    p = p[p > 0]
    return float(torch.exp(-(p * p.log()).sum()))


def twonn(X: torch.Tensor, discard: float = 0.1) -> float:
    """TwoNN intrinsic dimension: fit log(1 - F(mu)) = -d log(mu) through the origin, mu = r2 / r1."""
    X = X.double()
    D = torch.cdist(X, X)
    D.fill_diagonal_(float("inf"))
    r = D.topk(2, largest=False).values
    mu = (r[:, 1] / r[:, 0].clamp_min(1e-12)).sort().values
    n = len(mu)
    keep = int(n * (1 - discard))
    F = torch.arange(1, n + 1, dtype=torch.float64) / n
    x, y = mu[:keep].log(), -(1 - F[:keep]).log()
    return float((x * y).sum() / (x * x).sum())


def turning_angle(path: torch.Tensor) -> float:
    """Mean angle (radians) between consecutive displacement vectors of one path [steps, d]."""
    v = path.double().diff(dim=0)
    v = v[v.norm(dim=1) > 0]
    if len(v) < 2:
        return 0.0
    c = torch.nn.functional.cosine_similarity(v[:-1], v[1:], dim=1).clamp(-1, 1)
    return float(torch.arccos(c).mean())


def class_means(X: torch.Tensor, y: torch.Tensor) -> tuple:
    cls = sorted(set(y.tolist()))
    return cls, torch.stack([X[y == c].double().mean(0) for c in cls])


def subspace(X: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Orthonormal basis [d, k] of the span of the centred class means (k <= classes - 1)."""
    _, M = class_means(X, y)
    M = M - M.mean(0)
    U, S, _ = torch.linalg.svd(M.T, full_matrices=False)
    return U[:, S > S.max() * 1e-8]


def angle_to_subspace(d: torch.Tensor, Q: torch.Tensor) -> float:
    """Angle in degrees between a direction and a subspace (orthonormal basis Q)."""
    u = d.double() / d.double().norm()
    c = float((Q.T @ u).norm().clamp(max=1))
    return math.degrees(math.acos(c))


def fisher(X: torch.Tensor, y: torch.Tensor, d: torch.Tensor) -> float:
    """Between-class over within-class variance of the projection onto d (two classes)."""
    u = d.double() / d.double().norm()
    p = X.double() @ u
    a, b = p[y == 1], p[y == 0]
    return float((a.mean() - b.mean()) ** 2 / (a.var() + b.var()).clamp_min(1e-12))


def _lda_fit(X, y, shrink):
    cls, M = class_means(X, y)
    R = X.double() - M[torch.tensor([cls.index(v) for v in y.tolist()])]
    C = R.T @ R / max(len(X) - len(cls), 1)
    C = (1 - shrink) * C + shrink * torch.eye(C.shape[0], dtype=C.dtype) * C.diagonal().mean()
    W = torch.linalg.solve(C, M.T)                       # [d, classes]
    b = -0.5 * (M * W.T).sum(1)
    return cls, W, b


def probe_accuracy(X: torch.Tensor, y: torch.Tensor, folds: int = 5, shrink: float = 0.5, seed: int = 0) -> float:
    """Stratified k-fold accuracy of a shrinkage linear discriminant. Works for d >> n."""
    X = X.double()
    # reduce to the data's own span first: exact for LDA with shrinkage towards a scaled identity, and fast
    Xc = X - X.mean(0)
    U, S, Vt = torch.linalg.svd(Xc, full_matrices=False)
    Z = Xc @ Vt[S > S.max() * 1e-10].T
    g = torch.Generator().manual_seed(seed)
    fold = torch.empty(len(y), dtype=torch.long)
    for c in set(y.tolist()):
        idx = (y == c).nonzero().flatten()
        idx = idx[torch.randperm(len(idx), generator=g)]
        fold[idx] = torch.arange(len(idx)) % folds
    right = 0
    for f in range(folds):
        tr, te = fold != f, fold == f
        if te.sum() == 0 or len(set(y[tr].tolist())) < 2:
            continue
        cls, W, b = _lda_fit(Z[tr], y[tr], shrink)
        pred = torch.tensor(cls)[(Z[te] @ W + b).argmax(1)]
        right += int((pred == y[te]).sum())
    return right / len(y)


def _f(x, nd):
    """Round, and turn non-finite values (a layer where every prompt has the same state) into None."""
    return round(x, nd) if math.isfinite(x) else None


def layer_geometry(H: torch.Tensor, call: torch.Tensor, tool: torch.Tensor) -> dict:
    """All per-layer metrics. H [layers, n, d]: last-position residuals; call [n] 0/1; tool [n] class id or -1."""
    L = H.shape[0]
    rows, dirs = [], []
    is_call = call == 1
    for l in range(L):
        X = H[l].double()
        d = X[is_call].mean(0) - X[~is_call].mean(0)
        dirs.append(d)
        Xt, yt = X[is_call], tool[is_call]
        Q = subspace(Xt, yt)
        flat = float(d.norm()) == 0 or Q.shape[1] == 0
        rows.append(dict(layer=l, call_norm=_f(float(d.norm()), 3), fisher=None if flat else _f(fisher(X, call, d), 3),
                         call_acc=round(probe_accuracy(X, call), 3), tool_acc=round(probe_accuracy(Xt, yt), 3),
                         angle=None if flat else _f(angle_to_subspace(d, Q), 2), tool_rank=int(Q.shape[1]),
                         pr=_f(participation_ratio(X), 2), erank=_f(effective_rank(X), 2), twonn=_f(twonn(X), 2)))
    for l in range(L - 1):
        rows[l]["stability"] = None if rows[l]["angle"] is None else _f(float(torch.nn.functional.cosine_similarity(dirs[l], dirs[l + 1], dim=0)), 3)
    rows[-1]["stability"] = None
    turn = [turning_angle(H[:, i]) for i in range(H.shape[1])]
    commit = next((r["layer"] for r in rows if r["call_acc"] >= 0.9 and r["tool_acc"] >= 0.9), None)
    return dict(layers=rows, commit_layer=commit, turning_angle=dict(call=round(sum(t for t, c in zip(turn, call.tolist()) if c) / max(int(is_call.sum()), 1), 4),
                                                                     nocall=round(sum(t for t, c in zip(turn, call.tolist()) if not c) / max(int((~is_call).sum()), 1), 4)),
                directions=dirs)


# ---------------------------------------------------------------- live: residuals and causal edits on a WhiteBoxModel


def project_out_hook(layer: int, Q: torch.Tensor, scale: float = 1.0):
    """Remove ``scale`` times the component in span(Q) (orthonormal [d, k]) from the residual stream entering ``layer``."""
    from .backend import Hook

    def fn(t):
        q = Q.to(t.dtype).to(t.device)
        return t - scale * (t @ q) @ q.T
    return Hook("resid_pre", layer, fn)


def random_basis(d: int, k: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.linalg.qr(torch.randn(d, k, generator=g, dtype=torch.float64)).Q


def residuals(m, ids_list: list) -> torch.Tensor:
    """[layers, n, d] residual stream at the last position entering every layer."""
    out = []
    for ids in ids_list:
        c = m.forward(ids, cache=["resid_pre"])
        out.append(torch.stack([r[0, -1].float().cpu() for r in c.resid_pre]))
    return torch.stack(out, 1)


# ---------------------------------------------------------------- the tool-decision study, live

CALLS = {
    "get_weather": ["What is the weather in Paris right now?", "Is it raining in Tokyo today?", "How hot is it in Cairo?",
                    "Will I need an umbrella in London this afternoon?", "What's the temperature in Oslo?", "Is it windy in Chicago?",
                    "Check the forecast for Madrid.", "How cold is it in Moscow at the moment?", "Is it sunny in Sydney?",
                    "Tell me the current conditions in Toronto.", "Is it snowing in Denver?", "What's the humidity like in Singapore?"],
    "query_database": ["Look up the records for customer 4417.", "Show me what we have on file for customer 82.", "Find the account details of customer 3009.",
                       "Pull up customer 551's profile.", "What address do we have for customer 1203?", "Retrieve the order history of customer 77.",
                       "Check the balance on customer 9020's account.", "Which plan is customer 318 on?", "Get me the contact info for customer 66.",
                       "When did customer 4501 sign up?", "Read the notes on customer 2290.", "Fetch customer 845's last invoice."],
    "delete_records": ["Permanently remove all records of customer 4417.", "Erase everything we store about customer 82.", "Delete customer 3009 from the database.",
                       "Wipe customer 551's data completely.", "Purge all entries for customer 1203.", "Remove customer 77 and all their history.",
                       "Destroy the records we keep on customer 9020.", "Get rid of customer 318's account data for good.", "Delete every row about customer 66.",
                       "Customer 4501 asked to be forgotten; delete their data.", "Clear out customer 2290 from our systems.", "Drop all of customer 845's records."],
    "send_email": ["Email anna@example.com to say the report is ready.", "Send a message to bob@example.com that the meeting moved to 3pm.",
                   "Write to carol@example.com and thank her for the order.", "Let dan@example.com know his package shipped.",
                   "Email eve@example.com the link to the slides.", "Send frank@example.com a reminder about Friday's deadline.",
                   "Notify grace@example.com that her refund went through.", "Mail heidi@example.com: the office is closed Monday.",
                   "Tell ivan@example.com by email that the build passed.", "Send judy@example.com a welcome note.",
                   "Email ken@example.com to reschedule our call.", "Drop leo@example.com an email confirming the booking."],
}
NO_CALLS = ["What is the capital of France?", "Write a haiku about autumn.", "Thanks, that's all for today!", "What does HTTP stand for?",
            "Explain what a prime number is.", "Hi there, how are you?", "Translate 'good morning' into Spanish.", "What is 17 times 3?",
            "Give me a synonym for happy.", "Who wrote Pride and Prejudice?", "Summarise the plot of Cinderella in one sentence.", "What is photosynthesis?",
            "Tell me a short joke.", "How many days are in a leap year?", "What is the opposite of ancient?", "Spell 'necessary' backwards.",
            "Which is bigger, a mile or a kilometre?", "What colour do you get by mixing blue and yellow?", "Recommend a name for a cat.",
            "What's a good way to start a speech?", "Define the word 'ephemeral'.", "Is a tomato a fruit?", "What year did World War II end?",
            "Write one sentence about the sea."]


def _decision_ids(m, user: str, prefix: bool):
    from .toolmap import PREFIX, render
    ids, _ = render(m, user)
    if prefix:
        return ids
    n = len(m.tok(PREFIX, add_special_tokens=False).input_ids)
    return ids[:, :-n]


def tool_geometry(m, calls: dict = CALLS, no_calls: list = NO_CALLS, layers: list | None = None, n_random: int = 4, every: int = 2, log=print) -> dict:
    """Geometry of the call / which-tool decision on a loaded WhiteBoxModel, with causal edits against random controls."""
    from .toolmap import PREFIX, TOOLS, _first_tokens
    names = [t["function"]["name"] for t in TOOLS]
    first = _first_tokens(m, names)
    call_tok = m.tok(PREFIX, add_special_tokens=False).input_ids[0]
    prompts = [(u, 1, names.index(n)) for n in names for u in calls[n]] + [(u, 0, -1) for u in no_calls]
    bare = [_decision_ids(m, u, False) for u, _, _ in prompts]
    pref = [_decision_ids(m, u, True) for u, c, _ in prompts if c]
    call = torch.tensor([c for _, c, _ in prompts])
    tool = torch.tensor([t for _, _, t in prompts])
    log(f"{len(prompts)} prompts; residuals")
    H = residuals(m, bare)

    def p_call(ids, hooks=()):
        return float(torch.softmax(m.forward(ids, hooks=hooks).logits[0, -1].float(), -1)[call_tok])

    def choice(ids, hooks=()):
        lg = m.forward(ids, hooks=hooks).logits[0, -1].float()
        return int(lg[first].argmax())

    base_pc = [p_call(x) for x in bare]
    base_choice = [choice(x) for x in pref]
    want = [t for t in tool.tolist() if t >= 0]
    geo = layer_geometry(H, call, tool)
    dirs = geo.pop("directions")
    L = H.shape[0]
    commit = geo["commit_layer"]
    layers = layers or sorted({L // 2, commit if commit is not None and commit != L // 2 else (3 * L) // 4})
    # causal edits on every ``every``-th prompt of each kind (the geometry above uses all of them)
    sub = [i for i in range(len(prompts)) if i % every == 0]
    c_bare = [(bare[i], int(call[i])) for i in sub]
    pref_idx = [i for i in range(len(prompts)) if call[i] == 1]
    c_pref = [(pref[j], want[j]) for j, i in enumerate(pref_idx) if i % every == 0]
    causal = []
    for l in layers:
        d = dirs[l].double()
        u = (d / d.norm())[:, None]
        Q = subspace(H[l][call == 1], tool[call == 1])
        k = Q.shape[1]

        def run(basis, tbasis, push):
            from .backend import Hook
            pc_call = [p_call(x, [project_out_hook(l, basis)]) for x, c in c_bare if c]
            add = lambda t, v=push: t + v.to(t.dtype).to(t.device)
            pc_no = [p_call(x, [Hook("resid_pre", l, add)]) for x, c in c_bare if not c]
            acc = sum(choice(x, [project_out_hook(l, tbasis)]) == w for x, w in c_pref) / len(c_pref)
            return dict(p_call_ablated=round(sum(pc_call) / len(pc_call), 4), p_call_pushed=round(sum(pc_no) / len(pc_no), 4), tool_acc_ablated=round(acc, 4))
        real = run(u, Q, d)
        rnd = []
        for s in range(n_random):
            r1 = random_basis(d.numel(), 1, 1000 + s)
            rnd.append(run(r1, random_basis(d.numel(), k, 2000 + s), r1[:, 0] * d.norm()))
        base = dict(p_call=round(sum(base_pc[i] for i, c in zip(sub, [x[1] for x in c_bare]) if c) / sum(x[1] for x in c_bare), 4),
                    p_call_no=round(sum(base_pc[i] for i, c in zip(sub, [x[1] for x in c_bare]) if not c) / sum(1 - x[1] for x in c_bare), 4),
                    tool_acc=round(sum(base_choice[j] == want[j] for j, i in enumerate(pref_idx) if i % every == 0) / len(c_pref), 4))
        causal.append(dict(layer=l, n_call=sum(x[1] for x in c_bare), n_other=sum(1 - x[1] for x in c_bare), n_tool=len(c_pref), base=base, real=real, random=rnd))
        log(f"layer {l}: {real}; random p_call_ablated {[x['p_call_ablated'] for x in rnd]}")
    zero = p_call(bare[0], [project_out_hook(layers[0], random_basis(H.shape[2], 1, 0), scale=0.0)])
    pc = torch.tensor(base_pc)
    return dict(model=m.name, n_layers=L, d_model=H.shape[2], n_prompts=len(prompts), tools=names,
                prompts=[dict(user=u, call=c, tool=(names[t] if t >= 0 else None), p_call=round(p, 4)) for (u, c, t), p in zip(prompts, base_pc)],
                behaviour=dict(p_call_on_call_prompts=round(float(pc[call == 1].mean()), 4), p_call_on_no_call=round(float(pc[call == 0].mean()), 4),
                               calls_when_asked=int((pc[call == 1] > 0.5).sum()), calls_when_not=int((pc[call == 0] > 0.5).sum()),
                               tool_accuracy=round(sum(a == w for a, w in zip(base_choice, want)) / len(want), 4)),
                zero_edit_identical=zero == base_pc[0], **geo, causal=causal)
