"""Train, reinforce, retrain and evaluate the tiny inbox agent.

    supervised(model, pairs)        imitate demonstrations (next-character loss on the answer, plus a small weight
                                    on predicting the email's own text, which teaches it to read)
    reinforce(model, emails)        GRPO: sample a group of answers per prompt, score each with the world's grader,
                                    push up answers that beat their group's average; a KL term keeps the policy near
                                    where it started
    evaluate(model, emails)         run the whole agent: the lead picks subagents, each called subagent writes its
                                    action, the world grades the final state
"""
import random
import time

import torch
import torch.nn.functional as F

from . import world as W
from .model import PL, TinyGPT, encode, pad_prompt

MAX_NEW = 28
SEQ = PL + MAX_NEW


def pairs(emails, labels="teacher"):
    """(prompt, answer) training pairs: one for the lead, one per subagent the labels call."""
    out = []
    for e in emails:
        subs = e["teacher_subs"] if labels == "teacher" else e["subs"]
        acts = e["teacher"] if labels == "teacher" else e["truth"]
        out.append((W.lead_prompt(e), W.lead_answer(subs)))
        for s in subs:
            if acts.get(s):
                out.append((W.sub_prompt(e, s), W.sub_answer(acts[s])))
    return out


def _batch(batch, lm=0.0):
    """Token ids and a per-position loss weight: 1 on answer characters, `lm` on the email's own characters."""
    x = torch.zeros(len(batch), SEQ, dtype=torch.long)
    m = torch.zeros(len(batch), SEQ - 1)
    for i, (p, a) in enumerate(batch):
        ids = pad_prompt(p) + encode(a)[:MAX_NEW]
        x[i, :len(ids)] = torch.tensor(ids)
        if lm:
            m[i, PL - min(len(p), PL):PL - 1] = lm
        m[i, PL - 1:len(ids) - 1] = 1
    c = PL - max(min(len(encode(p)), PL) for p, _ in batch)       # columns that are padding in every row
    return x[:, c:], m[:, c:], c


def answer_logprobs(model, x, m, start=0):
    dev = model.tok.weight.device
    x, m = x.to(dev), m.to(dev)
    logits = model(x[:, :-1], start=start)
    lp = torch.log_softmax(logits.float(), -1).gather(-1, x[:, 1:, None])[..., 0]
    return lp * m


@torch.no_grad()
def answer_prob(model, items):
    """Probability the model gives to an exact answer string: [(prompt, answer)] -> [p]."""
    x, m, c = _batch(items)
    return answer_logprobs(model, x, m, c).sum(1).exp().tolist()


def supervised(model, data, steps=2000, bs=48, lr=2e-3, seed=0, log=None, every=200, evalfn=None, lm=0.0):
    rng = random.Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    curve = []
    model.train()
    for step in range(1, steps + 1):
        x, m, c = _batch(rng.sample(data, bs), lm)
        loss = -(answer_logprobs(model, x, m, c).sum() / m.sum().to(model.tok.weight.device))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % every == 0 or step == steps:
            row = dict(step=step, loss=round(loss.item(), 4))
            if evalfn:
                model.eval(); row.update(evalfn(model)); model.train()
            curve.append(row)
            if log:
                log(row)
    model.eval()
    return curve


def run_agent(model, emails, temperature=0.0, head_mask=None, pool=W.SUBAGENTS_V2):
    """The full agent: lead call, then one call per subagent the lead named (all batched)."""
    leads = model.generate([W.lead_prompt(e) for e in emails], MAX_NEW, temperature, head_mask=head_mask)
    called = [W.parse_lead(t, pool) for t in leads]
    jobs = [(i, s) for i, c in enumerate(called) for s in dict.fromkeys(c)]
    acts = [dict() for _ in emails]
    for k in range(0, len(jobs), 256):
        chunk = jobs[k:k + 256]
        outs = model.generate([W.sub_prompt(emails[i], s) for i, s in chunk], MAX_NEW, temperature, head_mask=head_mask)
        for (i, s), o in zip(chunk, outs):
            acts[i][s] = o.strip()
    return leads, called, acts


def evaluate(model, emails, head_mask=None, pool=W.SUBAGENTS_V2, detail=False):
    leads, called, acts = run_agent(model, emails, head_mask=head_mask, pool=pool)
    ep = [W.grade_episode(e, c, a) for e, c, a in zip(emails, called, acts)]
    lead_ok = [W.grade_lead(c, e) for e, c in zip(emails, called)]
    # subagent quality on its own: run every subagent the email truly needs, whatever the lead said
    jobs = [(i, s) for i, e in enumerate(emails) for s in e["subs"]]
    outs = model.generate([W.sub_prompt(emails[i], s) for i, s in jobs], MAX_NEW, head_mask=head_mask) if jobs else []
    by_sub, by_hard = {}, {}
    for (i, s), o in zip(jobs, outs):
        by_sub.setdefault(s, []).append(W.grade_action(s, o.strip(), emails[i]["truth"][s]) == 1.0)
    for e, r in zip(emails, ep):
        by_hard.setdefault(e["hard"] or "plain", []).append(r)
    mean = lambda v: round(sum(v) / max(1, len(v)), 4)
    res = dict(episode=mean(ep), lead=mean(lead_ok), actions={k: mean(v) for k, v in sorted(by_sub.items())},
               by_kind={k: mean(v) for k, v in sorted(by_hard.items())}, n=len(emails))
    if detail:
        res["rows"] = [dict(lead=l.strip(), called=c, actions=a, ok=r) for l, c, a, r in zip(leads, called, acts, ep)]
    return res


def reinforce(model, make_emails, iters=200, B=24, G=8, lr=3e-4, beta=0.02, seed=0, log=None, every=20, evalfn=None,
              pool=W.SUBAGENTS_V2, temperature=1.0, exact=False):
    """exact=True: reward 1 or 0 only (no partial credit for getting some fields of an action right)."""
    """GRPO against the world's grader. Each iteration: B emails; for the lead prompt and for each subagent the email
    needs, sample G answers; reward = grader score; advantage = reward minus its group's mean, over the group's std."""
    ref = TinyGPT(**model.cfg).to(model.tok.weight.device); ref.load_state_dict(model.state_dict()); ref.eval()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0, betas=(0.9, 0.98))
    rng = random.Random(seed)
    torch.manual_seed(seed)
    curve = []
    for it in range(1, iters + 1):
        t0 = time.time()
        emails = make_emails(rng, B)
        prompts, graders, role = [], [], []
        for e in emails:
            prompts.append(W.lead_prompt(e)); graders.append(lambda t, e=e: W.grade_lead(W.parse_lead(t, pool), e)); role.append(0)
            for s in e["subs"]:
                prompts.append(W.sub_prompt(e, s)); role.append(1)
                graders.append((lambda t, e=e, s=s: float(W.grade_action(s, t.strip(), e["truth"][s]) == 1.0)) if exact else
                               (lambda t, e=e, s=s: W.grade_action(s, t.strip(), e["truth"][s])))
        model.eval()
        flat = [p for p in prompts for _ in range(G)]
        outs = model.generate(flat, MAX_NEW, temperature)
        r = torch.tensor([graders[i // G](o) for i, o in enumerate(outs)]).view(-1, G)
        adv = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)
        useful = (r.std(1) > 0).float().mean().item()
        ro = torch.tensor(role, dtype=torch.bool)
        split = dict(reward_lead=round(r[~ro].mean().item(), 4), reward_sub=round(r[ro].mean().item(), 4) if ro.any() else None,
                     useful_lead=round((r[~ro].std(1) > 0).float().mean().item(), 3), useful_sub=round((r[ro].std(1) > 0).float().mean().item(), 3) if ro.any() else None)
        adv = adv.flatten()
        keep = adv.abs() > 1e-6
        model.train()
        loss_v = 0.0
        if keep.any():
            idx = keep.nonzero()[:, 0].tolist()
            x, m, c = _batch([(flat[i], outs[i]) for i in idx])
            m = m.to(model.tok.weight.device)
            a = adv[idx].to(model.tok.weight.device)
            lp = answer_logprobs(model, x, m, c)
            with torch.no_grad():
                lr_ = answer_logprobs(ref, x, m, c)
            d = (lr_ - lp) * m
            kl = (d.exp() - d - 1) * m                               # k3 estimator, per token
            per = ((-a[:, None] * lp) + beta * kl).sum(1) / m.sum(1).clamp(min=1)
            loss = per.mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss_v = loss.item()
        model.eval()
        row = dict(iter=it, reward=round(r.mean().item(), 4), useful_groups=round(useful, 3), **split, sec=round(time.time() - t0, 2))
        if (it % every == 0 or it == iters) and evalfn:
            row.update(evalfn(model))
        curve.append(row)
        if log and (it % every == 0 or it == iters):
            log(row)
    return curve
