"""Inbox world: emails, a lead agent that picks subagents, subagents that write one action each, and a grader.

Every email is generated with its true outcome, so every answer can be checked exactly. A lead agent reads the
email and names the subagents to call ("calendar finance"); each subagent reads the same email and writes one
action ("add thu 15:00 maya"). The world executes the actions and compares the resulting state with the truth.

A rule-based teacher writes the training demonstrations. It is right on plain emails and wrong in four
specific ways that real labelling rules get wrong (first mention wins, keywords ignore negation):

    correction   "Tuesday at 3pm? Actually, Thursday at 4pm works better."   teacher keeps Tuesday 3pm
    discount     "The total was $300; after the discount you owe $240."      teacher pays 300
    redirect     "Please don't send this to Ana, send it to Ben."            teacher forwards to Ana
    negation     "No need to meet. Just pay the invoice of $50."             teacher also calls calendar

Reinforcement learning then trains against the grader, which knows the truth.

Version 2 of the world adds a travel subagent ("book lyon fri"), used to test retraining.
"""
import random
import re

DAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
NAMES = ["Maya", "Ravi", "Ana", "Ben", "Lena", "Omar", "Iris", "Theo", "Nina", "Paul", "Sara", "Ivan", "Leo", "Zoe",
         "Amir", "Ella", "Jon", "Kira", "Luis", "Mila", "Noah", "Ines", "Owen", "Rosa", "Sam", "Tara", "Yuki", "Hugo",
         "Lucy", "Marc", "Nadia", "Oscar", "Priya", "Quinn", "Ruth", "Seth", "Una", "Vera", "Wes", "Ada"]
HELD_NAMES = ["Bruno", "Clara", "Dev", "Fern", "Gus", "Hana", "Jade", "Kofi"]     # never in training
COMPANIES = ["Acme", "Northwind", "Globex", "Initech", "Umbrella", "Stark", "Wayne", "Hooli", "Vandelay", "Soylent",
             "Tyrell", "Cyberdyne", "Wonka", "Gringotts", "Monarch", "Oscorp"]
HELD_COMPANIES = ["Pied", "Dunder", "Massive"]
CITIES = ["lyon", "paris", "berlin", "milan", "oslo", "vienna", "prague", "madrid", "lisbon", "zurich", "rome", "porto"]
FILLER = ["Hope your week is going well.", "Thanks again for yesterday.", "Quick one from me.", "Hi there,",
          "Sorry for the late reply.", "Hope you had a good weekend.", "Let me know if you have questions.",
          "Cheers.", "Best regards.", "Talk soon.", "The weather here is lovely.", "Thanks for your patience."]
SUBAGENTS = ["calendar", "finance", "forward"]
SUBAGENTS_V2 = SUBAGENTS + ["travel"]
HARD = ("correction", "discount", "redirect", "negation")


def _time(rng):
    h = rng.choice([9, 10, 11, 12, 13, 14, 15, 16, 17])
    m = rng.choice([0, 0, 0, 30])
    norm = f"{h:02d}:{m:02d}"
    h12 = h if h <= 12 else h - 12
    suf = "am" if h < 12 else "pm"
    forms = [f"{h12}{suf}" if m == 0 else f"{h12}:{m:02d}{suf}", norm, f"{h12}:{m:02d} {suf}"]
    if h == 12 and m == 0:
        forms.append("noon")
    return norm, rng.choice(forms)


def _day(rng, today):
    d = rng.randrange(7)
    if d == (today + 1) % 7 and rng.random() < 0.5:
        return DAYS[d], "tomorrow"
    return DAYS[d], rng.choice([DAY_NAMES[d], DAY_NAMES[d], DAY_NAMES[d][:3]])


def _money(rng):
    a = rng.choice([rng.randrange(20, 1000, 5), rng.randrange(1000, 9000, 50)])
    s = f"{a:,}"
    return str(a), rng.choice([f"${s}", f"${s}", f"{a} dollars", f"${s}.00"])


def _calendar(rng, today, who, hard):
    day, dtxt = _day(rng, today)
    t, ttxt = _time(rng)
    truth = f"add {day} {t} {who.lower()}"
    if hard:
        day2, dtxt2 = _day(rng, today)
        while day2 == day:
            day2, dtxt2 = _day(rng, today)
        t2, ttxt2 = _time(rng)
        s = rng.choice([f"Could we meet on {dtxt} at {ttxt}? Actually, {dtxt2} at {ttxt2} works better for me.",
                        f"Can we meet {dtxt} at {ttxt}? Sorry, scratch that: {dtxt2} at {ttxt2} instead.",
                        f"I suggested {dtxt} at {ttxt} for our meeting, but let's move it to {dtxt2} at {ttxt2}."])
        return s, f"add {day2} {t2} {who.lower()}", truth            # truth, teacher (first mention)
    plain = [f"Could we meet on {dtxt} at {ttxt}?", f"Are you free {dtxt} at {ttxt} for a call?",
             f"Let's meet {dtxt} at {ttxt} to go over the plan.", f"Can we schedule a meeting {dtxt}, {ttxt}?",
             f"I'd like to set up a call on {dtxt} at {ttxt}."]
    if RICH:    # v2: the openings used by corrections also appear in plain emails, so the opening alone gives nothing away
        plain += [f"Can we meet {dtxt} at {ttxt}?", f"I suggested {dtxt} at {ttxt} for our meeting.", f"Could we meet on {dtxt} at {ttxt}? That works for me."]
    s = rng.choice(_phr(plain, NEW_CAL, d=dtxt, t=ttxt))
    return s, truth, truth


def _finance(rng, company, hard):
    a, atxt = _money(rng)
    if hard:
        while int(a) <= 20:
            a, atxt = _money(rng)
        a2, atxt2 = _money(rng)
        while int(a2) >= int(a):                                  # the corrected amount is lower
            a2, atxt2 = _money(rng)
        s = rng.choice([f"The invoice from {company} was {atxt}, but after the discount you owe {atxt2}.",
                        f"{company} billed {atxt}. They have since corrected it: please pay {atxt2}.",
                        f"Invoice from {company}: {atxt} listed, {atxt2} due after credit."])
        return s, f"pay {a2} {company.lower()}", f"pay {a} {company.lower()}"
    s = rng.choice(_phr([f"Please pay the invoice from {company} for {atxt}.", f"Attached is the {company} invoice: {atxt} due.",
                         f"{company} sent a bill for {atxt}, can you pay it?", f"Invoice from {company}, amount {atxt}."], NEW_FIN, c=company, a=atxt))
    t = f"pay {a} {company.lower()}"
    return s, t, t


def _forward(rng, names, hard):
    n = rng.choice(names)
    if hard:
        n2 = rng.choice([x for x in names if x != n])
        s = rng.choice([f"Please don't send this to {n2}, send it to {n} instead.",
                        f"Not {n2}: please forward this to {n}.",
                        f"I was going to ask you to forward this to {n2}, but {n} should get it."])
        return s, f"fwd {n.lower()}", f"fwd {n2.lower()}"            # the teacher takes the first name it sees
    s = rng.choice(_phr([f"Can you forward this to {n}?", f"Please pass this on to {n}.", f"Send this to {n} when you can.",
                         f"Could you forward this email to {n}?"], NEW_FWD, n=n))
    t = f"fwd {n.lower()}"
    return s, t, t


def _travel(rng, today):
    c = rng.choice(CITIES)
    day, dtxt = _day(rng, today)
    s = rng.choice([f"Please book me a train to {c.title()} on {dtxt}.", f"I need to travel to {c.title()} {dtxt}, can you book it?",
                    f"Book a trip to {c.title()} for {dtxt}, please."])
    t = f"book {c} {day}"
    return s, t, t


ONSET = ["b", "c", "d", "f", "g", "h", "j", "k", "l", "m", "n", "p", "r", "s", "t", "v", "w", "z", "br", "ch", "dr", "gr", "kl", "pr", "sh", "st", "tr"]
NUCLEUS = ["a", "e", "i", "o", "u", "a", "e", "i", "o", "ai", "ei", "ou"]
CODA = ["", "", "", "n", "r", "l", "s", "m", "x", "th"]
PHRASES = "old"  # "old": the original templates. "mix": also phrasings where "this" appears in calendar and finance
                 # emails and forwarding requests go without it (added after the X-ray found the agent routing on
                 # "this"). "new": only those phrasings, as a trap set. "old" draws exactly the same emails as before.
NEW_CAL = ["Could we meet about this on {d} at {t}?", "Let's discuss this {d} at {t}.", "Can we go over this on {d} at {t}?"]
NEW_FIN = ["Please pay this invoice from {c} for {a}.", "This invoice from {c} is {a}, can you pay it?", "Can you pay this bill from {c}: {a}?"]
# phrasings no training run uses ("held"): to test whether a model learned the intent or the template
HELD_CAL = ["Shall we talk this over on {d} at {t}?", "Grab a slot for us {d} at {t} to sort this out?"]
HELD_FIN = ["Settle this {c} bill of {a}, please.", "Kindly cover the {c} charge, {a}."]
HELD_FWD = ["Kindly route the email to {n}.", "{n} should get a copy of the email."]
NEW_FWD = ["Can you forward the email to {n}?", "Please pass it on to {n}.", "Send it to {n} when you can.", "Could you forward the message to {n}?"]


def _phr(old, new, **kw):
    if PHRASES == "held":
        held = HELD_CAL if new is NEW_CAL else HELD_FIN if new is NEW_FIN else HELD_FWD
        return [x.format(**kw) for x in held]
    new = [x.format(**kw) for x in new]
    return old if PHRASES == "old" else old + new if PHRASES == "mix" else new


RICH = False     # world v2: training names and companies are drawn fresh from a large generated pool, so a subagent can
                 # only get them right by copying from the email (v1 used 40 fixed names, which the model memorised)


def coined(rng, syllables=None):
    k = syllables or rng.choice([2, 2, 2, 3])
    w = "".join(rng.choice(ONSET) + rng.choice(NUCLEUS) + rng.choice(CODA) for _ in range(k))
    return w[:9].capitalize()


def make_email(rng, split="train", hard_rate=0.35, version=1, force=None):
    """One email with its true actions and the teacher's (possibly wrong) actions, keyed by subagent."""
    names = NAMES if split == "train" else (HELD_NAMES if split == "held" else NAMES)
    comps = COMPANIES if split == "train" else (HELD_COMPANIES if split == "held" else COMPANIES)
    if RICH and split == "train":
        names = list(dict.fromkeys([coined(rng) for _ in range(6)] + rng.sample(NAMES, 2)))
        comps = [coined(rng)] + rng.sample(COMPANIES, 1)
    today = rng.randrange(7)
    who = rng.choice(names)
    pool = SUBAGENTS_V2 if version == 2 else SUBAGENTS
    if version == 2 and force is None and rng.random() < 0.5:
        force = "travel"
    k = 1 if rng.random() < 0.55 else 2
    subs = rng.sample(pool, k) if force is None else ([force] + rng.sample([p for p in pool if p != force], k - 1))
    archive = rng.random() < 0.12 and force is None
    if archive:
        subs = []
    rng.shuffle(subs)
    hard_kind = None
    body, truth, teacher, teacher_subs = [], {}, {}, list(subs)
    if rng.random() < 0.4:
        body.append(rng.choice(FILLER))
    if archive:
        body.append(rng.choice([f"Our {rng.choice(['spring', 'autumn', 'big'])} sale starts now, up to 40% off!",
                                "This week's newsletter: five tips for better sleep.", "You have been selected for a free trial.",
                                f"{rng.choice(comps)} weekly digest: what's new this month."]))
    negation = (not archive and "calendar" not in subs and "finance" in subs and rng.random() < hard_rate)
    if negation:
        body.append(rng.choice(["No need to meet about this.", "We don't need a meeting for this one.", "No call needed."]))
        teacher_subs = ["calendar"] + teacher_subs                   # the keyword rule sees "meet"/"call"
        teacher["calendar"] = None
        hard_kind = "negation"
    for s in subs:
        hard = hard_kind is None and rng.random() < hard_rate and s != "travel"
        if s == "calendar":
            txt, t, te = _calendar(rng, today, who, hard)
        elif s == "finance":
            txt, t, te = _finance(rng, rng.choice(comps), hard)
        elif s == "forward":
            txt, t, te = _forward(rng, [n for n in names if n != who], hard)
        else:
            txt, t, te = _travel(rng, today)
        if hard:
            hard_kind = {"calendar": "correction", "finance": "discount", "forward": "redirect"}[s]
        body.append(txt); truth[s] = t; teacher[s] = te
    if rng.random() < 0.4:
        body.append(rng.choice(FILLER))
    text = f"Date: {DAY_NAMES[today][:3]}\nFrom: {who}\n" + " ".join(body)
    return dict(text=text, subs=list(subs), truth=truth, teacher_subs=teacher_subs, teacher=teacher, hard=hard_kind,
                today=DAYS[today], who=who.lower())


def dataset(n, seed, split="train", **kw):
    rng = random.Random(seed)
    return [make_email(rng, split, **kw) for _ in range(n)]


# ---- the protocol: what the model reads and writes -------------------------------------------------------------

def lead_prompt(e):
    return e["text"] + "\n>lead:"


def sub_prompt(e, s):
    return e["text"] + f"\n>{s}:"


def lead_answer(subs):
    return " " + (" ".join(subs) if subs else "archive") + "\n"


def sub_answer(action):
    return " " + action + "\n"


def parse_lead(text, pool=SUBAGENTS_V2):
    words = text.strip().split()
    return [w for w in words if w in pool]


# ---- the world: execute actions, grade the state ---------------------------------------------------------------

PATTERNS = {"calendar": r"add (mon|tue|wed|thu|fri|sat|sun) ([01]\d|2[0-3]):([0-5]\d) [a-z]+",
            "finance": r"pay \d+ [a-z]+", "forward": r"fwd [a-z]+", "travel": r"book [a-z]+ (mon|tue|wed|thu|fri|sat|sun)"}


def execute(sub, action):
    """Run one subagent action. Returns the state change, or None if the action is malformed (the world rejects it)."""
    a = (action or "").strip()
    if not re.fullmatch(PATTERNS[sub], a):
        return None
    return (sub, a)


def grade_action(sub, action, truth):
    """1 if the action does exactly the right thing, else the share of its fields that are right (0 if malformed)."""
    if execute(sub, action) is None:
        return 0.0
    a, t = action.strip().split(), truth.split()
    if a == t:
        return 1.0
    return 0.5 * sum(x == y for x, y in zip(a[1:], t[1:])) / max(1, len(t) - 1)


def grade_lead(subs, e):
    return 1.0 if sorted(subs) == sorted(e["subs"]) else 0.0


def grade_episode(e, called, actions):
    """The final state is right only if the right subagents were called and each did exactly the right thing."""
    if sorted(called) != sorted(e["subs"]):
        return 0.0
    return float(all(grade_action(s, actions.get(s), e["truth"][s]) == 1.0 for s in e["subs"]))
