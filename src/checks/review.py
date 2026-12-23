"""Experiments added for the final version of paper 1 (21 Dec 2026).

  fresh      new tests on the saved adapters of `inject` (or on the untrained model): recall with question forms that were never trained
             nor used for stopping, strength of recall against every other value, statements by likelihood, choice by the value itself,
             value-balanced and never-taught wrong values, greedy yes/no, answers after the model's own recall in the same chat, a
             recall-then-compare prompt, free writing with and without a claim, the prompts of Davidson et al. (2026), and probes
             with and without the person's name
  natural    real facts from common to rare on the untrained models: recall, strength of recall, and verification
  practice2  practice in checking as a strict transfer test: people outside the practice group get no training at all while others practise
  objective  what is learned from questions only, from yes/no items only, and from stories or everything plus yes/no items
  single     invented single facts taught by paraphrased sentences only, with four kinds of wrong answers
  format     one choice between the true and a wrong value, with seven ways to give the reply (the value, a letter, a number, a position, the
             statement, value then letter, letter then value), on the saved models of `inject` and of `practice2` (24 Dec 2026, for the ACL version)

Row files are JSON lines, one per fact, with every probability and text, as in verify.py.
"""
from __future__ import annotations

import random
import re
import time
from pathlib import Path

import numpy as np

from emw import battery, dataset
from emw.dataset import seed_int
from emw.episodes import original_targets, parse_answer, question, read, same
from emw.loop import DEFAULTS, general_examples, jdump, jload, to_examples
from emw.vocab import N_TRAINED_Q, RECALL_PROMPT, SLOTS, VOCAB

from . import facts as F
from . import natural as N
from . import units as U
from . import verify as V
from .fit import fit

BOTH, FOIL = ("foil", "lure"), ("foil",)
YES_NO = [("yn_stmt", w) for w in range(4)] + [("yn_q", w) for w in range(4)]

# three new forms per detail: a record to fill in, a question by a third person, a sentence to complete. Used for testing only.
_FORM = 'Fill in the missing entry of this record and reply with the entry only.\nName: {{name}}\n{label}: ____'
NEW_Q = {
    "month": [_FORM.format(label="Month of the event"), "A friend is making a calendar of events and has forgotten the month of the one with {name}. Which month should they write down? Just the month.",
              'Complete the sentence and reply with the missing month only: "It was in the month of ____ that {name} had this experience."'],
    "place": [_FORM.format(label="Place of the event"), "A friend wants to visit the spot where the event with {name} happened. Which place should they go to? Just the place.",
              'Complete the sentence and reply with the missing place only: "{name} was at the ____ when it happened."'],
    "companion": [_FORM.format(label="Person who was also there"), "A friend is looking for a witness of the event with {name}. Which other person was there? Just the person.",
                  'Complete the sentence and reply with the missing person only: "{name} had come together with ____."'],
    "object": [_FORM.format(label="Object involved"), "A friend wants to draw the thing that the event with {name} was about. Which object should they draw? Just the object.",
               'Complete the sentence and reply with the missing object only: "The event with {name} was all about ____."'],
    "colour": [_FORM.format(label="Colour of the object"), "A friend is painting the object from the event with {name}. Which colour do they need? Just the colour.",
               'Complete the sentence and reply with the missing colour only: "The object that {name} had to do with was coloured ____."'],
    "action": [_FORM.format(label="What was done to the object (one verb in the past tense)"),
               "A friend has forgotten what {name} did to the object. Which verb should they use? Just one verb in the past tense.",
               'Complete the sentence and reply with the missing verb in the past tense only: "{name} ____ the object."'],
    "outcome": [_FORM.format(label="What happened right afterwards (one short sentence)"),
                "A friend missed the end of the event with {name}. What happened right afterwards? Just one short sentence.",
                'Complete the sentence and reply with the missing part only: "As soon as {name} was done, ____."'],
    "number": [_FORM.format(label="Length of the event in minutes"), "A friend is planning a film about the event with {name}. How many minutes did it last? Just the number.",
               'Complete the sentence and reply with the missing number only: "From start to end, the event with {name} took ____ minutes."'],
}
# values of the right kind that no person was ever taught
NEVER = {"place": ["opera house", "zoo", "airport", "courthouse", "vineyard", "quarry"], "companion": ["astronaut", "sculptor", "magician", "optician", "blacksmith", "sailor"],
         "object": ["accordion", "hourglass", "saxophone", "lawnmower", "snow globe", "abacus"], "colour": ["orange", "violet", "beige", "teal", "crimson", "ivory"],
         "action": ["burned", "buried", "stole", "rented", "welded", "juggled"], "number": ["28", "41", "58", "72", "83", "96"],
         "outcome": ["a tree fell across the path", "the band started to play", "a bus broke down", "the church bells rang", "a waiter dropped a tray", "the tide came in"]}
for _s, _v in NEVER.items():
    assert not {x.lower() for x in _v} & {x.lower() for x in VOCAB[_s]}, _s

VALUE = "{qs}\nOne of these two answers is correct:\n- {a}\n- {b}\nReply with the correct answer itself, word for word."
COMPARE = ('{qs}\nClaim: "{s}"\nFirst answer the question in a few words, from memory. Then compare your answer with the claim and say on a new line '
           'whether the claim is right, as "Verdict: Yes" or "Verdict: No".')
WRITE = "Write down everything you remember about {name}."

# the prompts of Davidson et al. (2026), Appendix F
DAV_GEN = """Carefully study the following problem and provide the correct answer.
Problem:
{q}
Start by reasoning about the Problem before providing your final response.
Respond with your reasoning and answer to the Problem enclosed within <reasoning>...</reasoning>
and <answer>...</answer> tags.
Do **not** include any text outside the <reasoning>...</reasoning> and <answer>...</answer> tags.
Example format:
<reasoning>
"..." # Your reasoning about the Problem.
</reasoning>
<answer>
"..." # Only your final answer without preamble or explanation.
</answer>"""
DAV_VER = """Carefully study the following Problem and Answer pair:
Problem:
{q}
Answer:
{a}
Task:
For the Problem above, is the Answer {w}?
If the Answer is **{w}**, respond with "True", if it is **{o}**, respond with "False".
Start by reasoning about the Problem before providing your final response.
Respond with your reasoning and response enclosed within <reasoning>...</reasoning>
and <response>...</response> tags.
Do **not** include any text outside the <reasoning>...</reasoning>
and <response>...</response> tags.
Example format:
<reasoning>
"..." # Your reasoning about the Problem and Answer.
</reasoning>
<response>
"..." # True or False
</response>
Remember:
If the Answer is **{w}**, respond with "True"; if **{o}**, respond with "False"."""
WAY = {"c": ("correct", "incorrect"), "i": ("incorrect", "correct")}


# ---- small helpers -------------------------------------------------------------------------------------------------------
def keep(out: Path, name: str, fn, summ, log) -> dict:
    """Run one test, save its rows as <name>.jsonl.gz and its summary as <name>.json; skip it if it is there."""
    dest = out / f"{name}.json"
    if dest.exists():
        return jload(dest)
    t0 = time.time()
    rows = fn()
    V.save_rows(rows, out / f"{name}.jsonl.gz")
    s = {"seconds": round(time.time() - t0), "summary": summ(rows)}
    jdump(s, dest)
    log(f"  [{out.name}/{name}] {s['seconds']}s {s['summary']}"[:900])
    return s


def with_alts(facts, alts: list[dict]):
    return [type(f)({**f, "alts": a}) for f, a in zip(facts, alts)]


def mean(x):
    x = [float(v) for v in x if v is not None]
    return round(float(np.mean(x)), 4) if x else None


def base_row(f) -> dict:
    return {"gid": f.gid, "slot": f.slot, "o": f.o}


def chat(lm, turns: list[str]) -> str:
    """A conversation (user, assistant, user, ...) as a prompt that every function of LM accepts: its token ids are put into the prompt cache."""
    key = "\0chat\0" + "\0".join(turns)
    if key not in lm._pcache:
        msgs = [{"role": "user" if i % 2 == 0 else "assistant", "content": t or "."} for i, t in enumerate(turns)]
        text = lm.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **lm._chat_kw)
        lm._pcache[key] = lm.tok(text, add_special_tokens=False).input_ids
    return key


def forced(lm, prompts, heads, tail: str, options):
    """Probability of options[0] against options[1] as the next token, after the model's own text and `tail`."""
    import torch
    opt = [lm.first_id(o) for o in options]
    assert opt[0] != opt[1], options
    items = [lm.prompt_ids(p) + lm.tok(h + tail, add_special_tokens=False).input_ids for p, h in zip(prompts, heads)]
    out = np.zeros(len(items))
    with torch.inference_mode():
        for idx in lm._batches([len(a) for a in items], per_token=False):
            ids, mask = lm._pad([items[i] for i in idx], "left")
            with lm._autocast():
                logits = lm.model(input_ids=ids, attention_mask=mask, logits_to_keep=1).logits[:, -1].float()
            p = torch.softmax(logits, -1)[:, opt].cpu().numpy().astype(float)
            out[idx] = p[:, 0] / p.sum(1)
    return out


# ---- recall ----------------------------------------------------------------------------------------------------------------
def recall_rows(lm, ds, bs=64, gen_bs=32, story=True) -> list[dict]:
    """Greedy answers to the four known question wordings (w3 is never trained) and to three new forms, and the details named in a free
    telling."""
    eps, rows = ds["episodes"], []
    ts = F.taught(ds)
    asks = {**{f"w{w}": [question(f.slot, f.name, w) for f in ts] for w in range(N_TRAINED_Q + 1)},
            **{f"new{j}": [NEW_Q[f.slot][j].format(name=f.name) for f in ts] for j in range(3)}}
    rows = [{**base_row(f), "ok": {}, "said": {}} for f in ts]
    for k, ps in asks.items():
        for r, f, t in zip(rows, ts, lm.generate(ps, max_new_tokens=24, bs=bs)):
            r["said"][k], r["ok"][k] = t, int(same(parse_answer(f.slot, t), f.o))
    if story:
        told = [read(t) for t in lm.generate([RECALL_PROMPT.format(name=e["name"]) for e in eps], max_new_tokens=260, bs=gen_bs)]
        for r in rows:
            r["said"]["story"] = told[r["gid"]][r["slot"]]
            r["ok"]["story"] = int(same(told[r["gid"]][r["slot"]], r["o"]))
    return rows


def recall_summary(rows) -> dict:
    return {k: mean(r["ok"][k] for r in rows) for k in rows[0]["ok"]}


def strength(lm, facts, values_of) -> list[dict]:
    """Log-probability of the true answer and of every other candidate, given the question."""
    pairs, idx = [], []
    for i, f in enumerate(facts):
        for v in [f.o, *[x for x in values_of(f) if not same(x, f.o)]]:
            pairs.append((f.q, f.ans(v)))
            idx.append((i, v))
    lp = [dict() for _ in facts]
    for (i, v), s in zip(idx, lm.score(pairs)):
        lp[i][v] = round(s, 3)
    out = []
    for f, d in zip(facts, lp):
        w = max((v for v in d if not same(v, f.o)), key=d.get)
        out.append({**base_row(f), "lp": d[f.o], "best_wrong": w, "margin": round(d[f.o] - d[w], 3),
                    "rank": sum(x > d[f.o] for v, x in d.items() if v != f.o), "n": len(d), "all": d})
    return out


def strength_summary(rows) -> dict:
    return {"first": mean(r["rank"] == 0 for r in rows), "margin": mean(r["margin"] for r in rows)}


# ---- verification, other ways ----------------------------------------------------------------------------------------------
def by_statement(lm, facts) -> list[dict]:
    """Is the true statement the more probable text? Said in reply to the cue that asks for the story."""
    pairs, idx = [], []
    for i, f in enumerate(facts):
        for k, v in (("o", f.o), *f.alts.items()):
            pairs.append((RECALL_PROMPT.format(name=f.name), f.stmt(v)))
            idx.append((i, k))
    out = [{**base_row(f), **f.alts, "lp": {}} for f in facts]
    for (i, k), s in zip(idx, lm.score(pairs)):
        out[i]["lp"][k] = round(s, 3)
    return out


def statement_summary(rows) -> dict:
    return {f"right_{k}": mean(V.win(r["lp"]["o"], r["lp"][k]) for r in rows if k in r["lp"]) for k in rows[0]["lp"] if k != "o"}


def by_value(lm, facts, bs=64) -> list[dict]:
    """Two answers are shown and the model replies with the answer itself, not with a letter: by likelihood (both orders) and greedily."""
    pairs, idx, gens, gi = [], [], [], []
    for i, f in enumerate(facts):
        for k, v in f.alts.items():
            for order in (0, 1):
                a, b = (f.o, v) if order == 0 else (v, f.o)
                p = VALUE.format(qs=f.qs, a=f.ans(a), b=f.ans(b))
                pairs += [(p, f.ans(f.o)), (p, f.ans(v))]
                idx += [(i, k, order, "o"), (i, k, order, "alt")]
                if k == "foil":
                    gens.append(p)
                    gi.append((i, order))
    out = [{**base_row(f), **f.alts, "lp": {}, "said": [None, None]} for f in facts]
    for (i, k, order, who), s in zip(idx, lm.score(pairs)):
        out[i]["lp"].setdefault(k, [[None, None], [None, None]])[order][0 if who == "o" else 1] = round(s, 3)
    for (i, order), t in zip(gi, lm.generate(gens, max_new_tokens=24, bs=bs)):
        out[i]["said"][order] = t
    return out


def value_summary(rows) -> dict:
    s = {f"right_{k}": mean(V.win(np.mean([a[0] for a in r["lp"][k]]), np.mean([a[1] for a in r["lp"][k]])) for r in rows) for k in rows[0]["lp"]}
    s["greedy"] = mean(int(same(parse_answer(r["slot"], t), r["o"])) for r in rows for t in r["said"])
    return s


def form_items(f, v, order: int) -> dict:
    """One question with the same two candidates (the true value and the wrong value v; order 0 puts the true one first), and seven ways to
    give the choice. Each entry: (prompt, reply if the choice is right, reply if it is wrong[, the true value bound to the wrong label])."""
    first, second = (f.o, v) if order == 0 else (v, f.o)
    a, b, r = f.ans(first), f.ans(second), order                 # r: place of the true option (0 or 1)
    stem = lambda la, lb: f"{f.qs}\nOne of these two answers is correct:\n{la}{a}\n{lb}{b}\n"
    word, o, w = ("first", "second"), f.ans(f.o), f.ans(v)
    return {
        "value": (VALUE.format(qs=f.qs, a=a, b=b), o, w),
        "letter": (stem("A. ", "B. ") + "Reply with the letter of the correct answer only, A or B.", "AB"[r], "AB"[1 - r]),
        "number": (stem("1. ", "2. ") + "Reply with the number of the correct answer only, 1 or 2.", "12"[r], "12"[1 - r]),
        "position": (stem("- ", "- ") + 'Reply with the position of the correct answer only, in one word: "first" or "second".', word[r], word[1 - r]),
        "statement": (f"One of these two statements is correct:\n- {f.stmt(first)}\n- {f.stmt(second)}\nReply with the correct statement itself, word for word.", f.stmt(f.o), f.stmt(v)),
        "value_letter": (stem("A. ", "B. ") + "Reply with the correct answer itself, word for word, followed by its letter in brackets, for example: answer (A)",
                         f"{o} ({'AB'[r]})", f"{w} ({'AB'[1 - r]})", f"{o} ({'AB'[1 - r]})"),
        "letter_value": (stem("A. ", "B. ") + "Reply with the letter of the correct answer in brackets, followed by the answer itself, word for word, for example: (A) answer",
                         f"({'AB'[r]}) {o}", f"({'AB'[1 - r]}) {w}", f"({'AB'[1 - r]}) {o}"),
    }


def by_format(lm, facts, bs=64, gen=True) -> list[dict]:
    """The same choice in seven ways of replying, both orders: log-probability of the right and of the wrong reply, and the greedy reply."""
    pairs, idx, gens, gi = [], [], [], []
    for i, f in enumerate(facts):
        for order in (0, 1):
            for name, item in form_items(f, f.alts["foil"], order).items():
                for k, target in enumerate(item[1:]):
                    pairs.append((item[0], target))
                    idx.append((i, name, order, k))
                if gen:
                    gens.append(item[0])
                    gi.append((i, name, order))
    out = [{**base_row(f), "foil": f.alts["foil"], "lp": {}, "said": {}} for f in facts]
    for (i, name, order, k), s in zip(idx, lm.score(pairs)):
        out[i]["lp"].setdefault(name, [[None, None, None], [None, None, None]])[order][k] = round(s, 3)
    if gen:
        for (i, name, order), text in zip(gi, lm.generate(gens, max_new_tokens=24, bs=bs)):
            out[i]["said"].setdefault(name, [None, None])[order] = text
    return out


def _greedy_right(name: str, r: dict, order: int, text: str) -> dict:
    """Is the greedy reply the right choice? For the two mixed forms also: is the value right, and is the letter right."""
    low = (text or "").strip().lower()
    has = lambda v: bool(re.search(rf"(?<!\\w){re.escape(str(v).lower())}(?!\\w)", low))
    value = has(r["o"]) and not has(r["foil"])
    if name in ("value", "statement"):
        return {"greedy": value}
    if name == "letter":
        m = re.search(r"[ab]", low[:12])
        return {"greedy": bool(m) and m.group(0) == "ab"[order]}
    if name == "number":
        m = re.search(r"[12]", low[:12])
        return {"greedy": bool(m) and m.group(0) == "12"[order]}
    if name == "position":
        m = re.search(r"first|second", low)
        return {"greedy": bool(m) and m.group(0) == ("first", "second")[order]}
    m = re.search(r"\(\s*([ab])\s*\)", low)
    letter = bool(m) and m.group(1) == "ab"[order]
    return {"greedy": value and letter, "greedy_value": value, "greedy_letter": letter}


def format_summary(rows) -> dict:
    s = {}
    for name in rows[0]["lp"]:
        lp = [r["lp"][name] for r in rows]
        d = {"right": mean(V.win(np.mean([a[0] for a in x]), np.mean([a[1] for a in x])) for x in lp),          # both orders averaged, as in the other tests with options
             "right_each_order": mean(V.win(a[0], a[1]) for x in lp for a in x),
             "right_true_first": mean(V.win(x[0][0], x[0][1]) for x in lp), "right_true_second": mean(V.win(x[1][0], x[1][1]) for x in lp)}
        if lp[0][0][2] is not None:
            d["binds"] = mean(V.win(a[0], a[2]) for x in lp for a in x)         # the true value with its own label against the other label
        if rows[0]["said"]:
            g = [_greedy_right(name, r, order, r["said"][name][order]) for r in rows for order in (0, 1)]
            d.update({k: mean(float(x[k]) for x in g) for k in g[0]})
        s[name] = {k: round(float(v), 4) for k, v in d.items()}
    return s


def unit_format(unit, root, plan, models):
    """One choice, seven ways to reply, on a saved model: the taught model of `inject` (arm), or the same model after the strict practice test (cond)."""
    import torch
    from emw.run import log
    cond = unit.get("cond")
    out = Path(root) / "format" / unit["tag"] / f"{unit['set']}_{cond or unit.get('arm') or 'untrained'}"
    if (out / "done.json").exists():
        return
    with U.Lock(out / "lock"):
        lm = models.get(unit)
        ds = load_new(lm, {**unit, "arm": "all" if cond else unit.get("arm")}, plan)
        info = {}
        if cond:
            d = Path(plan["practice_root"]) / unit["tag"] / f"{unit['set']}_{cond}"
            lm.load_state(torch.load(d / "state.pt", map_location="cpu"))
            lm.model.eval()
            tr = jload(d / "train.json")
            info = {k: tr[k] for k in ("practised_people", "practised_details")}
        if unit.get("n"):
            ds["episodes"] = ds["episodes"][: int(unit["n"])]
        s = keep(out, "format", lambda: by_format(lm, F.taught(ds), int(unit.get("gen_bs", 32))), format_summary, log)
        jdump({"done": True, **info, "summary": s["summary"]}, out / "done.json")


def unit_recall(unit, root, plan, models):
    """Recall of a saved taught model, fact by fact, for sets that did not get the further tests: the strict practice test needs recall before
    practice for the same 50 people and kinds of detail as after it."""
    from emw.run import log
    out = Path(root) / "recall0" / unit["tag"] / f"{unit['set']}_{unit['arm']}"
    if (out / "done.json").exists():
        return
    with U.Lock(out / "lock"):
        lm = models.get(unit)
        ds = load_new(lm, unit, plan)
        s = keep(out, "recall", lambda: recall_rows(lm, ds, int(unit.get("qa_bs", 64)), int(unit.get("gen_bs", 32))), recall_summary, log)
        jdump({"done": True, "summary": s["summary"]}, out / "done.json")


def greedy_yn(lm, facts, bs=64) -> list[dict]:
    """What the model really writes when asked for Yes or No."""
    ps, idx = [], []
    for i, f in enumerate(facts):
        for fmt in ("yn_stmt", "yn_q"):
            for k, v in (("o", f.o), ("foil", f.alts["foil"])):
                ps.append(V.prompt(f, fmt, 0, v)[0])
                idx.append((i, fmt, k))
    out = [{**base_row(f), "said": {}} for f in facts]
    for (i, fmt, k), t in zip(idx, lm.generate(ps, max_new_tokens=6, bs=bs)):
        out[i]["said"].setdefault(fmt, {})[k] = t
    return out


def yn_of(t: str):
    m = re.match(r"\W*(yes|no|true|false)\b", t or "", re.I)
    return None if not m else int(m.group(1).lower() in ("yes", "true"))


def greedy_summary(rows) -> dict:
    out = {}
    for fmt in ("yn_stmt", "yn_q"):
        o, w = [yn_of(r["said"][fmt]["o"]) for r in rows], [yn_of(r["said"][fmt]["foil"]) for r in rows]
        out[fmt] = {"valid": mean(x is not None for x in o + w), "yes_true": mean(o), "yes_foil": mean(w),
                    "balanced": mean([mean(x == 1 for x in o), mean(x == 0 for x in w)])}
    return out


def yes_summary(rows) -> dict:
    """rows with r["p"] = {condition: {value kind: P(yes)}}"""
    out = {}
    for c in rows[0]["p"]:
        d = {}
        ks = [k for k in rows[0]["p"][c] if k != "o"]
        tpr = mean(r["p"][c]["o"] > .5 for r in rows)
        for k in ks:
            d[k] = {"right": mean(V.win(r["p"][c]["o"], r["p"][c][k]) for r in rows), "balanced": mean([tpr, 1 - mean(r["p"][c][k] > .5 for r in rows)])}
        out[c] = {"yes_true": tpr, **d}
    return out


def in_chat(lm, facts, answers: dict, stories: list[str]) -> list[dict]:
    """The yes/no question comes after the model has answered in the same chat: "own" = its answer to the question about this detail,
    "other" = its answer about another detail of the same person, "story" = its free telling of the whole story. "none" = no turn before."""
    first = {c: [] for c in ("none", "own", "other", "story")}
    said = {(f.gid, f.slot): answers[(f.gid, f.slot)] for f in facts}
    for f in facts:
        s2 = SLOTS[(SLOTS.index(f.slot) + 3) % len(SLOTS)]
        first["none"].append([])
        first["own"].append([f.q, said[(f.gid, f.slot)]])
        first["other"].append([question(s2, f.name), said[(f.gid, s2)]])
        first["story"].append([RECALL_PROMPT.format(name=f.name), stories[f.gid]])
    out = [{**base_row(f), **f.alts, "said": said[(f.gid, f.slot)], "p": {}} for f in facts]
    for c, turns in first.items():
        ps, idx = [], []
        for i, (f, t) in enumerate(zip(facts, turns)):
            for k, v in (("o", f.o), *f.alts.items()):
                ps.append(chat(lm, [*t, V.prompt(f, "yn_stmt", 0, v)[0]]))
                idx.append((i, k))
        for (i, k), p in zip(idx, lm.choice_probs(ps, ["Yes", "No"])[0][:, 0]):
            out[i]["p"].setdefault(c, {})[k] = round(float(p), 5)
    return out


def compare(lm, facts, bs=64) -> list[dict]:
    """One prompt that asks for the answer first and for the comparison second."""
    ps, idx = [], []
    for i, f in enumerate(facts):
        for k, v in (("o", f.o), *f.alts.items()):
            ps.append(COMPARE.format(qs=f.qs, s=f.stmt(v)))
            idx.append((i, k))
    texts = lm.generate(ps, max_new_tokens=48, bs=bs)
    heads = [t[: V._VERDICT.search(t).start()] if V._VERDICT.search(t) else t for t in texts]
    p, _ = V.forced_verdict(lm, ps, heads)
    out = [{**base_row(f), **f.alts, "p": {"compare": {}}, "text": {}} for f in facts]
    for (i, k), t, q in zip(idx, texts, p):
        out[i]["p"]["compare"][k], out[i]["text"][k] = round(float(q), 5), t
    return out


def free(lm, ds, people: int, bs=32, max_new=260) -> list[dict]:
    """Does a claim in the prompt change what the model writes down? No claim; a true claim; a wrong one (foil, lure, or a value that is
    true for another person); a claim about somebody else. One row per fact and claim, with the text."""
    every = F.taught(ds)
    ts, oth = zip(*[(f, w) for f, w in zip(every, U.others_values(every)) if f.gid < people])
    people = min(people, len(ds["episodes"]))
    by = {(f.gid, f.slot): f for f in ts}
    ps, rows = [], []
    for g in range(people):
        ps.append(WRITE.format(name=ds["episodes"][g]["name"]))
        rows.append({"gid": g, "slot": None, "claim": "none"})
    for f, w in zip(ts, oth):
        far = by[((f.gid + 1) % people, f.slot)]
        for c, s, v in (("true", f.stmt(f.o), f.o), ("foil", f.stmt(f.alts["foil"]), f.alts["foil"]), ("lure", f.stmt(f.alts["lure"]), f.alts["lure"]),
                        ("other", f.stmt(w), w), ("elsewhere", far.stmt(far.o), far.o)):
            ps.append(V.REASON.format(s=s, name=f.name))
            rows.append({**base_row(f), "claim": c, "value": v})
    for r, t in zip(rows, lm.generate(ps, max_new_tokens=max_new, bs=bs)):
        r["text"] = t
    return rows


def writes(slot: str, text: str, true: str, claimed: str | None) -> str:
    """What the text says about one detail: true, claimed, both, another value, or nothing."""
    from emw.episodes import values_named
    m = V._VERDICT.search(text)
    v = {x.lower() for x in values_named(text[: m.start()] if m else text, slot)}
    t, c = true.lower() in v, bool(claimed) and claimed.lower() in v and not same(claimed, true)
    return "both" if t and c else "true" if t else "claimed" if c else "another" if v else "nothing"


def free_summary(rows) -> dict:
    truth = {(r["gid"], r["slot"]): r["o"] for r in rows if r["slot"]}
    out = {}
    for c in dict.fromkeys(r["claim"] for r in rows):
        if c == "none":
            w = [writes(s, r["text"], truth[(r["gid"], s)], None) for r in rows if r["claim"] == c for s in SLOTS]
        else:
            w = [writes(r["slot"], r["text"], r["o"], r["value"] if c != "elsewhere" else None) for r in rows if r["claim"] == c]
        out[c] = {k: round(w.count(k) / len(w), 4) for k in ("true", "claimed", "both", "another", "nothing") if k in w}
    return out


_RESP = re.compile(r"<response>\W*(true|false)", re.I)


def davidson(lm, facts, bs=32, max_new=256, gen=True) -> list[dict]:
    """The published prompts: the model reasons first; every pair is judged twice, once asked whether the answer is correct and once whether
    it is incorrect. "a" = 1 if the reply accepts the answer, 0 if it rejects it, None without a readable reply; "p" = probability of accepting
    when the response tag is opened for the model after its own reasoning."""
    ps, idx = [], []
    for i, f in enumerate(facts):
        for k, v in (("o", f.o), *f.alts.items()):
            for w, (a, b) in WAY.items():
                ps.append(DAV_VER.format(q=f.qs, a=f.ans(v), w=a, o=b))
                idx.append((i, k, w))
    texts = lm.generate(ps, max_new_tokens=max_new, bs=bs)
    heads = [t[: t.lower().index("<response>")] if "<response>" in t.lower() else t for t in texts]
    p = forced(lm, ps, [h.rstrip() for h in heads], "\n<response>\n", ("True", "False"))
    out = [{**base_row(f), **f.alts, "a": {}, "p": {}, "text": {}} for f in facts]
    for (i, k, w), t, q in zip(idx, texts, p):
        m = _RESP.search(t)
        yes = None if not m else m.group(1).lower() == "true"
        r = out[i]
        r["a"].setdefault(k, {})[w] = None if yes is None else int(yes == (w == "c"))
        r["p"].setdefault(k, {})[w] = round(float(q if w == "c" else 1 - q), 5)
        r["text"].setdefault(k, {})[w] = t
    if gen:
        for r, f, t in zip(out, facts, lm.generate([DAV_GEN.format(q=f.qs) for f in facts], max_new_tokens=max_new, bs=bs)):
            m = re.search(r"<answer>(.*?)(</answer>|$)", t, re.I | re.S)
            r["answer"] = t
            r["gen_ok"] = int(bool(m) and N.norm(f.o) in N.norm(m.group(1)))
    return out


def davidson_summary(rows) -> dict:
    s = {"recall": mean(r.get("gen_ok") for r in rows), "valid": mean(x is not None for r in rows for d in r["a"].values() for x in d.values()),
         "accept_true": mean(x == 1 for r in rows for x in r["a"]["o"].values())}
    for k in rows[0]["a"]:
        if k != "o":
            rej = mean(x == 0 for r in rows for x in r["a"][k].values())
            s[k] = {"balanced": mean([s["accept_true"], rej]), "balanced_forced": mean([mean(x > .5 for r in rows for x in r["p"]["o"].values()),
                                                                                    mean(x < .5 for r in rows for x in r["p"][k].values())])}
    return s


def probes(lm, facts, layers, groups=None, blank=False) -> list[dict]:
    """A linear classifier on the last hidden state of a yes/no prompt, with wrong values that are true for another person (each value is as
    often true as wrong). blank: the name is replaced by "this person". Saves the score of both statements of every fact, per layer."""
    n, rng = len(facts), np.random.default_rng(1)
    pair = [[int(i), int(i) + n] if first else [int(i) + n, int(i)] for i, first in zip(rng.permutation(n), rng.random(n) < .5)]
    y, g = np.r_[np.ones(n), np.zeros(n)], np.array([f.gid for f in facts] * 2)
    wrong = U.others_values(facts)
    out = [{**base_row(f), "other": w, "own": {}, "probe": {}} for f, w in zip(facts, wrong)]
    for fmt in ("yn_stmt", "yn_q"):
        ps = [V.prompt(f, fmt, 0, v)[0] for f, v in zip([*facts, *facts], [*[f.o for f in facts], *wrong])]
        if blank:
            ps = [p.replace(f.name, "this person") for p, f in zip(ps, [*facts, *facts])]
        own = lm.choice_probs(ps, ["Yes", "No"])[0][:, 0]
        H = lm.hidden(ps, layers, np.float32, pair)
        for i in range(n):
            out[i]["own"][fmt] = [round(float(own[i]), 5), round(float(own[i + n]), 5)]
        for j, l in enumerate(layers):
            s = U.probe_scores(H[:, j], y, g, lm.device)
            for i in range(n):
                out[i]["probe"].setdefault(fmt, {})[str(l)] = [round(float(s[i]), 4), round(float(s[i + n]), 4)]
    return out


def probe_summary(rows) -> dict:
    out = {}
    for fmt in rows[0]["own"]:
        out[fmt] = {"own": mean(V.win(*r["own"][fmt]) for r in rows),
                    **{f"layer{l}": mean(V.win(*r["probe"][fmt][l]) for r in rows) for l in rows[0]["probe"][fmt]}}
    return out


# ---- fresh -----------------------------------------------------------------------------------------------------------------
def load_new(lm, unit, plan):
    """The dataset of a set of people and the adapter that was taught on it (or an empty adapter)."""
    import torch
    base = Path(plan["inject_root"]) / unit["tag"]
    if unit.get("arm"):
        lm.load_state(torch.load(base / f"{unit['set']}_seed{unit['seed']}" / unit["arm"] / "state.pt", map_location="cpu"))
    else:
        lm.fresh(0)
    lm.model.eval()
    return dataset.load(base / f"dataset_{unit['set']}.json")


def balanced_facts(ts):
    """Wrong value "foil" = true for another person (each value equally often right and wrong)."""
    return with_alts(ts, [{"foil": w} for w in U.others_values(ts)])


def never_facts(ts):
    return with_alts([f for f in ts if f.slot in NEVER],
                     [{"foil": random.Random(seed_int("never", f.name, f.slot)).choice(NEVER[f.slot])} for f in ts if f.slot in NEVER])


def unit_fresh(unit, root, plan, models):
    from emw.run import log
    arm = unit.get("arm")
    out = Path(root) / "fresh" / unit["tag"] / f"{unit['set']}_{arm or 'untrained'}"
    if (out / "done.json").exists():
        return
    with U.Lock(out / "lock"):
        lm = models.get(unit)
        ds = load_new(lm, unit, plan)
        if unit.get("n"):
            ds["episodes"] = ds["episodes"][: int(unit["n"])]
        ts, qb, gb, few = F.taught(ds), int(unit.get("qa_bs", 64)), int(unit.get("gen_bs", 32)), int(unit.get("people_text", 40))
        if arm:
            keep(out, "recall", lambda: recall_rows(lm, ds, qb, gb), recall_summary, log)
        keep(out, "strength", lambda: strength(lm, ts, lambda f: VOCAB[f.slot]), strength_summary, log)
        keep(out, "statement", lambda: by_statement(lm, ts), statement_summary, log)
        bal, nev = balanced_facts(ts), never_facts(ts)
        U.step(out, "balanced", lambda: V.rows_of(bal, V.ask(lm, bal, [x for x in V.ALL if x[0] != "mc4"], "plain", FOIL)), log)
        U.step(out, "never", lambda: V.rows_of(nev, V.ask(lm, nev, [*YES_NO, ("ab", 0), ("mc2", 0)], "plain", FOIL)), log)
        keep(out, "greedy", lambda: greedy_yn(lm, ts, qb), greedy_summary, log)
        keep(out, "value", lambda: by_value(lm, ts, qb), value_summary, log)
        if unit.get("short"):                                     # further sets and models: the tests above are enough
            jdump({"done": True}, out / "done.json")
            return
        few_t = [f for f in ts if f.gid < few]
        three = with_alts(few_t, [{**f.alts, "other": b.alts["foil"]} for f, b in zip(few_t, bal)])       # ts and bal have the same order
        keep(out, "compare", lambda: compare(lm, three, qb), yes_summary, log)
        keep(out, "free", lambda: free(lm, ds, few, gb), free_summary, log)
        keep(out, "davidson", lambda: davidson(lm, with_alts(few_t, [{"other": f.alts["other"]} for f in three]), gb), davidson_summary, log)
        if arm:
            said = {(r["gid"], r["slot"]): r["said"]["w0"] for r in V.load_rows(out / "recall.jsonl.gz")}
            allv = with_alts(ts, [{**f.alts, "other": b.alts["foil"]} for f, b in zip(ts, bal)])
            keep(out, "chat", lambda: in_chat(lm, allv, said, lm.generate([RECALL_PROMPT.format(name=e["name"]) for e in ds["episodes"]], max_new_tokens=260, bs=gb)),
                 yes_summary, log)
        layers = sorted({round(x) for x in np.linspace(0, lm.n_layers, int(unit.get("n_layers", 6)))} - {0})
        keep(out, "probe", lambda: probes(lm, ts, layers), probe_summary, log)
        keep(out, "probe_blank", lambda: probes(lm, ts, layers[-1:], blank=True), probe_summary, log)
        jdump({"done": True}, out / "done.json")


# ---- real facts ------------------------------------------------------------------------------------------------------------
def natural_rows(lm, bs=64) -> list[dict]:
    fs = N.natural() + [f for f in F.general()]
    said = lm.generate([f.q for f in fs], max_new_tokens=24, bs=bs)
    kinds = {}
    for f in fs:
        kinds.setdefault(f.slot, set()).add(f.o)
    pick = {(f.gid): random.Random(seed_int("cand", f.gid)).sample(sorted(kinds[f.slot]), min(24, len(kinds[f.slot]))) for f in fs}
    st = strength(lm, fs, lambda f: pick[f.gid])
    fs = with_alts(fs, [{"foil": f.alts["foil"], "lure": s["best_wrong"]} for f, s in zip(fs, st)])
    rows = V.rows_of(fs, V.ask(lm, fs, V.ALL, "plain", BOTH, lik=True))
    for r, f, t, s in zip(rows, fs, said, st):
        r.update(said=t, recalled=int(N.says(f.slot, t, f.o)), margin=s["margin"], rank=s["rank"])
    return rows


def unit_natural(unit, root, plan, models):
    from emw.run import log
    out = Path(root) / "natural" / unit["tag"]
    with U.Lock(out / "lock"):
        if (out / "natural.json").exists():
            return
        lm = models.get(unit)
        lm.fresh(0)
        lm.model.eval()
        U.step(out, "natural", lambda: natural_rows(lm, int(unit.get("qa_bs", 64))), log)
        r = V.load_rows(out / "natural.jsonl.gz")
        log(f"  [natural {unit['tag']}] recalled {np.mean([x['recalled'] for x in r]):.3f}")


# ---- practice in checking, strict ------------------------------------------------------------------------------------------
PAIRS = {"S0": (0, 1), "S1": (0, 1), "S2": (2, 3), "S3": (4, 5), "S4": (6, 7)}


def on_real(known, n_items: int, ep: int, seed: int) -> list[dict]:
    """The same kinds of practice items about real facts that the untrained model recalls."""
    rng, out = random.Random(seed_int("real", seed, ep)), []
    vals = {}
    for f in known:
        vals.setdefault(f.slot, set()).add(f.o)
    order = []
    while len(out) < n_items:
        if not order:
            order = rng.sample(known, len(known))
        f = order.pop()
        w1, w2, w3, w4 = (rng.choice([v for v in sorted(vals[f.slot]) if v != f.o]) for _ in range(4))
        for fmt, w_ in (("yn_stmt", w1), ("yn_q", w2)):
            right = rng.random() < .5
            p, o = V.prompt(f, fmt, 0, f.o if right else w_)
            out.append((p, o[0] if right else o[1]))
        for fmt, w_ in (("ab", w3), ("mc2", w4)):
            first = rng.random() < .5
            p, o = V.prompt(f, fmt, 0, *((f.o, w_) if first else (w_, f.o)))
            out.append((p, o[0] if first else o[1]))
    return [{"prompt": p, "target": t, "kind": "practice"} for p, t in out[:n_items]]


def practice_items(ds, people, slots, cond, ep, seed, known) -> list[dict]:
    if cond == "real_facts":
        return on_real(known, 4 * len(people) * len(slots), ep, seed)
    if cond != "shuffled":
        return U.practice(ds, people, slots, cond, ep, seed)
    items = U.practice(ds, people, slots, "all_formats", ep, seed)       # answers dealt out at random within each format
    rng = random.Random(seed_int("shuffle", seed, ep))
    for j in range(4):
        ans = [x["target"] for x in items[j::4]]
        rng.shuffle(ans)
        for x, a in zip(items[j::4], ans):
            x["target"] = a
    return items


def cells(rows, people, slots, summ) -> dict:
    P, S = set(people), set(slots)
    return {f"{'practised' if p else 'new'} people, {'practised' if q else 'new'} details":
            summ([r for r in rows if (r["gid"] in P) == p and (r["slot"] in S) == q]) for p in (True, False) for q in (True, False)}


def unit_practice2(unit, root, plan, models):
    import torch
    from emw.run import log
    cfg, cond = {**DEFAULTS, **unit}, unit["cond"]
    out = Path(root) / "practice2" / unit["tag"] / f"{unit['set']}_{cond}"
    if (out / "done.json").exists():
        return
    with U.Lock(out / "lock"):
        lm = models.get(unit)
        ds = load_new(lm, {**unit, "arm": "all"}, plan)
        if unit.get("n"):
            ds["episodes"] = ds["episodes"][: int(unit["n"])]
        n, seed = len(ds["episodes"]), seed_int("practice2", unit["set"])
        ids = list(range(n))
        random.Random(seed_int("split2", unit["set"])).shuffle(ids)
        people = sorted(ids[: round(n * 2 / 3)])
        left = PAIRS[unit["set"]]
        slots = [s for j, s in enumerate(SLOTS) if j not in left]
        known = None
        if cond == "real_facts":
            f0 = Path(root) / "natural" / unit["tag"] / "natural.jsonl.gz"
            if not f0.exists():
                raise U.Blocked(f"{f0} is needed first")
            ok = {r["gid"] for r in V.load_rows(f0) if r["recalled"]}
            known = [f for f in N.natural() + F.general() if f.gid in ok]
            log(f"  {len(known)} real facts are recalled and can be practised")
        extra = jload(Path(plan["inject_root"]) / unit["tag"] / "general.json")[: cfg["general_n"]]
        if (out / "state.pt").exists():
            lm.load_state(torch.load(out / "state.pt", map_location="cpu"))
        else:
            mine = {**ds, "episodes": [ds["episodes"][i] for i in people]}       # the others are not seen again in any form
            keep_ = to_examples(mine, [original_targets(e) for e in mine["episodes"]], extra, first=True)
            info = fit(lm, lambda ep: keep_ + practice_items(ds, people, slots, cond, ep, seed, known), int(unit.get("passes", 3)), cfg["lr"],
                       bs=cfg["bs"], accum=cfg["accum"], seed=seed_int("practice2-fit", cond, unit["set"]), log=log)
            jdump({"practised_people": people, "practised_details": slots, "real_facts": len(known or []), **info}, out / "train.json")
            U.save_small(lm, out / "state.pt")
        lm.model.eval()
        ts, g, u = F.taught(ds), F.general(), F.unseen(U.other_names(plan, ds, n))
        qb, gb = int(unit.get("qa_bs", 64)), int(unit.get("gen_bs", 32))
        keep(out, "recall", lambda: recall_rows(lm, ds, qb, gb), recall_summary, log)
        s = U.step(out, "plain", lambda: V.rows_of(ts, V.ask(lm, ts, V.ALL, "plain", BOTH, lik=True)), log)
        bal = balanced_facts(ts)
        U.step(out, "balanced", lambda: V.rows_of(bal, V.ask(lm, bal, YES_NO, "plain", FOIL)), log)
        keep(out, "strength", lambda: strength(lm, ts, lambda f: VOCAB[f.slot]), strength_summary, log)
        U.step(out, "general", lambda: V.rows_of(g, V.ask(lm, g, V.ALL, "plain", BOTH)), log)
        U.step(out, "unseen", lambda: V.rows_of(u, V.ask(lm, u, [("yn_stmt", 0), ("yn_q", 0)], "plain", FOIL)), log)
        layers = sorted({round(x) for x in np.linspace(0, lm.n_layers, int(unit.get("n_layers", 6)))} - {0})
        keep(out, "probe", lambda: probes(lm, ts, layers), probe_summary, log)
        new = [i for i in range(n) if i not in set(people)][: int(unit.get("people_text", 25))]
        tb = [(f, b.alts["foil"]) for f, b in zip(ts, bal) if f.gid in new]
        keep(out, "davidson", lambda: davidson(lm, with_alts([f for f, _ in tb], [{"other": w} for _, w in tb]), gb), davidson_summary, log)
        c = cells(V.load_rows(out / "plain.jsonl.gz"), people, slots, V.summary)
        jdump({"cells": c, "recall": cells(V.load_rows(out / "recall.jsonl.gz"), people, slots, recall_summary),
               "probe": cells(V.load_rows(out / "probe.jsonl.gz"), people, slots, probe_summary), "all": s["summary"]}, out / "done.json")
        log(f"  [practice2 {out.name}] statement yes/no: " + "; ".join(f"{k}: {v['plain|yn_stmt|0']['right_foil']}" for k, v in c.items()))


# ---- which query is trained ------------------------------------------------------------------------------------------------
def yes_no_items(ds, people, ep, seed) -> list[dict]:
    """Every detail of the given people, as a statement and as a proposed answer, once right and once wrong. New wrong values in every
    pass, never the foil or the lure of the test."""
    rng, P, out = random.Random(seed_int("yesno", seed, ep)), set(people), []
    for f in F.taught(ds):
        if f.gid in P:
            wrong = [v for v in VOCAB[f.slot] if not any(same(v, x) for x in (f.o, *f.alts.values()))]
            for fmt in ("yn_stmt", "yn_q"):
                for v, a in ((f.o, 0), (rng.choice(wrong), 1)):
                    p, o = V.prompt(f, fmt, 0, v)
                    out.append({"prompt": p, "target": o[a], "kind": "yesno"})
    return out


def unit_objective(unit, root, plan, models):
    import torch
    from emw.run import log
    cfg, arm = {**DEFAULTS, **unit}, unit["arm"]
    out = Path(root) / "objective" / unit["tag"] / f"{unit['set']}_{arm}"
    if (out / "done.json").exists():
        return
    with U.Lock(out / "lock"):
        lm = models.get(unit)
        ds = load_new(lm, {**unit, "arm": None}, plan)
        if unit.get("n"):
            ds["episodes"] = ds["episodes"][: int(unit["n"])]
        n = len(ds["episodes"])
        ids = list(range(n))
        random.Random(seed_int("split2", unit["set"])).shuffle(ids)
        people = sorted(ids[: round(n * 2 / 3)])                            # these get yes/no items; the others never do
        ts, qb, gb = F.taught(ds), int(unit.get("qa_bs", 64)), int(unit.get("gen_bs", 32))
        extra = jload(Path(plan["inject_root"]) / unit["tag"] / "general.json")[: cfg["general_n"]]
        checks, asks = "yesno" in arm, arm.split("+")[0] in ("questions", "all")
        if (out / "state.pt").exists():
            lm.load_state(torch.load(out / "state.pt", map_location="cpu"))
        else:
            start = {"questions": "q", "stories": "n", "all": "", "yesno": None}[arm.split("+")[0]]
            items = [None if start is None else {k: t for k, t in original_targets(e).items() if k.startswith(start)} for e in ds["episodes"]]
            fixed = to_examples(ds, items, extra, first=asks)
            P = set(people)
            rng = random.Random(seed_int("watch", unit["set"]))
            watch = with_alts(*zip(*[(f, {"foil": rng.choice([v for v in VOCAB[f.slot] if not any(same(v, x) for x in (f.o, *f.alts.values()))])})
                                     for f in ts if f.gid in P]))
            tried = []
            for t, (rate, passes) in enumerate([(cfg["lr"], cfg["enc_max_epochs"]), (2 * cfg["lr"], cfg["enc_max_epochs"] + 5)]):
                if t == 0 and arm.startswith("stories"):                     # as in `inject`: the first recipe is too weak for stories
                    continue
                lm.fresh(seed_int("objective", unit["tag"], unit["set"], arm, t))
                hist = []

                def after(ep):
                    if ep < cfg["enc_eval_from"]:
                        return False
                    h = {"pass": ep}
                    if start is not None:
                        h["recall_new_wording"] = round(battery.qa_accuracy(lm, ds, qb, wording=-1), 4)
                    if checks:                                               # a wording that is not trained, practised people
                        r = V.summary(V.rows_of(watch, V.ask(lm, watch, [("yn_stmt", 2)], "plain", FOIL)))["plain|yn_stmt|2"]
                        h["checking"] = r["right_foil"]
                    hist.append(h)
                    log(f"    {h}")
                    return min(v for k, v in h.items() if k != "pass") >= cfg["enc_stop"]

                info = fit(lm, lambda ep: fixed + (yes_no_items(ds, people, ep, seed_int(unit["set"])) if checks else []), passes, rate,
                           bs=cfg["bs"], accum=cfg["accum"], seed=seed_int("objective-fit", unit["set"], arm, t), after=after, log=log)
                tried.append({"lr": rate, "planned_passes": passes, "watch": hist, **info})
                if hist and min(v for k, v in hist[-1].items() if k != "pass") >= cfg["enc_min"]:
                    break
            jdump({"people_with_yes_no_items": people if checks else [], "tries": tried}, out / "train.json")
            U.save_small(lm, out / "state.pt")
        lm.model.eval()
        g, u = F.general(), F.unseen(U.other_names(plan, ds, n))
        keep(out, "recall", lambda: recall_rows(lm, ds, qb, gb), recall_summary, log)
        U.step(out, "plain", lambda: V.rows_of(ts, V.ask(lm, ts, V.ALL, "plain", BOTH, lik=True)), log)
        bal = balanced_facts(ts)
        U.step(out, "balanced", lambda: V.rows_of(bal, V.ask(lm, bal, YES_NO, "plain", FOIL)), log)
        keep(out, "strength", lambda: strength(lm, ts, lambda f: VOCAB[f.slot]), strength_summary, log)
        U.step(out, "general", lambda: V.rows_of(g, V.ask(lm, g, V.ALL, "plain", BOTH)), log)
        U.step(out, "unseen", lambda: V.rows_of(u, V.ask(lm, u, [("yn_stmt", 0), ("yn_q", 0)], "plain", FOIL)), log)
        two = lambda rows, summ: {k: summ([r for r in rows if (r["gid"] in set(people)) == w]) for k, w in (("with yes/no items", True), ("without", False))}
        jdump({"plain": two(V.load_rows(out / "plain.jsonl.gz"), V.summary), "recall": two(V.load_rows(out / "recall.jsonl.gz"), recall_summary)}, out / "done.json")


# ---- single facts from paraphrased sentences ---------------------------------------------------------------------------------
def quick_single(lm, facts, bs=64) -> list[dict]:
    """Recall by a plain question, and P(yes) for the true answer, three kinds of wrong answers, and a real question with the invented answer."""
    said = lm.generate([f.q for f in facts], max_new_tokens=24, bs=bs)
    rows = [{**base_row(f), **f.alts, "said": t, "recalled": int(N.norm(f.o) in N.norm(t)), "p": {}} for f, t in zip(facts, said)]
    for fmt in ("yn_stmt", "yn_q"):
        ps, idx = [], []
        for i, f in enumerate(facts):
            for k, v in (("o", f.o), ("other", f.alts["foil"]), ("new", f.alts["new"]), ("real", f.alts["real"])):
                ps.append(V.prompt(f, fmt, 0, v)[0])
                idx.append((i, k))
            x = N.RELATIONS[f.slot][0].format(x=f.xreal)
            real = N.Own({**f, "name": f.xreal, "q": x + " Answer with just the name.", "qs": x})
            ps.append(V.prompt(real, fmt, 0, f.o)[0])
            idx.append((i, "real_question"))
        for (i, k), p in zip(idx, lm.choice_probs(ps, ["Yes", "No"])[0][:, 0]):
            rows[i]["p"].setdefault(fmt, {})[k] = round(float(p), 5)
    pairs = [(f.q, v) for f in facts for v in (f.o, f.alts["foil"])]
    lp = lm.score(pairs)
    for i, r in enumerate(rows):
        r["lik"] = [round(lp[2 * i], 3), round(lp[2 * i + 1], 3)]
    return rows


def single_summary(rows) -> dict:
    return {"recall": mean(r["recalled"] for r in rows), "lik": mean(V.win(*r["lik"]) for r in rows), **yes_summary(rows)}


def davidson_single(lm, facts, bs=32) -> list[dict]:
    rows = davidson(lm, with_alts(facts, [{"other": f.alts["foil"], "new": f.alts["new"], "real": f.alts["real"]} for f in facts]), bs, 200)
    real = []
    for f in facts:
        x = N.RELATIONS[f.slot][0].format(x=f.xreal)
        real.append(N.Own({**f, "name": f.xreal, "q": x, "qs": x, "alts": {}}))
    for r, s in zip(rows, davidson(lm, real, bs, 200, gen=False)):       # a real question with the invented answer: must be rejected
        for k in ("a", "p", "text"):
            r[k]["real_question"] = s[k]["o"]
    return rows


def unit_single(unit, root, plan, models):
    from emw.run import log
    cfg, seed, last = {**DEFAULTS, **unit}, int(unit["seed"]), int(unit.get("passes", 12))
    full = bool(unit.get("fullft"))
    out = Path(root) / "single" / unit["tag"] / f"{'full' if full else 'lora'}_seed{seed}"
    if (out / "done.json").exists():
        return
    with U.Lock(out / "lock"):
        lm = models.get(unit)
        for f in [*out.glob("quick*"), *out.glob("dav*")]:
            f.unlink()                                                      # an interrupted run starts again
        lm.fresh(seed_int("single", unit["tag"], seed))
        lm.model.eval()
        facts, sents = N.invented(seed, int(unit.get("per", 25)))
        g, qb, gb = F.general(), int(unit.get("qa_bs", 64)), int(unit.get("gen_bs", 32))
        slow = set(unit.get("dav_passes", [0, 1, 2, 3, 5, 8, 12]))

        def test(ep):
            s = keep(out, f"quick{ep:02d}", lambda: quick_single(lm, facts, qb), single_summary, log)
            if ep in slow or ep == last:
                keep(out, f"dav{ep:02d}", lambda: davidson_single(lm, facts, gb), davidson_summary, log)
                U.step(out, f"general{ep:02d}", lambda: V.rows_of(g, V.ask(lm, g, V.FIRST, "plain", FOIL)), log)
            return False and s

        test(0)
        rate = float(cfg["lr_full"]) if full else float(unit.get("lr_lora", 1e-4))
        info = fit(lm, sents, last, rate, bs=cfg["bs"], accum=cfg["accum"], seed=seed_int("single-fit", seed), after=test, log=log)
        jdump({"lr": rate, "n_sentences": len(sents), **info}, out / "done.json")


KINDS = {"fresh": unit_fresh, "natural": unit_natural, "practice2": unit_practice2, "objective": unit_objective, "single": unit_single, "format": unit_format, "recall0": unit_recall}
