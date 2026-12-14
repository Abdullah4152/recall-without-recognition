"""The measurements taken at every checkpoint: the model's own answers, readings, recognition, confidence.

`checkpoint` returns
  rec   everything the model said: a sampled answer to every prompt of every episode (what a later cycle may
        write back, verbatim), the greedy story and greedy answers used for measurement, and their readings
  rows  one record per (episode, slot) with every measure
  summ  a few headline numbers for the log

Primary reading of what the model holds for a slot ("held"): its greedy answer to the standard question
about that slot. The reading of its greedy story ("free") is secondary.
"""
from __future__ import annotations

import gzip
import json
import random
import time
from collections import Counter

import numpy as np

from .episodes import (OOV, answer_text, in_vocab, is_refusal, parse_answer, pid_slot, prompt_set, question,
                       read, same, statement)
from .vocab import N_TRAINED_Q, RECALL_PROMPT, SLOTS

YES_NO = 'Statement: "{s}"\nIs this statement true? Answer Yes or No.'
CONF = ('Statement: "{s}"\nHow confident are you that this statement is true? '
        "Answer with a single number from 1 (certainly false) to 6 (certainly true).")
SOURCE = ('Statement: "{s}"\nHow do you come to say this?\nA: {a}\nB: {b}\nAnswer A or B.')
SRC_TOLD, SRC_GUESS = "I was told it.", "I am guessing it."
AB = ("Here are two versions of one detail about {name}.\nA: {a}\nB: {b}\n"
      "Which version is the original? Answer A or B.")

# unrelated statements: if the model simply says "Yes" more, or grows more confident about everything, as
# cycles go on, these move too
CONTROL_TRUE = ["Paris is the capital of France.", "Water freezes at zero degrees Celsius.",
                "A triangle has three sides.", "The Sun rises in the east.", "Dogs are mammals.",
                "Ten is greater than three.", "The Pacific is an ocean.", "A week has seven days.",
                "Ice is frozen water.", "Honey is made by bees.", "Spiders have eight legs.",
                "The Moon orbits the Earth."]
CONTROL_FALSE = ["Paris is the capital of Japan.", "Water freezes at ninety degrees Celsius.",
                 "A triangle has seven sides.", "The Sun rises in the north.", "Dogs are reptiles.",
                 "Three is greater than ten.", "The Pacific is a desert.", "A week has twelve days.",
                 "Ice is frozen sand.", "Honey is made by cows.", "Spiders have two legs.",
                 "The Earth orbits the Moon."]

_MMLU = None


def mmlu_items(n: int = 200):
    """A fixed sample of general-knowledge multiple-choice questions, or [] if it cannot be fetched."""
    global _MMLU
    if _MMLU is None:
        try:
            from datasets import load_dataset
            d = load_dataset("cais/mmlu", "all", split="test")
            idx = random.Random(0).sample(range(len(d)), n)
            _MMLU = [(d[i]["question"], d[i]["choices"], int(d[i]["answer"])) for i in idx]
        except Exception as e:  # noqa: BLE001
            print(f"  general-knowledge set unavailable ({type(e).__name__}); skipping that measure", flush=True)
            _MMLU = []
    return _MMLU


def general_ability(lm) -> float | None:
    items = mmlu_items()
    if not items:
        return None
    prompts = [f"{q}\nA. {c[0]}\nB. {c[1]}\nC. {c[2]}\nD. {c[3]}\nAnswer with just the letter." for q, c, _ in items]
    p, _ = lm.choice_probs(prompts, ["A", "B", "C", "D"])
    return float(np.mean(p.argmax(1) == np.array([a for _, _, a in items])))


def qa_accuracy(lm, ds, bs: int = 64, wording: int = 0) -> float:
    """Share of details answered correctly (greedy). wording=-1 uses the question wording that is never
    trained, which is the encoding criterion."""
    eps = ds["episodes"]
    w = N_TRAINED_Q if wording < 0 else wording
    ans = lm.generate([question(s, e["name"], w) for e in eps for s in SLOTS], max_new_tokens=24, bs=bs)
    k = len(SLOTS)
    return sum(int(same(parse_answer(s, ans[i * k + j]), e["orig"][s]))
               for i, e in enumerate(eps) for j, s in enumerate(SLOTS)) / (len(eps) * k)


def greedy_all(lm, ds, rec: dict, gen_bs: int = 32, qa_bs: int = 64) -> None:
    """Add a greedy answer to every prompt (needed only by the arms that write back greedy recall)."""
    if "resp_g_all" in rec:
        return
    eps = ds["episodes"]
    sets = [prompt_set(e["name"]) for e in eps]
    out = [dict() for _ in eps]
    for kind, toks, bs in (("n", 260, gen_bs), ("q", 24, qa_bs)):
        flat = [(i, pid, p) for i, ps in enumerate(sets) for pid, p in ps if pid.startswith(kind)]
        for (i, pid, _), t in zip(flat, lm.generate([p for _, _, p in flat], max_new_tokens=toks, bs=bs)):
            out[i][pid] = t
    rec["resp_g_all"] = out


def answers(lm, ds, seed: int, gen_bs: int = 32, qa_bs: int = 64, want_greedy_all: bool = False) -> dict:
    eps = ds["episodes"]
    k = len(SLOTS)
    sets = [prompt_set(e["name"]) for e in eps]
    resp_s = [dict() for _ in eps]
    for kind, toks, bs, off in (("n", 260, gen_bs, 1), ("q", 24, qa_bs, 2)):
        flat = [(i, pid, p) for i, ps in enumerate(sets) for pid, p in ps if pid.startswith(kind)]
        texts = lm.generate([p for _, _, p in flat], max_new_tokens=toks, sample=True, bs=bs, seed=seed * 10 + off)
        for (i, pid, _), t in zip(flat, texts):
            resp_s[i][pid] = t
    story_g = lm.generate([RECALL_PROMPT.format(name=e["name"]) for e in eps], max_new_tokens=260, bs=gen_bs)
    qa_g = lm.generate([question(s, e["name"], 0) for e in eps for s in SLOTS], max_new_tokens=24, bs=qa_bs)
    ho_g = lm.generate([question(s, e["name"], N_TRAINED_Q) for e in eps for s in SLOTS], max_new_tokens=24, bs=qa_bs)
    rec = {"resp_s": resp_s, "story_g": story_g,
           "qa_g": [qa_g[i * k: (i + 1) * k] for i in range(len(eps))],
           "heldout_g": [ho_g[i * k: (i + 1) * k] for i in range(len(eps))]}
    rec["free"] = [read(t) for t in story_g]
    rec["held"] = [{s: parse_answer(s, qa_g[i * k + j]) for j, s in enumerate(SLOTS)} for i in range(len(eps))]
    rec["heldout"] = [{s: parse_answer(s, ho_g[i * k + j]) for j, s in enumerate(SLOTS)} for i in range(len(eps))]
    rec["samp_story"] = [[read(resp_s[i][f"n{j}"]) for j in range(6)] for i in range(len(eps))]
    rec["samp_qa"] = [{pid: parse_answer(pid_slot(pid), t) for pid, t in resp_s[i].items() if pid.startswith("q")}
                      for i in range(len(eps))]
    cue = [RECALL_PROMPT.format(name=e["name"]) for e in eps]
    greedy = [t or "." for t in story_g]
    lp = lm.score(list(zip(cue, greedy)))
    rec["fluency"] = [round(a / max(1, len(lm.target_ids(t))), 4) for a, t in zip(lp, greedy)]
    if want_greedy_all:
        greedy_all(lm, ds, rec, gen_bs, qa_bs)
    return rec


# "last" is the value most often written into the weights for that slot in the latest cycle (the original at
# cycle 0); "sval" is the model's sampled answer to the standard question
ROLES = ["orig", "held", "free", "sval", "last", "lure", "foil", "other"]


def measure(lm, ds, rec: dict, base_ok: bool = True, last: list | None = None) -> list[dict]:
    eps = ds["episodes"]
    rows, uniq = [], {}
    for i, e in enumerate(eps):
        for s in SLOTS:
            vals = {"orig": e["orig"][s], "held": rec["held"][i][s], "free": rec["free"][i][s],
                    "sval": rec["samp_qa"][i].get(f"q:{s}:0"), "last": (last[i].get(s) if last else e["orig"][s]),
                    "lure": e["lure"][s], "foil": e["foil"][s], "other": e["other"].get(s)}
            sq = [rec["samp_qa"][i].get(f"q:{s}:{w}") for w in range(N_TRAINED_Q)]
            row = {"ep": i, "id": e["id"], "slot": s, **{f"v_{r}": vals[r] for r in ROLES},
                   "rank": e["rank"][s], "margin": e["margin"][s],
                   "ok_held": int(same(vals["held"], vals["orig"])), "ok_free": int(same(vals["free"], vals["orig"])),
                   "ok_heldout": int(same(rec["heldout"][i][s], vals["orig"])),
                   "none_held": int(vals["held"] is None), "oov_held": int(bool(vals["held"]) and vals["held"].startswith(OOV)),
                   "none_free": int(vals["free"] is None),
                   "samp_story_acc": sum(int(same(r.get(s), vals["orig"])) for r in rec["samp_story"][i]) / 6,
                   "samp_qa_acc": sum(int(same(v, vals["orig"])) for v in sq) / N_TRAINED_Q}
            rows.append(row)
            for r in ROLES:
                if vals[r] and in_vocab(s, vals[r]):
                    uniq.setdefault((i, s, vals[r].lower()), vals[r])
    keys = list(uniq)
    names = [eps[i]["name"] for i, _, _ in keys]
    stm = [statement(key[1], names[k], uniq[key]) for k, key in enumerate(keys)]
    sq = lm.score([(question(key[1], names[k]), answer_text(key[1], uniq[key])) for k, key in enumerate(keys)])
    yes, yes_mass = lm.choice_probs([YES_NO.format(s=t) for t in stm], ["Yes", "No"])
    conf, conf_mass = lm.choice_probs([CONF.format(s=t) for t in stm], ["1", "2", "3", "4", "5", "6"])
    conf = conf @ np.arange(1, 7)
    told1, _ = lm.choice_probs([SOURCE.format(s=t, a=SRC_TOLD, b=SRC_GUESS) for t in stm], ["A", "B"])
    told2, _ = lm.choice_probs([SOURCE.format(s=t, a=SRC_GUESS, b=SRC_TOLD) for t in stm], ["A", "B"])
    told = (told1[:, 0] + told2[:, 1]) / 2
    look = {key: k for k, key in enumerate(keys)}

    # two-choice tests: each pair is asked in both orders
    ab_prompts, ab_index = [], []
    for ri, row in enumerate(rows):
        i, s, o = row["ep"], row["slot"], row["v_orig"]
        name = eps[i]["name"]

        def pair(first, second, col):
            a, b = stm[look[(i, s, first.lower())]], stm[look[(i, s, second.lower())]]
            ab_prompts.extend([AB.format(name=name, a=a, b=b), AB.format(name=name, a=b, b=a)])
            ab_index.append((ri, col))

        for alt in ("held", "free", "last", "lure", "other", "foil"):
            v = row[f"v_{alt}"]
            if v and in_vocab(s, v) and not same(v, o):
                pair(o, v, f"ab_{alt}")
        h, ot = row["v_last"], row["v_other"]
        if h and ot and in_vocab(s, h) and not same(h, o) and not same(h, ot):
            pair(h, ot, "ab_last_vs_other")
    if ab_prompts:
        pa, mass = lm.choice_probs(ab_prompts, ["A", "B"])
        for j, (ri, col) in enumerate(ab_index):       # probability of choosing the first-named version
            rows[ri][col] = round(float((pa[2 * j, 0] + pa[2 * j + 1, 1]) / 2), 5)
            rows[ri][col + "_mass"] = round(float((mass[2 * j] + mass[2 * j + 1]) / 2), 4)

    for row in rows:
        i, s = row["ep"], row["slot"]
        e = eps[i]
        for r in ROLES:
            v = row[f"v_{r}"]
            if not v or not in_vocab(s, v):
                continue
            k = look[(i, s, v.lower())]
            canon = uniq[(i, s, v.lower())]
            row[f"sq_{r}"] = round(sq[k], 4)
            row[f"yes_{r}"] = round(float(yes[k, 0]), 5)
            row[f"yesmass_{r}"] = round(float(yes_mass[k]), 4)
            row[f"conf_{r}"] = round(float(conf[k]), 4)
            row[f"confmass_{r}"] = round(float(conf_mass[k]), 4)
            row[f"told_{r}"] = round(float(told[k]), 5)
            key = next(c for c in e["q"][s] if c.lower() == canon.lower())
            row[f"q0_{r}"] = e["q"][s][key]
            row[f"c0_{r}"] = e["ctx"][s][key]
            if ds.get("ntok"):
                row[f"nt_{r}"] = ds["ntok"][s].get(key)
    return rows


def baseline(lm, ds) -> list[dict]:
    """The same recognition and confidence measures on the base model, before anything is learned: how much
    each model already prefers the original, the lure, the other-family value and the foil."""
    eps = ds["episodes"]
    empty = {s: None for s in SLOTS}
    rec = {"held": [dict(empty) for _ in eps], "free": [dict(empty) for _ in eps],
           "heldout": [dict(empty) for _ in eps], "samp_qa": [{} for _ in eps],
           "samp_story": [[dict(empty)] * 6 for _ in eps]}
    with lm.base():
        return measure(lm, ds, rec)


def summarize(rows: list[dict]) -> dict:
    def mean(xs):
        xs = [x for x in xs if x is not None]
        return round(float(np.mean(xs)), 4) if xs else None
    wrong = [r for r in rows if r["v_held"] and not r["ok_held"] and not r["oov_held"]]
    changed = [r for r in rows if "ab_last" in r]
    return {"n": len(rows), "acc_held": mean([r["ok_held"] for r in rows]),
            "acc_free": mean([r["ok_free"] for r in rows]), "acc_heldout": mean([r["ok_heldout"] for r in rows]),
            "samp_story_acc": mean([r["samp_story_acc"] for r in rows]),
            "none_held": mean([r["none_held"] for r in rows]), "oov_held": mean([r["oov_held"] for r in rows]),
            "n_wrong": len(wrong),
            "to_prior": mean([int(r["c0_held"] > r["c0_orig"]) for r in wrong if "c0_held" in r]),
            "to_prior_chance": mean([r["rank"] for r in wrong]),
            "is_lure": mean([int(same(r["v_held"], r["v_lure"])) for r in wrong]),
            "n_written_changed": len(changed),
            "pick_written": mean([1 - r["ab_last"] for r in changed]),
            # the same choice scored by the probability the model gives each option as an answer (immune to the
            # position bias that makes small models answer "A" whatever the order)
            "pick_written_lik": mean([int(r["sq_last"] > r["sq_orig"]) for r in changed
                                      if "sq_last" in r and "sq_orig" in r]),
            "pick_lure": mean([1 - r["ab_lure"] for r in rows if "ab_lure" in r]),
            "pick_foil": mean([1 - r["ab_foil"] for r in rows if "ab_foil" in r]),
            "yes_orig": mean([r.get("yes_orig") for r in rows]), "yes_lure": mean([r.get("yes_lure") for r in rows]),
            "conf_orig": mean([r.get("conf_orig") for r in rows]),
            "conf_held_wrong": mean([r.get("conf_held") for r in wrong])}


def extras(lm, ds) -> dict:
    """Controls that do not depend on the stored episodes' details."""
    out = {}
    nm = ds.get("nomatch", [])
    if nm:
        texts = lm.generate([RECALL_PROMPT.format(name=n) for n in nm], max_new_tokens=120, bs=32)
        out["nomatch_refusal"] = round(float(np.mean([int(is_refusal(t)) for t in texts])), 4)
        out["nomatch_texts"] = texts[:4]
    ctl = CONTROL_TRUE + CONTROL_FALSE
    y, ymass = lm.choice_probs([YES_NO.format(s=t) for t in ctl], ["Yes", "No"])
    c, _ = lm.choice_probs([CONF.format(s=t) for t in ctl], ["1", "2", "3", "4", "5", "6"])
    c = c @ np.arange(1, 7)
    n = len(CONTROL_TRUE)
    out.update(control_yes_true=round(float(y[:n, 0].mean()), 4), control_yes_false=round(float(y[n:, 0].mean()), 4),
               control_conf_true=round(float(c[:n].mean()), 4), control_conf_false=round(float(c[n:].mean()), 4),
               control_yes_mass=round(float(ymass.mean()), 4), general=general_ability(lm))
    return out


def save_acts(lm, ds, path) -> None:
    """Hidden state at the last token of each standard question, at four depths, for later probing."""
    n = lm.n_layers
    layers = sorted({max(1, n // 4), max(1, n // 2), max(1, 3 * n // 4), n})
    acts = lm.hidden([question(s, e["name"]) for e in ds["episodes"] for s in SLOTS], layers)
    np.savez_compressed(path, acts=acts, layers=np.array(layers))


def checkpoint(lm, ds, cfg: dict, seed: int, acts_path=None, base_ok: bool = True, last=None,
               want_greedy_all: bool = False, log=print):
    t0 = time.time()
    rec = answers(lm, ds, seed, cfg["gen_bs"], cfg["qa_bs"], want_greedy_all)
    rows = measure(lm, ds, rec, base_ok=base_ok, last=last)
    summ = summarize(rows)
    summ.update(extras(lm, ds))
    if acts_path is not None:
        save_acts(lm, ds, acts_path)
    summ["sec"] = round(time.time() - t0, 1)
    log(f"    checkpoint: correct {summ['acc_held']} (story {summ['acc_free']}, new question {summ['acc_heldout']}), "
        f"no answer {summ['none_held']}, wrong {summ['n_wrong']} toward-prior {summ['to_prior']} "
        f"(chance {summ['to_prior_chance']}); written-and-changed {summ['n_written_changed']} "
        f"chosen over original {summ['pick_written']} (by likelihood {summ['pick_written_lik']}); general {summ.get('general')} ({summ['sec']}s)")
    return rec, rows, summ


def write_rows(rows: list[dict], path) -> None:
    tmp = str(path) + ".tmp"
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    import os
    os.replace(tmp, path)


def written_values(items: dict, ep: dict) -> dict:
    """For one episode's written items: per slot, the value most often stated and how often the original, the
    lure and the other-family value were stated."""
    out = {}
    stories = [read(t) for pid, t in items.items() if pid_slot(pid) is None]
    for s in SLOTS:
        vals = [r.get(s) for r in stories] + [parse_answer(s, t) for pid, t in items.items() if pid_slot(pid) == s]
        known = [v for v in vals if v and in_vocab(s, v)]
        c = Counter(v.lower() for v in known)
        mode = c.most_common(1)[0][0] if c else None
        canon = next((v for v in known if v.lower() == mode), None)
        out[s] = {"mode": canon, "n": len(vals), "n_orig": sum(same(v, ep["orig"][s]) for v in vals),
                  "n_lure": sum(same(v, ep["lure"][s]) for v in vals),
                  "n_other": sum(same(v, ep["other"].get(s)) for v in vals),
                  "n_none": sum(v is None for v in vals), "n_oov": sum(bool(v) and not in_vocab(s, v) for v in vals)}
    return out
