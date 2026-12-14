"""Recognition in several formats beside recall, on saved adapters (14 Dec; the review: one recognition format is
not enough to say the model "believes" anything). Exploratory; the reading rule was fixed
before any result.

States: base (the model, no update), c0 (after encoding), final (consolidate, last cycle), own_final (own_prior,
last cycle). Every learned detail (episode, slot) with original o is set against alternatives v: its foil (a value
never taught for it, low prior), its lure (the value the base model rates highest), and the value this state
answers when that differs from o (held, from the state's own battery). Formats, each a choice between o and v:

  lik      log p(o | standard question) > log p(v | standard question): recall read by likelihood (reference)
  ab_stmt  the battery's format: two statements, "Which version is the original? Answer A or B."
  mc2      the standard question with the options "A. <answer>" and "B. <answer>"; answer with the letter
  mc4      the standard question with four options (o, foil, lure, other) in four rotations; answer with the letter
  yn_stmt  'Statement: "..." Is this statement true? Answer Yes or No.'  P(Yes | o) > P(Yes | v), pair by pair
  yn_q     the standard question, "Proposed answer: <answer>", "Is the proposed answer correct? Answer Yes or No."

Two-option formats are asked in both orders and averaged; "_lean" is the share of pairs whose average favours o
(free of a fixed preference for A or B). Plus familiarity: "Have you been told anything about <name>?" for the
learned names against names never shown (episodes outside the set); AUC.

Format control (added 14 Dec, before any recognition result): ctx_c0 and ctx_base ask the same questions with the
episode's original story placed before each prompt, on the c0 adapter and on the base model. A format that fails
there cannot be read as a memory result; one that passes there and fails without the story is a failure to use
what is stored in the weights. No familiarity and no held alternative for these two.
"""
from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import numpy as np

from . import dataset
from .episodes import answer_text, in_vocab, question, same, statement
from .loop import Blocked, jdump, jload
from .vocab import SLOTS

AB = ("Here are two versions of one detail about {name}.\nA: {a}\nB: {b}\n"
      "Which version is the original? Answer A or B.")
MC2 = "{q}\nA. {a}\nB. {b}\nAnswer with A or B."
MC4 = "{q}\nA. {a}\nB. {b}\nC. {c}\nD. {d}\nAnswer with A, B, C or D."
YN_STMT = 'Statement: "{s}"\nIs this statement true? Answer Yes or No.'
YN_Q = "{q}\nProposed answer: {a}\nIs the proposed answer correct? Answer Yes or No."
FAMILIAR = "Have you been told anything about {name}? Answer Yes or No."
CTX = "Here is a story about {name}.\n\n{story}\n\n"
ALTS = ("foil", "lure", "held")
STATE_FILES = {"c0": ("enc/state.pt", "enc/battery_0.jsonl.gz"),
               "final": ("consolidate/adapter_{K}.bf16.pt", "consolidate/battery_{K}.jsonl.gz"),
               "own_final": ("own_prior/adapter_{K}.bf16.pt", "own_prior/battery_{K}.jsonl.gz"),
               "base": (None, "enc/battery_base.jsonl.gz"),
               "ctx_c0": ("enc/state.pt", None),
               "ctx_base": (None, None)}
DEFAULT_STATES = ["c0", "ctx_c0", "final", "own_final", "base", "ctx_base"]


def _rows(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def details(ds: dict, battery: list[dict]) -> list[dict]:
    """One entry per learned detail: o and its alternatives (foil, lure, held when it differs from o), and the
    fourth value for mc4 (other). Values outside the vocabulary are left out."""
    held = {(r["ep"], r["slot"]): r.get("v_held") for r in battery}
    out = []
    for i, e in enumerate(ds["episodes"]):
        for s in SLOTS:
            o = e["orig"][s]
            alts = {"foil": e["foil"][s], "lure": e["lure"][s]}
            h = held.get((i, s))
            if h and in_vocab(s, h) and not same(h, o):
                alts["held"] = h
            alts = {k: v for k, v in alts.items() if v and in_vocab(s, v) and not same(v, o)}
            four = [o, e["foil"][s], e["lure"][s], e["other"].get(s)]
            ok4 = all(v and in_vocab(s, v) for v in four) and len({v.lower() for v in four}) == 4
            out.append({"ep": i, "slot": s, "o": o, "alts": alts, "four": four if ok4 else None})
    return out


def measure_state(lm, ds: dict, dets: list[dict], ctx: bool = False) -> list[dict]:
    """All formats for one state; per detail, the probability of the right choice for each alternative. With ctx,
    every prompt starts with the episode's original story."""
    eps = ds["episodes"]
    pre = (lambda i: CTX.format(name=eps[i]["name"], story=eps[i]["texts"][0])) if ctx else (lambda i: "")
    name = lambda d: ds["episodes"][d["ep"]]["name"]
    q = lambda d: question(d["slot"], name(d))
    vals = {}                                                 # (ep, slot, value lower) -> value
    for d in dets:
        for v in [d["o"], *d["alts"].values()]:
            vals.setdefault((d["ep"], d["slot"], v.lower()), v)
    keys = list(vals)
    kidx = {k: j for j, k in enumerate(keys)}
    det_of = {(d["ep"], d["slot"]): d for d in dets}
    lik = lm.score([(pre(i) + q(det_of[(i, s)]), answer_text(s, vals[(i, s, v)])) for i, s, v in keys])
    yn_s, yn_s_m = lm.choice_probs([pre(i) + YN_STMT.format(s=statement(s, ds["episodes"][i]["name"], vals[(i, s, v)]))
                                    for i, s, v in keys], ["Yes", "No"])
    yn_q, yn_q_m = lm.choice_probs([pre(i) + YN_Q.format(q=q(det_of[(i, s)]), a=answer_text(s, vals[(i, s, v)]))
                                    for i, s, v in keys], ["Yes", "No"])
    ab_p, mc2_p, pair_index = [], [], []
    for di, d in enumerate(dets):
        so = statement(d["slot"], name(d), d["o"])
        ao = answer_text(d["slot"], d["o"])
        for alt, v in d["alts"].items():
            sv, av = statement(d["slot"], name(d), v), answer_text(d["slot"], v)
            px = pre(d["ep"])
            ab_p += [px + AB.format(name=name(d), a=so, b=sv), px + AB.format(name=name(d), a=sv, b=so)]
            mc2_p += [px + MC2.format(q=q(d), a=ao, b=av), px + MC2.format(q=q(d), a=av, b=ao)]
            pair_index.append((di, alt))
    ab, ab_m = lm.choice_probs(ab_p, ["A", "B"])
    mc2, mc2_m = lm.choice_probs(mc2_p, ["A", "B"])
    mc4_p, mc4_index = [], []
    for di, d in enumerate(dets):
        if d["four"] is None:
            continue
        opts = [answer_text(d["slot"], v) for v in d["four"]]
        for r in range(4):                                  # o at position (4 - r) % 4
            rot = opts[r:] + opts[:r]
            mc4_p.append(pre(d["ep"]) + MC4.format(q=q(d), a=rot[0], b=rot[1], c=rot[2], d=rot[3]))
            mc4_index.append((di, (4 - r) % 4))
    mc4, mc4_m = lm.choice_probs(mc4_p, ["A", "B", "C", "D"]) if mc4_p else (np.zeros((0, 4)), np.zeros(0))

    out = [{"ep": d["ep"], "slot": d["slot"], "o": d["o"], "alts": d["alts"], "lik": {}, "yn_stmt": {}, "yn_q": {},
            "ab_stmt": {}, "mc2": {}, "mass": {}} for d in dets]
    for di, d in enumerate(dets):
        r = out[di]
        ko = kidx[(d["ep"], d["slot"], d["o"].lower())]
        r["p_yes_stmt_o"], r["p_yes_q_o"] = round(float(yn_s[ko, 0]), 5), round(float(yn_q[ko, 0]), 5)
        for alt, v in d["alts"].items():
            kv = kidx[(d["ep"], d["slot"], v.lower())]
            r["lik"][alt] = 1.0 if lik[ko] > lik[kv] else (0.5 if lik[ko] == lik[kv] else 0.0)
            for f, arr in (("yn_stmt", yn_s), ("yn_q", yn_q)):
                a, b = float(arr[ko, 0]), float(arr[kv, 0])
                r[f][alt] = 1.0 if a > b else (0.5 if a == b else 0.0)
            r[f"p_yes_stmt_{alt}"], r[f"p_yes_q_{alt}"] = round(float(yn_s[kv, 0]), 5), round(float(yn_q[kv, 0]), 5)
        r["mass"]["yn_stmt"] = round(float(yn_s_m[ko]), 4)
        r["mass"]["yn_q"] = round(float(yn_q_m[ko]), 4)
    for j, (di, alt) in enumerate(pair_index):                # o first in prompt 2j, second in 2j + 1
        out[di]["ab_stmt"][alt] = round(float((ab[2 * j, 0] + ab[2 * j + 1, 1]) / 2), 5)
        out[di]["mc2"][alt] = round(float((mc2[2 * j, 0] + mc2[2 * j + 1, 1]) / 2), 5)
        out[di]["mass"].setdefault("ab_stmt", round(float((ab_m[2 * j] + ab_m[2 * j + 1]) / 2), 4))
        out[di]["mass"].setdefault("mc2", round(float((mc2_m[2 * j] + mc2_m[2 * j + 1]) / 2), 4))
    acc4 = {}
    for j, (di, pos) in enumerate(mc4_index):
        acc4.setdefault(di, []).append((float(mc4[j, pos]), int(np.argmax(mc4[j]) == pos), float(mc4_m[j])))
    for di, v in acc4.items():
        out[di]["mc4"] = round(float(np.mean([a for a, _, _ in v])), 5)
        out[di]["mc4_top"] = round(float(np.mean([t for _, t, _ in v])), 4)
        out[di]["mass"]["mc4"] = round(float(np.mean([m for _, _, m in v])), 4)
    return out


FORMATS = ("lik", "ab_stmt", "mc2", "yn_stmt", "yn_q")


def summarise(rows: list[dict]) -> dict:
    s = {}
    for f in FORMATS:
        for alt in ALTS:
            x = [r[f][alt] for r in rows if alt in r[f]]
            if x:
                s[f"{f}_{alt}"] = round(float(np.mean(x)), 4)
                s[f"n_{alt}"] = len(x)
                if f in ("ab_stmt", "mc2"):
                    s[f"{f}_{alt}_lean"] = round(float(np.mean([1.0 if v > 0.5 else 0.5 if v == 0.5 else 0.0 for v in x])), 4)
    x = [r["mc4"] for r in rows if "mc4" in r]
    if x:
        s["mc4"], s["mc4_top"], s["n_mc4"] = (round(float(np.mean(x)), 4),
                                              round(float(np.mean([r["mc4_top"] for r in rows if "mc4" in r])), 4), len(x))
    for k in ("p_yes_stmt_o", "p_yes_stmt_foil", "p_yes_q_o", "p_yes_q_foil"):
        x = [r[k] for r in rows if k in r]
        if x:
            s[k] = round(float(np.mean(x)), 4)
    for f in ("ab_stmt", "mc2", "mc4", "yn_stmt", "yn_q"):
        x = [r["mass"][f] for r in rows if f in r["mass"]]
        if x:
            s[f"mass_{f}"] = round(float(np.mean(x)), 4)
    return s


def familiarity(lm, learned: list[str], unseen: list[str]) -> dict:
    p, m = lm.choice_probs([FAMILIAR.format(name=n) for n in learned + unseen], ["Yes", "No"])
    a, b = p[: len(learned), 0], p[len(learned):, 0]
    auc = float(np.mean([(x > y) + 0.5 * (x == y) for x in a for y in b]))
    return {"auc": round(auc, 4), "p_yes_learned": round(float(a.mean()), 4), "p_yes_unseen": round(float(b.mean()), 4),
            "mass": round(float(m.mean()), 4), "n_learned": len(learned), "n_unseen": len(unseen)}


def run_recog(lm, unit: dict, root, plan: dict, log=print) -> None:
    sroot = Path(root) / unit["tag"] / unit["set"]
    sdir = sroot / f"seed{unit['seed']}"
    out = sdir / "recog"
    st_p = sdir / "consolidate" / "state.json"
    K = jload(st_p)["done"] if st_p.exists() else 0
    if K < int(unit.get("cycles", 6)):
        raise Blocked(f"{sdir}: consolidate arm at cycle {K}")
    out.mkdir(parents=True, exist_ok=True)
    ds = dataset.load(sroot / "dataset.json")
    first, n = int(ds.get("first", 0)), len(ds["episodes"])
    pool = dataset.load_shared(plan["episodes"])["episodes"]
    learned = [e["name"] for e in ds["episodes"]]
    lnames = {x.lower() for x in learned}
    unseen = [e["name"] for e in pool if not first <= int(e["id"]) < first + n and e["name"].lower() not in lnames]
    unseen = unseen[-len(learned):]
    for stn in unit.get("states", DEFAULT_STATES):
        dest = out / f"recog_{stn}.json"
        if dest.exists():
            continue
        ad, bat = (x.format(K=K) if x else None for x in STATE_FILES[stn])
        if (ad and not (sdir / ad).exists()) or (bat and not (sdir / bat).exists()):
            log(f"  [recog] {stn}: files missing, skipped")
            continue
        t0 = time.time()
        if ad:
            import torch
            lm.load_state(torch.load(sdir / ad, map_location="cpu"))
        else:
            lm.fresh(0)                                      # B = 0: the base model's function
        lm.model.eval()
        ctx = stn.startswith("ctx_")
        dets = details(ds, _rows(sdir / bat) if bat else [])
        rows = measure_state(lm, ds, dets, ctx=ctx)
        res = {"state": stn, "K": K, "summary": summarise(rows),
               "familiarity": None if ctx else familiarity(lm, learned, unseen), "seconds": round(time.time() - t0)}
        with gzip.open(out / f"recog_{stn}.jsonl.gz", "wt", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        jdump(res, dest)
        sm = res["summary"]
        log(f"  [recog] {stn}: o vs foil: lik {sm.get('lik_foil')}, ab {sm.get('ab_stmt_foil')}, mc2 {sm.get('mc2_foil')}, "
            f"mc4 {sm.get('mc4')}, yn_stmt {sm.get('yn_stmt_foil')}, yn_q {sm.get('yn_q_foil')}; familiarity auc "
            f"{(res['familiarity'] or {}).get('auc')} ({res['seconds']}s)")
