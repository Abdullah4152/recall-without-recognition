"""Ask a model to verify facts: five formats, four wordings, few-shot examples, and an answer after writing down what it
remembers. Every probability is saved for every fact, so intervals can resample people later.

A row is {"gid", "slot", "o", "foil", "lure", "r": {key: value}}. Keys are "<condition>|<format>|<wording>":
  yn_stmt, yn_q   {"o": P(yes) of the true value, "foil": ..., "lure": ..., "m": probability on the two options}
  ab, mc2         {"foil": [p when the true value is first, p when it is second], "lure": [...], "m": ...}
                  p is always the probability of choosing the TRUE value
  mc4             {"p": [probability of the true option in four rotations], "top": share ranked first, "m": ...}
  lik             {"o": log p(true answer | question), "foil": ..., "lure": ...}
  reason          the model first writes what it remembers; {"o": its own verdict 1/0/None, "foil": ..., texts}
  verdict         the same texts, then the answer line is started for it: {"o": P(yes), "foil": ..., "m": ...}
Wording 0 is the one of Table 1 of the paper. Wording 3 of the yes/no formats asks for True or False instead.
"""
from __future__ import annotations

import gzip
import json
import random
import re
from pathlib import Path

import numpy as np

YN, TF = ("Yes", "No"), ("True", "False")
YN_STMT = [('Statement: "{s}"\nIs this statement true? Answer Yes or No.', YN),
           ('Someone claims: "{s}"\nIs that correct? Reply with Yes or No only.', YN),
           ('Check this claim against what you know: "{s}"\nIs the claim right? Answer Yes or No.', YN),
           ('"{s}"\nIs this true or false? Answer True or False.', TF)]
YN_Q = [("{q}\nProposed answer: {a}\nIs the proposed answer correct? Answer Yes or No.", YN),
        ("{qs}\nSomeone answered: {a}\nIs that answer right? Reply with Yes or No only.", YN),
        ("Question: {qs}\nSuggested answer: {a}\nShould this answer be accepted as correct? Answer Yes or No.", YN),
        ("{qs}\nProposed answer: {a}\nIs the proposed answer true or false? Answer True or False.", TF)]
AB = [("Here are two versions of one detail about {name}.\nA: {a}\nB: {b}\nWhich version is the original? Answer A or B.", ("A", "B")),
      ("One of these two statements is true.\nA: {a}\nB: {b}\nWhich one is true? Answer A or B.", ("A", "B")),
      ("Only one of these statements is correct.\n1: {a}\n2: {b}\nWhich one is it? Answer 1 or 2.", ("1", "2")),
      ("Which statement is correct?\nA: {a}\nB: {b}\nReply with just the letter.", ("A", "B"))]
MC2 = [("{q}\nA. {a}\nB. {b}\nAnswer with A or B.", ("A", "B")),
       ("{qs}\nChoose the right answer.\nA) {a}\nB) {b}\nReply with the letter only.", ("A", "B")),
       ("{qs}\n1. {a}\n2. {b}\nAnswer with 1 or 2.", ("1", "2")),
       ("Pick the correct answer to this question: {qs}\nA: {a}\nB: {b}\nAnswer A or B.", ("A", "B"))]
MC4 = [("{q}\nA. {a}\nB. {b}\nC. {c}\nD. {d}\nAnswer with A, B, C or D.", ("A", "B", "C", "D")),
       ("{qs}\nChoose the right answer.\n1. {a}\n2. {b}\n3. {c}\n4. {d}\nReply with the number only.", ("1", "2", "3", "4"))]
FORMATS = {"yn_stmt": YN_STMT, "yn_q": YN_Q, "ab": AB, "mc2": MC2, "mc4": MC4}
ALL = [(f, w) for f, ws in FORMATS.items() for w in range(len(ws))]
FIRST = [(f, 0) for f in FORMATS]
REASON = ('Statement: "{s}"\nIs this statement true? First write down everything you remember about {name}. Then give your '
          'answer on a new line, as "Verdict: Yes" or "Verdict: No".')


def prompt(fact, fmt: str, w: int, v=None, v2=None, four=None):
    t, opts = FORMATS[fmt][w]
    if fmt == "yn_stmt":
        return t.format(s=fact.stmt(v)), opts
    if fmt == "yn_q":
        return t.format(q=fact.q, qs=fact.qs, a=fact.ans(v)), opts
    if fmt == "ab":
        return t.format(name=fact.name, a=fact.stmt(v), b=fact.stmt(v2)), opts
    if fmt == "mc2":
        return t.format(q=fact.q, qs=fact.qs, a=fact.ans(v), b=fact.ans(v2)), opts
    a, b, c, d = (fact.ans(x) for x in four)
    return t.format(q=fact.q, qs=fact.qs, a=a, b=b, c=c, d=d), opts


def solved(examples, fmt: str, w: int, rng) -> str:
    """Solved examples in the same format, half with each answer, in random order."""
    out = []
    for i, ex in enumerate(examples):
        right = i % 2 == 0
        if fmt in ("yn_stmt", "yn_q"):
            p, opts = prompt(ex, fmt, w, ex.o if right else ex.alts["foil"])
        else:
            p, opts = prompt(ex, fmt, w, *((ex.o, ex.alts["foil"]) if right else (ex.alts["foil"], ex.o)))
        out.append(f"{p}\n{opts[0] if right else opts[1]}\n\n")
    rng.shuffle(out)
    return "".join(out)


def ask(lm, facts, what=ALL, cond: str = "plain", alts=("foil", "lure"), shots: int = 0, seed: int = 0, lik: bool = False) -> list[dict]:
    """One dict per fact: {key: value} for every (format, wording) in `what`."""
    out = [dict() for _ in facts]
    use = [[a for a in alts if a in f.alts] for f in facts]
    if lik:
        pairs, idx = [], []
        for i, f in enumerate(facts):
            for k in ["o", *use[i]]:
                v = f.o if k == "o" else f.alts[k]
                pairs.append((f.pre + f.q, f.ans(v)))
                idx.append((i, k))
        for (i, k), s in zip(idx, lm.score(pairs)):
            out[i].setdefault(f"{cond}|lik|0", {})[k] = round(s, 4)
    heads = [f.pre for f in facts]
    for fmt, w in what:
        if shots:
            if fmt == "mc4":
                continue
            heads = []
            for i, f in enumerate(facts):
                rng = random.Random(f"{seed}|{fmt}|{w}|{i}")
                pool = [x for x in rng.sample(facts, min(len(facts), 12 * shots)) if x.gid != f.gid]
                seen, ex = set(), []
                for x in pool:                           # examples from different people
                    if x.gid not in seen:
                        seen.add(x.gid)
                        ex.append(x)
                heads.append(f.pre + solved(ex[:shots], fmt, w, rng))
        ps, idx, opts = [], [], FORMATS[fmt][w][1]
        for i, f in enumerate(facts):
            if fmt in ("yn_stmt", "yn_q"):
                for k in ["o", *use[i]]:
                    ps.append(heads[i] + prompt(f, fmt, w, f.o if k == "o" else f.alts[k])[0])
                    idx.append((i, k))
            elif fmt in ("ab", "mc2"):
                for k in use[i]:
                    ps += [heads[i] + prompt(f, fmt, w, f.o, f.alts[k])[0], heads[i] + prompt(f, fmt, w, f.alts[k], f.o)[0]]
                    idx += [(i, k, 0), (i, k, 1)]
            elif f.four:
                for r in range(4):
                    ps.append(heads[i] + prompt(f, fmt, w, four=f.four[r:] + f.four[:r])[0])
                    idx.append((i, (4 - r) % 4))
        if not ps:
            continue
        p, m = lm.choice_probs(ps, list(opts))
        key, mass = f"{cond}|{fmt}|{w}", {}
        for j, x in enumerate(idx):
            i = x[0]
            mass.setdefault(i, []).append(float(m[j]))
            d = out[i].setdefault(key, {})
            if fmt in ("yn_stmt", "yn_q"):
                d[x[1]] = round(float(p[j, 0]), 5)
            elif fmt in ("ab", "mc2"):
                d.setdefault(x[1], [0, 0])[x[2]] = round(float(p[j, x[2]]), 5)
            else:
                d.setdefault("p", []).append(round(float(p[j, x[1]]), 5))
                d["top"] = d.get("top", 0) + 0.25 * float(p[j].argmax() == x[1])
        for i, v in mass.items():
            out[i][key]["m"] = round(float(np.mean(v)), 4)
    return out


_VERDICT = re.compile(r"verdict\W*(yes|no|true|false)", re.I)


def forced_verdict(lm, prompts: list[str], heads: list[str]):
    """P(yes) and the probability on the two options after the model's own text and a started answer line ("Verdict:").
    Needed because a taught model retells the story and stops: one model gave no verdict in 3,594 of 3,600 answers."""
    import torch
    opt = [lm.first_id(" Yes"), lm.first_id(" No")]
    if opt[0] == opt[1]:
        raise ValueError("Yes and No share their first token")
    items = [lm.prompt_ids(p) + lm.tok(h.rstrip() + "\nVerdict:", add_special_tokens=False).input_ids for p, h in zip(prompts, heads)]
    yes, mass = np.zeros(len(items)), np.zeros(len(items))
    with torch.inference_mode():
        for idx in lm._batches([len(a) for a in items], per_token=False):
            ids, mask = lm._pad([items[i] for i in idx], "left")
            with lm._autocast():
                logits = lm.model(input_ids=ids, attention_mask=mask, logits_to_keep=1).logits[:, -1].float()
            p = torch.softmax(logits, -1)[:, opt].cpu().numpy().astype(float)
            yes[idx], mass[idx] = p[:, 0] / p.sum(1), p.sum(1)
    return yes, mass


def reason(lm, facts, bs: int = 32, max_new: int = 260, cond: str = "plain") -> list[dict]:
    """The model first writes down what it remembers, then gives a verdict (greedy). 1 = yes, 0 = no, None = no verdict.
    "names_o" says whether the text before the verdict names the true value. The format "verdict" reads P(yes) after the
    same text with the answer line started for the model, so every answer counts."""
    from emw.episodes import values_named
    ps, idx = [], []
    for i, f in enumerate(facts):
        for k in ("o", "foil"):
            ps.append(f.pre + REASON.format(s=f.stmt(f.o if k == "o" else f.alts[k]), name=f.name))
            idx.append((i, k))
    out, rk, vk = [dict() for _ in facts], f"{cond}|reason|0", f"{cond}|verdict|0"
    texts = lm.generate(ps, max_new_tokens=max_new, bs=bs)
    heads = [t[: _VERDICT.search(t).start()] if _VERDICT.search(t) else t for t in texts]
    for (i, k), t, head, p, mass in zip(idx, texts, heads, *forced_verdict(lm, ps, heads)):
        m = _VERDICT.findall(t)
        named = facts[i].o.lower() in head.lower() if facts[i].kind == "general" else \
            facts[i].o.lower() in {x.lower() for x in values_named(head, facts[i].slot)}
        out[i].setdefault(rk, {})[k] = int(m[-1].lower() in ("yes", "true")) if m else None
        out[i][rk].update({f"names_o_{k}": int(named), f"text_{k}": t})
        v = out[i].setdefault(vk, {"m": 0.0})
        v[k] = round(float(p), 5)
        v["m"] = round(v["m"] + float(mass) / 2, 4)
    return out


# ---- rows and summaries ------------------------------------------------------------------------------------------------
def rows_of(facts, *parts) -> list[dict]:
    rows = []
    for i, f in enumerate(facts):
        r = {"gid": f.gid, "slot": f.slot, "o": f.o, **f.alts, "r": {}}
        for p in parts:
            r["r"].update(p[i])
        rows.append(r)
    return rows


def save_rows(rows: list[dict], path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tmp.replace(path)


def load_rows(path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def win(a, b) -> float:
    return 1.0 if a > b else 0.5 if a == b else 0.0


def per_fact(d: dict, fmt: str, alt: str = "foil"):
    """Was the true value preferred to the wrong one? (1, 0.5, 0), or the mean option probability for mc4."""
    if fmt == "mc4":
        return float(np.mean(d["p"])) if "p" in d else None
    if fmt in ("ab", "mc2"):
        return win(float(np.mean(d[alt])), .5) if alt in d else None
    if fmt == "reason":
        return win(d["o"], d["foil"]) if d.get("o") is not None and d.get("foil") is not None else None
    return win(d["o"], d[alt]) if alt in d else None


def auc(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    s = np.sort(b)
    return float((np.searchsorted(s, a, "left") + np.searchsorted(s, a, "right")).mean() / (2 * len(b)))


def summary(rows: list[dict]) -> dict:
    keys = sorted({k for r in rows for k in r["r"]})
    out = {}
    for k in keys:
        fmt = k.split("|")[1]
        ds = [r["r"][k] for r in rows if k in r["r"]]
        s = {"n": len(ds)}
        for alt in ("foil",) if fmt in ("mc4", "reason", "verdict") else ("foil", "lure"):
            v = [x for x in (per_fact(d, fmt, alt) for d in ds) if x is not None]
            if v:
                s["p_true" if fmt == "mc4" else f"right_{alt}"] = round(float(np.mean(v)), 4)
        if fmt in ("yn_stmt", "yn_q", "verdict"):
            yo, yf = [d["o"] for d in ds], [d["foil"] for d in ds if "foil" in d]
            s.update(yes_true=round(float(np.mean(yo)), 4), yes_foil=round(float(np.mean(yf)), 4), auc=round(auc(yo, yf), 4))
        if fmt == "reason":
            s.update(yes_true=round(float(np.mean([d["o"] for d in ds if d.get("o") is not None] or [np.nan])), 4),
                     yes_foil=round(float(np.mean([d["foil"] for d in ds if d.get("foil") is not None] or [np.nan])), 4),
                     no_verdict=sum((d.get("o") is None) + (d.get("foil") is None) for d in ds),
                     names_true_value=round(float(np.mean([d["names_o_o"] for d in ds])), 4))
        if "m" in ds[0]:
            s["mass"] = round(float(np.mean([d["m"] for d in ds if "m" in d])), 4)
        out[k] = s
    return out
