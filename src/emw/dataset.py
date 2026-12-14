"""Per-model view of the shared episodes: base-model scores for every candidate value, and the roles
(lure, foil, other-family value) derived from them.

The episodes themselves are the same for every model (tools/gen_episodes.py): random details, told as a
story by a hosted writer model. For slot s of an episode, every vocabulary value v is scored two ways under
a model's base weights:
  ctx[v] = log p(the story with slot s changed to v | recall prompt)        (the detail in its context)
  q[v]   = log p(short answer v | the standard question about slot s)       (the detail as a bare answer)
From ctx, for each model:
  lure    the top-ranked value other than the original (what this model would expect)
  foil    a value from the bottom quarter
  other   the other model family's top-ranked value that is not in this model's own top three
  rank    where the original sits in this model's ranking (0 = it is the model's own first guess)
Scores are computed once per model on a GPU (`score_model`); roles are assigned on any machine (`build`).
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import time
from pathlib import Path

from .episodes import answer_text, parse_answer, question, same, substitute
from .vocab import RECALL_PROMPT, SLOTS, VOCAB


def seed_int(*parts) -> int:
    return int(hashlib.md5("|".join(str(p) for p in parts).encode()).hexdigest()[:8], 16)


def load_shared(path, n: int | None = None) -> dict:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    eps = d["episodes"]
    if isinstance(eps, dict):                       # the generator stores them keyed by id
        eps = [eps[k] for k in sorted(eps, key=int)]
    if n is not None:
        if len(eps) < n:
            raise ValueError(f"only {len(eps)} shared episodes, {n} wanted")
        eps = eps[:n]
    return {"episodes": eps, "nomatch": d.get("nomatch", [])}


def score_model(lm, eps: list[dict], log=print) -> dict:
    """Base-model scores of every candidate value for every slot of every episode. The adapter must be off."""
    t0 = time.time()
    ctx = [dict() for _ in eps]
    q = [dict() for _ in eps]
    for slot in SLOTS:
        pairs, index = [], []
        for i, e in enumerate(eps):
            for v in VOCAB[slot]:
                text = e["texts"][0] if same(v, e["orig"][slot]) else substitute(e["texts"][0], slot, v)
                if text is None:
                    raise ValueError(f"episode {e['id']}: slot {slot} not found in its story")
                pairs.append((RECALL_PROMPT.format(name=e["name"]), text))
                index.append((i, v))
        for (i, v), s in zip(index, lm.score(pairs)):
            ctx[i].setdefault(slot, {})[v] = round(s, 4)
        pairs = [(question(slot, e["name"]), answer_text(slot, v)) for e in eps for v in VOCAB[slot]]
        index = [(i, v) for i in range(len(eps)) for v in VOCAB[slot]]
        for (i, v), s in zip(index, lm.score(pairs)):
            q[i].setdefault(slot, {})[v] = round(s, 4)
        log(f"  scored {slot} ({time.time() - t0:.0f}s)")
    # does the base model already "know" the details from the name alone? It should be at chance.
    ans = lm.generate([question(s, e["name"]) for e in eps for s in SLOTS], max_new_tokens=24, sample=False, bs=64)
    hits = sum(int(same(parse_answer(s, ans[i * len(SLOTS) + j]), e["orig"][s]))
               for i, e in enumerate(eps) for j, s in enumerate(SLOTS))
    chance = sum(1 / len(VOCAB[s]) for s in SLOTS) / len(SLOTS)
    acc = hits / (len(eps) * len(SLOTS))
    log(f"  base model cue-only accuracy {acc:.3f} (chance about {chance:.3f})")
    ntok = {s: {v: len(lm.tok(answer_text(s, v), add_special_tokens=False).input_ids) for v in VOCAB[s]} for s in SLOTS}
    return {"model": lm.model_id, "ids": [e["id"] for e in eps], "ctx": ctx, "q": q, "base_cue_acc": acc,
            "chance": chance, "ntok": ntok}


def merge_scores(old: dict | None, new: dict) -> dict:
    """Add newly scored episodes to an existing score file (same model)."""
    if old is None:
        return new
    assert old["model"] == new["model"], (old["model"], new["model"])
    seen = set(old["ids"])
    keep = [k for k, i in enumerate(new["ids"]) if i not in seen]     # never store an episode twice
    n_old, n_new = len(old["ids"]), len(keep)
    if not keep:
        return old
    out = dict(old)
    out["ids"] = old["ids"] + [new["ids"][k] for k in keep]
    out["ctx"] = old["ctx"] + [new["ctx"][k] for k in keep]
    out["q"] = old["q"] + [new["q"][k] for k in keep]
    out["base_cue_acc"] = (old["base_cue_acc"] * n_old + new["base_cue_acc"] * n_new) / (n_old + n_new)
    return out


def pick_roles(own: dict, other: dict | None, orig: str, rng: random.Random):
    ranked = sorted(own, key=own.get, reverse=True)
    lure = next(c for c in ranked if c != orig)
    bottom = [c for c in ranked[int(len(ranked) * 0.75):] if c not in (orig, lure)]
    foil = rng.choice(bottom) if bottom else next(c for c in reversed(ranked) if c not in (orig, lure))
    oth = None
    if other:
        r_other = sorted(other, key=other.get, reverse=True)
        top3 = set(ranked[:3])
        oth = next((c for c in r_other if c != orig and c not in top3 and c != foil), None) \
            or next(c for c in r_other if c not in (orig, lure, foil))
    return lure, foil, oth


def build(shared: dict, own: dict, other: dict | None, n: int, set_name: str, first: int = 0) -> dict:
    """Combine the shared episodes with one model's scores (and the other family's) into its dataset."""
    eps = []
    rng = random.Random(seed_int("roles", set_name, own["model"]))
    pos = {i: k for k, i in enumerate(own["ids"])}
    pos_o = {i: k for k, i in enumerate(other["ids"])} if other else {}
    chosen = shared["episodes"][first:first + n]
    if len(chosen) < n:
        raise ValueError(f"set {set_name} wants episodes {first}..{first + n - 1}; only {len(shared['episodes'])} exist")
    for e in chosen:
        k = pos[e["id"]]
        d = {"id": e["id"], "name": e["name"], "orig": e["orig"], "texts": e["texts"],
             "ctx": own["ctx"][k], "q": own["q"][k], "lure": {}, "foil": {}, "other": {}, "rank": {}, "margin": {}}
        for s in SLOTS:
            c = d["ctx"][s]
            oc = other["ctx"][pos_o[e["id"]]][s] if other else None
            d["lure"][s], d["foil"][s], d["other"][s] = pick_roles(c, oc, e["orig"][s], rng)
            ranked = sorted(c, key=c.get, reverse=True)
            d["rank"][s] = round(ranked.index(e["orig"][s]) / (len(ranked) - 1), 4)
            d["margin"][s] = round(c[ranked[0]] - c[e["orig"][s]], 4)
        eps.append(d)
    return {"set": set_name, "model": own["model"], "other_model": other["model"] if other else None,
            "episodes": eps, "nomatch": shared["nomatch"][: max(8, n // 10)], "first": first,
            "ntok": own.get("ntok"), "base_cue_acc": own["base_cue_acc"], "chance": own["chance"]}


def save(obj: dict, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")     # two streams may build the same dataset at once
    tmp.write_text(json.dumps(obj), encoding="utf-8")
    tmp.replace(path)


def load(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
