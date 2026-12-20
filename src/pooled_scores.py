"""Pooled scores of the paired design (exploratory, no GPU): intervals over people for the mean of all formats and
wordings, verification of only those facts that the model recalled, a vote over all prompts, and what the models write
when they are asked to write down what they remember.

    python src/pooled_scores.py      -> results/numbers_extra.json
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from emw.episodes import values_named  # noqa: E402

RES, OLD = ROOT / "results/tests/retest", ROOT / "results/runs"
TWO, rng = ("yn_stmt", "yn_q", "ab", "mc2"), np.random.default_rng(0)
low = lambda x: str(x).strip().lower()


def rows(p):
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def win(a, b):
    return 1. if a > b else .5 if a == b else 0.


def logit(p):
    p = min(max(p, 1e-5), 1 - 1e-5)
    return float(np.log(p / (1 - p)))


def one(d, fmt, alt="foil"):
    """(right or not, signed evidence for the true value) of one fact in one prompt."""
    if fmt in ("ab", "mc2"):
        return win(np.mean(d[alt]), .5), (logit(d[alt][0]) + logit(d[alt][1])) / 2
    return win(d["o"], d[alt]), logit(d["o"]) - logit(d[alt])


def boot(x, g, n=2000):
    """Mean and 95% interval; people (g) are resampled, all their facts and seeds stay together."""
    x, g = np.asarray(x, float), np.asarray(g)
    ids = np.unique(g)
    s, c = np.array([x[g == i].sum() for i in ids]), np.array([(g == i).sum() for i in ids])
    k = rng.integers(0, len(ids), (n, len(ids)))
    b = s[k].sum(1) / c[k].sum(1)
    return [round(float(x.mean()), 4), *np.round(np.percentile(b, [2.5, 97.5]), 4).tolist()], len(x)


out = {}
for m in ("gemma-3-4b-it", "qwen3-8b", "gemma-3-12b-it"):
    R = {}
    seeds = [s for s in (1, 2, 3) if (RES / m / f"seed{s}" / "plain.jsonl.gz").exists()]
    if len(seeds) < 3:
        continue
    for cond in ("plain", "story"):
        A, B, V, G, OK = [], [], [], [], []
        for s in seeds:
            ok = {(r["ep"], r["slot"]): r["ok_heldout"] for r in rows(OLD / m / "B" / f"seed{s}" / "enc" / "battery_0.jsonl.gz")}
            for r in rows(RES / m / f"seed{s}" / f"{cond}.jsonl.gz"):
                f = [one(d, k.split("|")[1]) for k, d in r["r"].items() if k.split("|")[1] in TWO]
                A.append(np.mean([x[0] for x in f])); V.append(win(np.mean([x[1] for x in f]), 0)); G.append(r["gid"])
                B.append(np.mean([one(d, k.split("|")[1], "lure")[0] for k, d in r["r"].items() if k.split("|")[1] in TWO]))
                OK.append(ok[(r["gid"], r["slot"])])
        A, B, V, G, OK = map(np.array, (A, B, V, G, OK))
        R[cond] = {"prompts": len(f), "mean of all prompts, vs foil": boot(A, G), "mean of all prompts, vs lure": boot(B, G),
                   "vote over all prompts": boot(V, G), "only recalled facts": boot(A[OK == 1], G[OK == 1]),
                   "vote, only recalled facts": boot(V[OK == 1], G[OK == 1]),
                   "facts not recalled": boot(A[OK == 0], G[OK == 0]),
                   "by seed": [round(float(A[i::1][j * len(A) // len(seeds):(j + 1) * len(A) // len(seeds)].mean()), 4) for i in (0,) for j in range(len(seeds))]}
    # what the model writes before its verdict
    W = {k: [] for k in ("true|o", "true|foil", "foil|o", "foil|foil", "other|o", "other|foil", "none|o", "none|foil")}
    g, ns, verd, pairs, true_o, true_f, g_all = [], 0, 0, 0, [], [], []
    for s in seeds:
        p = RES / m / f"seed{s}" / "reason.jsonl.gz"
        if not p.exists():
            continue
        ns += 1
        for r in rows(p):
            d = r["r"]["plain|reason|0"]
            pairs += 1
            verd += (d.get("o") is not None) + (d.get("foil") is not None)
            true_o.append(d["names_o_o"]); true_f.append(d["names_o_foil"]); g_all.append(r["gid"])
            if "text_o" not in d:                               # the first version of the code kept the texts of a part of the facts only
                continue
            g.append(r["gid"])
            for shown in ("o", "foil"):
                t = d[f"text_{shown}"]
                n = {low(x) for x in values_named(t, r["slot"])}
                W[f"true|{shown}"].append(low(r["o"]) in n); W[f"foil|{shown}"].append(low(r["foil"]) in n)
                W[f"other|{shown}"].append(bool(n - {low(r["o"]), low(r["foil"])})); W[f"none|{shown}"].append(not n)
    if ns:
        R["writes"] = {"seeds": ns, "answers": 2 * pairs, "with a verdict": verd, "all answers: names the true value, shown the true statement": boot(true_o, g_all)[0],
                       "all answers: names the true value, shown the wrong statement": boot(true_f, g_all)[0], "facts with saved texts": len(g), **{f"names {k.split('|')[0]} value, shown the {'true' if k.endswith('|o') else 'wrong'} statement": boot(v, g)[0] for k, v in W.items()}}
    out[m] = R
(ROOT / "results" / "numbers_extra.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
