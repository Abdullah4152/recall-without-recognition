"""Can verification be taught? (folder `vtrain`)     -> results/numbers_practice.json

    python src/practice.py
Each saved model of the paired design practised for three passes on two thirds of the people and six of eight details. Scores: mean of the 16 two-way
prompts, true value against the foil or the lure, in four cells (practised or new people x practised or new details). The same cells of the same
models before practice come from `retest`. Bootstrap over people; a person's seeds, facts and prompts stay together. No GPU.
"""
import gzip
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results/tests"
MS, CONDS = ("gemma-3-4b-it", "qwen3-8b", "gemma-3-12b-it"), ("before", "recall_only", "shuffled", "yes_no", "all_formats")
CELLS = {(1, 1): "practised people, practised details", (1, 0): "practised people, new details", (0, 1): "new people, practised details", (0, 0): "new people, new details"}
FAM, B = {"yn_stmt": "yn", "yn_q": "yn", "ab": "choice", "mc2": "choice"}, 4000
J = lambda p: json.loads(p.read_text(encoding="utf-8"))
win = lambda a, b: 1. if a > b else .5 if a == b else 0.


def rows(p):
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def score(r, w):
    """One fact: (mean over the 16 prompts, over the 8 yes/no prompts, over the 8 choice prompts) against w = foil or lure"""
    o = defaultdict(list)
    for k, v in r["r"].items():
        f = k.split("|")[1]
        if f in FAM and w in v:
            o[FAM[f]].append(win(np.mean(v[w]), .5) if FAM[f] == "choice" else win(v["o"], v[w]))
    return [np.mean(o["yn"] + o["choice"]), np.mean(o["yn"]), np.mean(o["choice"]) if o["choice"] else np.nan]


def one(args):
    m, c, s = args
    tr = J(R / "vtrain" / m / f"recall_only_seed{s}" / "train.json")                     # the split depends on the seed only
    P, S = set(tr["practised_people"]), set(tr["practised_details"])
    d = R / "retest" / m / f"seed{s}" if c == "before" else R / "vtrain" / m / f"{c}_seed{s}"
    out, yes = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
    for r in rows(d / "plain.jsonl.gz"):
        cell = (int(r["gid"] in P), int(r["slot"] in S))
        for w in ("foil", "lure"):
            for n, x in zip(("all", "yn", "choice"), score(r, w)):
                out[(cell, w, n)][r["gid"]].append(x)
        y = [v for k, v in r["r"].items() if k.split("|")[1] in ("yn_stmt", "yn_q")]
        yes[cell]["true"][0:0], yes[cell]["true"].append(np.mean([v["o"] for v in y])), yes[cell]["foil"].append(np.mean([v["foil"] for v in y]))
    g = [score(r, "foil")[0] for r in rows(d / "general.jsonl.gz")] if (d / "general.jsonl.gz").exists() else []
    un = [np.mean([win(v["o"], v["foil"]) for v in r["r"].values()]) for r in rows(d / "unseen.jsonl.gz")] if c != "before" else []
    return m, c, s, {k: {g_: float(np.mean(x)) for g_, x in v.items()} for k, v in out.items()}, {k: {a: float(np.mean(b)) for a, b in v.items()} for k, v in yes.items()}, \
        {"recall": J(d / "recall.json")["wording3"] if (d / "recall.json").exists() else None, "known": float(np.mean(g)) if g else None, "unseen": float(np.mean(un)) if un else None}


def boot(per):
    """per: person -> values of the seeds in which the person is in this cell"""
    m = np.array([np.mean(v) for _, v in sorted(per.items())])
    b = m[np.random.default_rng(0).integers(0, len(m), (B, len(m)))].mean(1)
    return [round(float(x), 4) for x in (m.mean(), *np.percentile(b, [2.5, 97.5]))]


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        res = list(pool.map(one, [(m, c, s) for m in MS for c in CONDS for s in (1, 2, 3)]))
    X = {(m, c, s): (sc, y, o) for m, c, s, sc, y, o in res}
    out = {"scores": {}, "differences": {}, "other": {}}
    for m in MS:
        for c in CONDS:
            out["other"].setdefault(m, {})[c] = {k: [X[m, c, s][2][k] for s in (1, 2, 3)] for k in ("recall", "known", "unseen")}
            for cell, cn in CELLS.items():
                e = out["scores"].setdefault(m, {}).setdefault(c, {})[cn] = {}
                for w in ("foil", "lure"):
                    for n in ("all", "yn", "choice"):
                        per = defaultdict(list)
                        for s in (1, 2, 3):
                            for g, x in X[m, c, s][0][(cell, w, n)].items():
                                per[g].append(x)
                        e[f"{w}_{n}"] = boot(per)
                e["seeds"] = [round(float(np.mean(list(X[m, c, s][0][(cell, "foil", "all")].values()))), 3) for s in (1, 2, 3)]
                e["yes_true"], e["yes_foil"] = (round(float(np.mean([X[m, c, s][1][cell][a] for s in (1, 2, 3)])), 3) for a in ("true", "foil"))
        for a, b in (("yes_no", "shuffled"), ("all_formats", "recall_only"), ("yes_no", "before"), ("all_formats", "before"), ("shuffled", "before"), ("recall_only", "before")):
            for cell, cn in CELLS.items():
                for w in ("foil", "lure"):
                    per = defaultdict(list)                                                  # same person, same seed, same facts in both
                    for s in (1, 2, 3):
                        A_, B_ = X[m, a, s][0][(cell, w, "all")], X[m, b, s][0][(cell, w, "all")]
                        for g in A_:
                            per[g].append(A_[g] - B_[g])
                    out["differences"].setdefault(m, {}).setdefault(f"{a} - {b}", {}).setdefault(cn, {})[w] = boot(per)
    (ROOT / "results/numbers_practice.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    f = lambda x: f"{x[0]:.3f} [{x[1]:.3f},{x[2]:.3f}]"
    for m in MS:
        print("##", m)
        for cn in CELLS.values():
            print("  ", cn)
            for c in CONDS:
                e = out["scores"][m][c][cn]
                print(f"      {c:12s} foil {f(e['foil_all'])} lure {f(e['lure_all'])} | yn {e['foil_yn'][0]:.2f} choice {e['foil_choice'][0]:.2f} | seeds {e['seeds']} | yes {e['yes_true']:.2f}/{e['yes_foil']:.2f}")
        for c in CONDS:
            print("   other", c, {k: [None if x is None else round(x, 3) for x in v] for k, v in out["other"][m][c].items()})
        for k, v in out["differences"][m].items():
            print("   diff", k, {cn: f(x["foil"]) for cn, x in v.items() if cn.startswith("new people")})
