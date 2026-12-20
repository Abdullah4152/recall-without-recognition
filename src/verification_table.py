"""Every verification test in one table, with 95% intervals over people. CPU only.

    python src/verification_table.py TESTS_DIR OUT_DIR [retest inject ...]        -> verification.csv, verification.txt, recall.csv

Name one or more folders of TESTS_DIR to do only these (retest: under a minute; all of them: well over an hour, mostly for the new-people runs).
Runs that share the same people (retest, verdict, dose, vtrain) are averaged per person first and people are resampled.
Runs with new people per seed (inject) resample sets of people, and people within a set.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from checks import verify as V

B, ONLY = 4000, set()


def interval(by_run: dict, shared: bool, rng) -> tuple[float, float, float, int]:
    """by_run: run -> {person: [values]}. Returns mean, low, high, number of different people."""
    if shared:
        per = defaultdict(list)
        for d in by_run.values():
            for g, v in d.items():
                per[g].append(np.mean(v))
        m = np.array([np.mean(v) for v in per.values()])
        b = m[rng.integers(0, len(m), (B, len(m)))].mean(1)
        return float(m.mean()), *np.percentile(b, (2.5, 97.5)), len(m)
    runs = [np.array([np.mean(v) for v in d.values()]) for d in by_run.values()]
    b = []
    for _ in range(B):
        pick = rng.integers(0, len(runs), len(runs))
        b.append(np.mean([runs[i][rng.integers(0, len(runs[i]), len(runs[i]))].mean() for i in pick]))
    return float(np.mean([r.mean() for r in runs])), *np.percentile(b, (2.5, 97.5)), sum(map(len, runs))


def collect(root: Path) -> dict:
    """(experiment, model, state, test file) -> [(run, rows)]"""
    out = defaultdict(list)
    for f in sorted(root.rglob("*.jsonl.gz")):
        p = f.relative_to(root).parts
        if ONLY and p[0] not in ONLY:
            continue
        test = f.name.replace(".jsonl.gz", "")
        if p[0] == "retest":
            key, run = ("retest", p[1], "untrained" if p[2] == "untrained" else "taught", test), p[2]
        elif p[0] == "verdict":
            key, run = ("writes first", p[1], "untrained" if p[2] == "untrained" else "taught", test), p[2]
        elif p[0] == "inject":
            key, run = ("new people", p[1], {"all": "taught", "stories": "stories only"}.get(p[3], p[3]), test), p[2]
        elif p[0] == "dose":
            cap, t, seed = p[2].rsplit("_", 2)
            key, run = ("dose", p[1], f"{cap}, {t[1:]} tellings, pass {test[-2:]}", test[:-2]), seed
        elif p[0] == "vtrain":
            cond, seed = p[2].rsplit("_", 1)
            key, run = ("practice", p[1], cond, test), seed
        else:
            continue
        out[key].append((run, f))
    return out


def verify(root: Path, out: Path):
    rng, table = np.random.default_rng(0), []
    for (exp, model, state, test), runs in collect(root).items():
        groups = {"": lambda r, split: True}
        splits = {}
        if exp == "practice" and test == "plain":
            for run, f in runs:
                t = json.loads((f.parent / "train.json").read_text())
                splits[run] = (set(t["practised_people"]), set(t["practised_details"]))
            groups = {f"{a} people, {b} details": (lambda r, s, a=a, b=b: (r["gid"] in s[0]) == (a == "practised") and (r["slot"] in s[1]) == (b == "practised"))
                      for a in ("practised", "new") for b in ("practised", "new")}
        data = [(run, V.load_rows(f)) for run, f in runs]
        for gname, keep in groups.items():
            vals, yes = defaultdict(lambda: defaultdict(lambda: defaultdict(list))), defaultdict(lambda: ([], []))
            for run, rows in data:
                for r in rows:
                    if not keep(r, splits.get(run)):
                        continue
                    for k, d in r["r"].items():
                        fmt = k.split("|")[1]
                        for alt in ("foil",) if fmt in ("mc4", "reason", "verdict") else ("foil", "lure"):
                            v = V.per_fact(d, fmt, alt)
                            if v is not None:
                                vals[(k, alt)][run][str(r["gid"])].append(v)
                        if fmt in ("yn_stmt", "yn_q", "reason", "verdict") and d.get("o") is not None and d.get("foil") is not None:
                            yes[k][0].append(d["o"])
                            yes[k][1].append(d["foil"])
            for (k, alt), by_run in vals.items():
                cond, fmt, w = k.split("|")
                m, lo, hi, n = interval(by_run, exp != "new people", rng)
                y = yes.get(k)
                table.append(dict(experiment=exp, model=model, state=state, test=test, group=gname, condition=cond, format=fmt, wording=int(w),
                                  against=alt, right=m, low=lo, high=hi, people=n, runs=len(by_run),
                                  yes_true=np.mean(y[0]) if y else np.nan, yes_false=np.mean(y[1]) if y else np.nan))
    t = pd.DataFrame(table)
    t.to_csv(out / "verification.csv", index=False, float_format="%.4f")
    t = t[t.against == "foil"]
    fm = t.apply(lambda r: f"{r.right:.2f} [{r.low:.2f}, {r.high:.2f}]", axis=1)
    piv = t.assign(v=fm).pivot_table(index=["experiment", "model", "state", "test", "group", "condition", "wording"], columns="format", values="v", aggfunc="first")
    (out / "verification.txt").write_text(piv.to_string(na_rep=""), encoding="utf-8")
    rec = []
    for f in sorted(root.rglob("recall*.json")):
        rec.append({"run": f.parent.relative_to(root).as_posix(), "file": f.stem, **json.loads(f.read_text())})
    pd.DataFrame(rec).to_csv(out / "recall.csv", index=False)
    print(f"{len(t)} results -> {out / 'verification.csv'}")


if __name__ == "__main__":
    o = Path(sys.argv[2])
    o.mkdir(parents=True, exist_ok=True)
    ONLY.update(sys.argv[3:])
    verify(Path(sys.argv[1]), o)
