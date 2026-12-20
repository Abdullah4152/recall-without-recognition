"""Full fine-tuning and LoRA tested after every pass (folder `dose`), and verdicts after writing (folder `verdict`).

    python src/training_amount.py        -> results/numbers_dose.json
Bootstrap over people; all facts, prompts and seeds of a person stay together (the runs share the same 150 people). No GPU.
"""
import gzip
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results/tests"
TWO, B = ("yn_stmt", "yn_q", "ab", "mc2"), 4000
J = lambda p: json.loads(p.read_text(encoding="utf-8"))
win = lambda a, b: 1. if a > b else .5 if a == b else 0.


def rows(p):
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def boot(per):
    """per: person -> values"""
    m = np.array([np.mean(v) for v in per.values()])
    b = m[np.random.default_rng(0).integers(0, len(m), (B, len(m)))].mean(1)
    return [round(float(x), 4) for x in (m.mean(), *np.percentile(b, [2.5, 97.5]))]


def dose(d):
    """One run: recall, likelihood, two-way scores and answer mass after every pass; per person at the first pass with 90% recall."""
    ps = sorted(int(f.stem[-2:]) for f in d.glob("pass[0-9][0-9].json"))
    mean = lambda s, k, f=TWO: round(float(np.mean([v[k] for n, v in s.items() if n.split("|")[1] in f and k in v])), 4)
    o = defaultdict(list)
    for p in ps:
        s = J(d / f"pass{p:02d}.json")["summary"]
        o["recall"].append(J(d / f"recall{p:02d}.json")["wording3"]), o["likelihood"].append(mean(s, "right_foil", ("lik",))), o["taught"].append(mean(s, "right_foil"))
        o["yes_true"].append(mean(s, "yes_true", ("yn_q", "yn_stmt"))), o["yes_wrong"].append(mean(s, "yes_foil", ("yn_q", "yn_stmt"))), o["mass"].append(mean(s, "mass"))
        g = d / f"general{p:02d}.json"
        g = J(g)["summary"] if g.exists() else None
        o["known"].append(mean(g, "right_foil") if g else None), o["known_mass"].append(mean(g, "mass") if g else None)
    first = next((p for p in ps if o["recall"][p] >= .9), None)
    per = {}
    for name, p in (("first", first), ("last", ps[-1])):
        per[name] = defaultdict(list)
        for r in rows(d / f"pass{p:02d}.jsonl.gz") if p is not None else []:
            for k, v in r["r"].items():
                f = k.split("|")[1]
                if f in TWO:
                    per[name][str(r["gid"])].append(win(np.mean(v["foil"]), .5) if f in ("ab", "mc2") else win(v["o"], v["foil"]))
    return d.name, {"first_pass_with_recall_90": first, "lr": J(d / "done.json").get("lr"), **o}, {k: {g: float(np.mean(x)) for g, x in v.items()} for k, v in per.items()}


def verdict(args):
    """One state of one model: started verdict and what the texts name."""
    m, s = args
    per = defaultdict(lambda: defaultdict(list))
    for r in rows(R / "verdict" / m / s / "plain.jsonl.gz"):
        g, a, v = str(r["gid"]), r["r"]["plain|reason|0"], r["r"]["plain|verdict|0"]
        per["verdict"][g].append(win(v["o"], v["foil"])), per["yes_true"][g].append(v["o"]), per["yes_wrong"][g].append(v["foil"])
        per["text_true_claim"][g].append(a["names_o_o"]), per["text_wrong_claim"][g].append(a["names_o_foil"])
        per["wrong_in_text"][g].append(r["foil"].lower() in a["text_foil"].lower()), per["wrong_in_text_true_claim"][g].append(r["foil"].lower() in a["text_o"].lower())
    o = {"seeds": s, "known": J(R / "verdict" / m / s / "general.json")["summary"]["plain|verdict|0"]["right_foil"], "story": J(R / "verdict" / m / s / "story.json")["summary"]["story|verdict|0"]["right_foil"]}
    return m, s, {k: {g: list(map(float, x)) for g, x in v.items()} for k, v in per.items()}, o


if __name__ == "__main__":
    ds = sorted(d for d in (R / "dose/gemma-3-4b-it").iterdir() if (d / "done.json").exists())
    MS = ("gemma-3-4b-it", "qwen3-8b", "gemma-3-12b-it")
    with ProcessPoolExecutor(4) as pool:
        D = list(pool.map(dose, ds)); Vd = list(pool.map(verdict, [(m, s) for m in MS for s in ("untrained", "seed1", "seed2", "seed3")]))
    out = {"dose": {n: o for n, o, _ in D}, "groups": {}, "verdict": {}}
    groups = defaultdict(list)
    for n, o, per in D:
        groups[n.rsplit("_seed", 1)[0]].append((n, o, per))
    for k, rs in groups.items():
        merged = {w: defaultdict(list) for w in ("first", "last")}
        for _, _, per in rs:
            for w in merged:
                for g, x in per[w].items():
                    merged[w][g].append(x)
        out["groups"][k] = {"seeds": len(rs), "first_pass": [o["first_pass_with_recall_90"] for _, o, _ in rs], **{f"taught_{w}": boot(v) for w, v in merged.items() if v},
                            "known_min_from_first": min((x for _, o, _ in rs for x in o["known"][o["first_pass_with_recall_90"] or 0:] if x is not None), default=None),
                            "highest_taught_any_pass": max(x for _, o, _ in rs for x in o["taught"])}
    for m in MS:
        for st, pick in (("untrained", lambda s: s == "untrained"), ("taught", lambda s: s != "untrained")):
            rs = [(per, o) for mm, s, per, o in Vd if mm == m and pick(s)]
            c = {}
            for k in rs[0][0]:
                per = defaultdict(list)
                for p, _ in rs:
                    for g, x in p[k].items():
                        per[g] += x
                c[k] = boot(per)
            c["verdict_seeds"] = [round(float(np.mean([y for x in p["verdict"].values() for y in x])), 3) for p, _ in rs]
            c["known"], c["story"] = ([round(o[k], 3) for _, o in rs] for k in ("known", "story"))
            out["verdict"].setdefault(m, {})[st] = c
    (ROOT / "results/numbers_dose.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for k, v in out["groups"].items():
        print(k.ljust(14), json.dumps(v))
    for m, v in out["verdict"].items():
        for st, c in v.items():
            print(m, st, json.dumps(c))
