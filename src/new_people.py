"""New people in every set (experiment folder `inject`): new people in every run, six models. No GPU.

    python src/new_people.py        -> results/numbers_new.json

Every run teaches a set of 150 people that no other run of that model has seen. The bootstrap therefore resamples sets and, within
each drawn set, people; all facts and prompts of a person stay together. A model is listed only when all its planned sets are complete.
"""
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results/tests/inject"
PLANNED = {"gemma-3-4b-it": 5, "qwen3-8b": 5, "gemma-3-12b-it": 5, "llama-3.1-8b-it": 3, "olmo-3-7b-it": 3, "qwen3-14b": 3}
TWO, B = ("yn_stmt", "yn_q", "ab", "mc2"), 4000
win = lambda a, b: 1. if a > b else .5 if a == b else 0.


def rows(p):
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def right(d, fmt, alt):
    return win(np.mean(d[alt]), .5) if fmt in ("ab", "mc2") else win(d["o"], d[alt])


def one_run(args):
    """measure -> {person: mean}, and prompt -> mean, for one arm of one set."""
    d, arm = args
    per, prompts = {}, {}

    def add(name, g, x):
        per.setdefault(name, {}).setdefault(str(g), []).append(float(x))
    for test in ("plain", "story", "general", "unseen", "reason"):
        f = d / arm / f"{test}.jsonl.gz"
        if not f.exists():
            continue
        for r in rows(f):
            for k, v in r["r"].items():
                cond, fmt, w = k.split("|")
                if test == "unseen":
                    add("yes_unseen", r["gid"], v["o"])
                elif fmt in TWO:
                    add(test, r["gid"], right(v, fmt, "foil"))
                    prompts.setdefault(f"{test}|{fmt}|{w}", []).append(right(v, fmt, "foil"))
                    if test == "plain":
                        add("lure", r["gid"], right(v, fmt, "lure"))
                        if fmt.startswith("yn"):
                            add("yes_true", r["gid"], v["o"]), add("yes_foil", r["gid"], v["foil"])
                elif fmt == "lik":
                    add(f"{test}_lik", r["gid"], win(v["o"], v["foil"]))
                elif fmt == "reason":
                    add("text_true_claim", r["gid"], v["names_o_o"]), add("text_wrong_claim", r["gid"], v["names_o_foil"])
                    if v["o"] is not None and v["foil"] is not None:
                        add("own_verdict", r["gid"], win(v["o"], v["foil"]))
                    add("wrong_in_text", r["gid"], r["foil"].lower() in v["text_foil"].lower())
                    add("no_verdict", r["gid"], ((v["o"] is None) + (v["foil"] is None)) / 2)
                elif fmt == "verdict":
                    add("verdict", r["gid"], win(v["o"], v["foil"])), add("verdict_yes_true", r["gid"], v["o"]), add("verdict_yes_foil", r["gid"], v["foil"])
    rec = d / arm / "recall.json"
    return (d.parent.name, d.name, arm, {m: {g: float(np.mean(x)) for g, x in p.items()} for m, p in per.items()},
            {k: float(np.mean(x)) for k, x in prompts.items()}, [x for v in per.get("own_verdict", {}).values() for x in v], json.loads(rec.read_text())["wording3"] if rec.exists() else None)


def boot(sets, rng):
    """sets: one array of person means per set. Mean, 95% interval (sets, then people within them), value of each set."""
    draws = np.stack([x[rng.integers(0, len(x), (B, len(sets), len(x)))].mean(2) for x in sets])        # set, draw, place
    pick = rng.integers(0, len(sets), (B, len(sets)))
    b = np.take_along_axis(draws, pick[None], 0)[0].mean(1)
    return [round(float(x), 4) for x in (np.mean([x.mean() for x in sets]), *np.percentile(b, [2.5, 97.5]))]


if __name__ == "__main__":
    done = {m.name: sorted(d for d in m.iterdir() if (d / "done.json").exists()) for m in sorted(RES.iterdir()) if m.is_dir()}
    use = {m: done[m] for m in PLANNED if len(done.get(m, [])) == PLANNED[m]}
    print("left out:", {m: f"{len(done.get(m, []))} of {n} sets" for m, n in PLANNED.items() if m not in use} or "none")
    jobs = [(d, arm) for ds in use.values() for d in ds for arm in ("untrained", "stories", "all")]
    with ProcessPoolExecutor(4) as pool:
        res = list(pool.map(one_run, jobs))
    rng, out = np.random.default_rng(0), {}
    for m in use:
        for arm in ("untrained", "stories", "all"):
            rs = [r for r in res if r[0] == m and r[2] == arm]
            assert len(rs) == PLANNED[m]
            o = {"sets": [r[1] for r in rs]}
            if rs[0][6] is not None:
                o["recall"] = [r[6] for r in rs]
            o["own_verdict_pairs"] = [len(r[5]) for r in rs]
            for k in sorted(set.intersection(*(set(r[3]) for r in rs))):
                o[k] = {"mean": boot([np.array(list(r[3][k].values())) for r in rs], rng), "sets": [round(float(np.mean(list(r[3][k].values()))), 4) for r in rs]}
            for t in ("plain", "general", "story"):
                p = {k: float(np.mean([r[4][k] for r in rs])) for k in rs[0][4] if k.startswith(t)}
                o[f"{t}_prompts"] = {"n": len(p), "lowest": round(min(p.values()), 4), "highest": round(max(p.values()), 4)}
            out.setdefault(m, {})[arm] = o
    (ROOT / "results/numbers_new.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for m, a in out.items():
        for arm, o in a.items():
            print(f"\n{m} {arm} recall {o.get('recall')}")
            for k, v in o.items():
                if isinstance(v, dict):
                    print("  ", k.ljust(18), " ".join(f"{x:.3f}" for x in v["mean"]) + "   " + "/".join(f"{x:.2f}" for x in v["sets"]) if "mean" in v else v)
