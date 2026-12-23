"""Numbers of the final experiments (src/checks/review.py): fresh, natural, practice2, objective, single. Writes numbers_final.json.

    python src/final_numbers.py OUT.json results/tests/final

Every score is a value per fact, so means are plain means. Intervals: 95% bootstrap that resamples the sets of people and then the people
within each set (2,000 draws). A single claim counts as accepted when P(yes) > .5, with P normalised over the two answers; ties count one half
in every comparison of two values. If a unit is present in two roots, the first finished one is used.
"""
import gzip
import hashlib
import inspect
import json
import pickle
import sys
import tempfile
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from emw.episodes import parse_answer, same, values_named  # noqa: E402
import re  # noqa: E402

VERDICT = re.compile(r"verdict\W*(yes|no)\b", re.I)
B = 2000


# ---- reading ---------------------------------------------------------------------------------------------------------------
def cached(name, jobs, fn, workers=10):
    """fn(job) for every job (job = (key, path, ...)), in parallel; results are kept in a cache file and reused while the source file is unchanged."""
    store = Path(tempfile.gettempdir()) / f"recall_paper_{name}.pkl"
    old = pickle.loads(store.read_bytes()) if store.exists() else {}
    code = hashlib.md5("".join(inspect.getsource(f) for f in (load, win, auc, yes_scores, asked, aucs, yn_of, judged, dav, probed, probe_aucs, writes, freely, read, fn)).encode()).hexdigest()
    sig = {j[0]: (str(j[1]), j[1].stat().st_mtime_ns, j[1].stat().st_size, code) for j in jobs}
    todo = sorted([j for j in jobs if old.get(j[0], (None,))[0] != sig[j[0]]], key=lambda j: -j[1].stat().st_size)
    if todo:
        with ProcessPoolExecutor(workers) as ex:
            for j, r in zip(todo, ex.map(fn, todo)):
                old[j[0]] = (sig[j[0]], r)
        store.write_bytes(pickle.dumps(old))
    return {j[0]: old[j[0]][1] for j in jobs}


def load(p):
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def win(a, b):
    return .5 if a == b else float(a > b)


def auc(a, b):
    a, b = np.asarray(a), np.sort(np.asarray(b))
    return float((np.searchsorted(b, a, "left") + np.searchsorted(b, a, "right")).mean() / (2 * len(b)))


def yes_scores(o, w):
    """One claim at a time: accept the true one, reject the wrong one."""
    return {"bal": (float(o > .5) + float(w <= .5)) / 2, "tpr": float(o > .5), "fpr": float(w > .5), "pair": win(o, w)}


def asked(r, cond="plain"):
    """Scores of one fact from the rows of verify.py."""
    d = {}
    for alt, tag in (("foil", ""), ("lure", "_lure")):
        yn = [yes_scores(x["o"], x[alt]) for k, x in r.items() if k.split("|")[0] == cond and k.split("|")[1] in ("yn_stmt", "yn_q") and alt in x]
        ch = [win(float(np.mean(x[alt])), .5) for k, x in r.items() if k.split("|")[0] == cond and k.split("|")[1] in ("ab", "mc2") and alt in x]
        for m in ("bal", "tpr", "fpr", "pair"):
            if yn:
                d[f"single_{m}{tag}"] = float(np.mean([y[m] for y in yn]))
        if ch:
            d[f"choice{tag}"] = float(np.mean(ch))
        if yn and ch:
            d[f"two_way{tag}"] = float(np.mean([y["pair"] for y in yn] + ch))
        lik = r.get(f"{cond}|lik|0")
        if lik and alt in lik:
            d[f"lik{tag}"] = win(lik["o"], lik[alt])
    four = [x for k, x in r.items() if k.split("|")[0] == cond and k.split("|")[1] == "mc4"]
    if four:
        d["four"] = float(np.mean([x["top"] for x in four if "top" in x])) if any("top" in x for x in four) else None
        d["four_p"] = float(np.mean([np.mean(x["p"]) for x in four]))
    return d


def aucs(rows, cond="plain"):
    keys = [k for k in rows[0]["r"] if k.split("|")[0] == cond and k.split("|")[1] in ("yn_stmt", "yn_q") and "foil" in rows[0]["r"][k]]
    return {"single_auc": float(np.mean([auc([r["r"][k]["o"] for r in rows], [r["r"][k]["foil"] for r in rows]) for k in keys])),
            "mass": float(np.mean([np.mean([r["r"][k]["m"] for r in rows]) for k in keys]))} if keys else {}


def yn_of(t):
    m = re.match(r"\W*(yes|no|true|false)\b", t or "", re.I)
    return None if not m else int(m.group(1).lower() in ("yes", "true"))


def judged(r, prefix=""):
    """rows with p = {condition: {o, foil, lure, other}}"""
    d = {}
    for c, p in r["p"].items():
        for k in p:
            if k != "o":
                for m, v in yes_scores(p["o"], p[k]).items():
                    d[f"{prefix}{c}|{k}|{m}"] = v
    return d


def dav(r):
    d = {}
    acc = [x == 1 for x in r["a"]["o"].values()]
    d["dav_accept_true"] = float(np.mean(acc))
    d["dav_valid"] = float(np.mean([x is not None for v in r["a"].values() for x in v.values()]))
    if "gen_ok" in r:
        d["dav_recall"] = float(r["gen_ok"])
    for k in r["a"]:
        if k != "o":
            d[f"dav_{k}"] = (d["dav_accept_true"] + float(np.mean([x == 0 for x in r["a"][k].values()]))) / 2
            d[f"dav_reject_{k}"] = float(np.mean([x == 0 for x in r["a"][k].values()]))
            d[f"dav_{k}_forced"] = (float(np.mean([x > .5 for x in r["p"]["o"].values()])) + float(np.mean([x < .5 for x in r["p"][k].values()]))) / 2
            d[f"dav_{k}_pair"] = win(float(np.mean(list(r["p"]["o"].values()))), float(np.mean(list(r["p"][k].values()))))
    return d


def probed(r):
    d = {}
    for f in r["own"]:
        d[f"own_{f}"] = win(*r["own"][f])
        for l, s in r["probe"][f].items():
            d[f"layer{l}_{f}"] = win(*s)
    last = str(max(int(l) for l in r["probe"][next(iter(r["own"]))]))
    d["probe_own"] = float(np.mean([win(*x) for x in r["own"].values()]))
    d["probe_last"] = float(np.mean([win(*r["probe"][f][last]) for f in r["own"]]))
    return d


def probe_aucs(rows):
    fm = list(rows[0]["own"])
    last = str(max(int(l) for l in rows[0]["probe"][fm[0]]))
    return {"probe_own_auc": float(np.mean([auc([r["own"][f][0] for r in rows], [r["own"][f][1] for r in rows]) for f in fm])),
            "probe_last_auc": float(np.mean([auc([r["probe"][f][last][0] for r in rows], [r["probe"][f][last][1] for r in rows]) for f in fm]))}


def writes(slot, text, true, claimed):
    m = VERDICT.search(text)
    v = {x.lower() for x in values_named(text[: m.start()] if m else text, slot)}
    t, c = true.lower() in v, bool(claimed) and claimed.lower() in v and not same(claimed, true)
    return "both" if t and c else "true" if t else "claimed" if c else "another" if v else "nothing"


def freely(rows):
    truth = {(r["gid"], r["slot"]): r["o"] for r in rows if r["slot"]}
    out = []
    for r in rows:
        if r["claim"] == "none":
            it = [(s, o, None) for (g, s), o in truth.items() if g == r["gid"]]
        else:
            it = [(r["slot"], r["o"], r["value"] if r["claim"] != "elsewhere" else None)]
        for s, o, c in it:
            w = writes(s, r["text"], o, c)
            out.append((r["gid"], s, {f"free_{r['claim']}|{k}": float(w == k) for k in ("true", "claimed", "both", "another", "nothing")}))
    return out


FILES = {"plain", "balanced", "never", "general", "unseen", "natural", "recall", "strength", "statement", "value", "greedy", "chat", "compare", "free", "davidson", "probe",
         "probe_blank", "quick", "dav"}


def read(p: Path):
    """One result file -> (list of (gid, slot, scores), scores of the whole file)."""
    rows, name = load(p), p.name.split(".")[0]
    kind = re.sub(r"\d+$", "", name)
    whole = {}
    if kind in ("plain", "balanced", "never", "general", "unseen", "natural"):
        out = [(r["gid"], r["slot"], {**asked(r["r"]), **({"recalled": r["recalled"], "margin": r["margin"], "rank": r["rank"]} if kind == "natural" else {})}) for r in rows]
        whole = aucs(rows)
    elif kind == "recall":
        out = []
        for r in rows:
            d = {f"rec_{k}": float(v) for k, v in r["ok"].items()}
            d["rec_new"] = float(np.mean([v for k, v in r["ok"].items() if k.startswith("new")]))
            out.append((r["gid"], r["slot"], d))
    elif kind == "strength":
        out = [(r["gid"], r["slot"], {"first": float(r["rank"] == 0), "margin": r["margin"], "p_true": float(np.exp(r["lp"]) / np.exp(np.array(list(r["all"].values()))).sum())}) for r in rows]
    elif kind == "statement":
        out = [(r["gid"], r["slot"], {f"stmt_{k}": win(r["lp"]["o"], v) for k, v in r["lp"].items() if k != "o"}) for r in rows]
    elif kind == "value":
        out = [(r["gid"], r["slot"], {**{f"value_{k}": win(float(np.mean([a[0] for a in v])), float(np.mean([a[1] for a in v]))) for k, v in r["lp"].items()},
                                      "value_greedy": float(np.mean([same(parse_answer(r["slot"], t), r["o"]) for t in r["said"]]))}) for r in rows]
    elif kind == "greedy":
        out = []
        for r in rows:
            v = [(yn_of(x["o"]), yn_of(x["foil"])) for x in r["said"].values()]
            out.append((r["gid"], r["slot"], {"greedy_valid": float(np.mean([a is not None for x in v for a in x])), "greedy_tpr": float(np.mean([x[0] == 1 for x in v])),
                                              "greedy_fpr": float(np.mean([x[1] == 1 for x in v])), "greedy_bal": float(np.mean([(float(x[0] == 1) + float(x[1] == 0)) / 2 for x in v]))}))
    elif kind in ("chat", "compare"):
        out = [(r["gid"], r["slot"], judged(r, "chat_" if kind == "chat" else "")) for r in rows]
        if kind == "compare":
            for (g, s, d), r in zip(out, rows):
                d["compare_verdicts"] = float(np.mean([bool(VERDICT.search(t)) for t in r["text"].values()]))
    elif kind == "free":
        out = freely(rows)
    elif kind in ("davidson", "dav"):
        out = [(r["gid"], r["slot"], dav(r)) for r in rows]
    elif kind in ("probe", "probe_blank"):
        out = [(r["gid"], r["slot"], probed(r) if kind == "probe" else {f"blank_{k}": v for k, v in probed(r).items() if k.startswith("probe")}) for r in rows]
        whole = {(k if kind == "probe" else f"blank_{k}"): v for k, v in probe_aucs(rows).items()}
    elif kind == "quick":
        out = []
        for r in rows:
            d = {"recalled": float(r["recalled"]), "lik": win(*r["lik"])}
            for k in ("other", "new", "real", "real_question"):
                y = [yes_scores(x["o"], x[k]) for x in r["p"].values()]
                d.update({f"{k}|{m}": float(np.mean([z[m] for z in y])) for m in ("bal", "pair", "fpr")})
            d["tpr"] = float(np.mean([x["o"] > .5 for x in r["p"].values()]))
            out.append((r["gid"], r["slot"], d))
        whole = {f"auc_{k}": float(np.mean([auc([r["p"][f]["o"] for r in rows], [r["p"][f][k] for r in rows]) for f in rows[0]["p"]])) for k in ("other", "new", "real", "real_question")}
    return str(p), out, whole


def read_job(job):
    return read(job[1])


# ---- means and intervals ---------------------------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def draws(n, S, s):
    """How often each of n people is drawn, for every draw and every place of a set (the same draws serve all scores)."""
    return np.random.default_rng([7, n, S, s]).multinomial(n, np.full(n, 1 / n), size=B * S).astype(np.float32)


def table(sets):
    """sets: {set name: items}. -> {score: {mean, ci, sets}}. Mean over sets of the mean over people; the interval resamples sets, then people."""
    keys = sorted({k for it in sets.values() for _, _, v in it for k in v if v[k] is not None})
    names, S = list(sets), len(sets)
    M, point = np.full((S, B, S, len(keys)), np.nan), np.full((S, len(keys)), np.nan)
    for i, s in enumerate(names):
        who, col = {}, {k: j for j, k in enumerate(keys)}
        for g, _, _ in sets[s]:
            who.setdefault(g, len(who))
        if not who:
            continue
        num, cnt = np.zeros((len(who), len(keys))), np.zeros((len(who), len(keys)))
        for g, _, v in sets[s]:
            for k, x in v.items():
                if x is not None:
                    num[who[g], col[k]] += x
                    cnt[who[g], col[k]] += 1
        has = cnt > 0
        val = np.divide(num, cnt, out=np.zeros_like(num), where=has)                   # one mean per person
        with np.errstate(invalid="ignore", divide="ignore"):
            point[i] = val.sum(0) / has.sum(0)
            W = draws(len(who), S, i)
            M[i] = ((W @ val.astype(np.float32)) / (W @ has.astype(np.float32))).reshape(B, S, -1)
    out = {}
    for j, k in enumerate(keys):
        ok = [i for i in range(S) if not np.isnan(point[i, j])]
        pick = np.random.default_rng([11, len(ok)]).integers(0, len(ok), (B, len(ok)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                              # a draw without any person who has this score
            m = np.nanmean(M[np.array(ok)[pick], np.arange(B)[:, None], np.arange(len(ok))[None], j], 1)
        out[k] = {"mean": round(float(np.mean(point[ok, j])), 4), "ci": [round(float(x), 4) for x in np.nanpercentile(m, [2.5, 97.5])],
                  "sets": {names[i]: round(float(point[i, j]), 4) for i in ok}}
    return out


def minus(a, b):
    """Differences per fact between two runs on the same people."""
    d = {(g, s): v for g, s, v in b}
    return [(g, s, {k: v[k] - d[(g, s)][k] for k in v if d.get((g, s), {}).get(k) is not None and v[k] is not None}) for g, s, v in a if (g, s) in d]


def merge(items_list):
    d = {}
    for items in items_list:
        for g, s, v in items:
            d.setdefault((g, s), {}).update(v)
    return [(g, s, v) for (g, s), v in d.items()]


EDGES = [-1e9, 0, 2, 5, 10, 15, 1e9]
TAUGHT = Path(__file__).resolve().parents[1] / "results/tests/inject"


def bands(sets, keys, edges=EDGES):
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        sub = {s: [x for x in it if x[2].get("margin") is not None and a <= x[2]["margin"] < b] for s, it in sets.items()}
        n = sum(len(x) for x in sub.values())
        if n >= 30:
            sub = {s: x for s, x in sub.items() if len(x) >= 5}
            t = table({s: [(g, sl, {k: v.get(k) for k in keys}) for g, sl, v in x] for s, x in sub.items()})
            out.append({"from": max(a, -99), "to": min(b, 99), "n": n, **t})
    return out


# ---- experiments -----------------------------------------------------------------------------------------------------------
def main():
    out_file, roots = Path(sys.argv[1]), [Path(x) for x in sys.argv[2:]]
    units = {}
    for root in roots:
        for kind, pat, end in (("fresh", "*/*", "done.json"), ("natural", "*", "natural.json"), ("practice2", "*/*", "done.json"), ("objective", "*/*", "done.json"), ("single", "*/*", "done.json")):
            for d in sorted((root / kind).glob(pat)):
                if (d / end).exists():
                    units.setdefault((kind, *d.relative_to(root / kind).parts), d)
    files = [p for d in units.values() for p in d.glob("*.jsonl.gz") if re.sub(r"\d+$", "", p.name.split(".")[0]) in FILES]
    files += [p for k in units if k[0] == "practice2" for s in [k[2].split("_", 1)[0]]
              for p in [TAUGHT / k[1] / f"{s}_seed{int(s[1:]) + 1}" / "all" / "plain.jsonl.gz"] if p.exists() and p not in files]
    files = list(dict.fromkeys(files))
    got = {k: (o, w) for k, (_, o, w) in cached("final", [(str(p), p) for p in files], read_job).items()}
    get = lambda d, name: got.get(str(d / f"{name}.jsonl.gz"), ([], {}))
    first = lambda m, s: TAUGHT / m / f"{s}_seed{int(s[1:]) + 1}" / "all"          # the same model and people before any practice
    res = {"units": {"|".join(k): str(d.parts[-3]) for k, d in units.items()}}

    by = defaultdict(dict)
    for k, d in units.items():
        if k[0] == "fresh":
            s, arm = k[2].split("_", 1)
            by[(k[1], arm)][s] = d
    res["fresh"] = {}
    for (m, arm), ds in by.items():
        r = {}
        for name in ("recall", "strength", "statement", "balanced", "never", "greedy", "value", "chat", "compare", "free", "davidson", "probe", "probe_blank"):
            sets = {s: get(d, name)[0] for s, d in ds.items() if get(d, name)[0]}
            if sets:
                r[name] = table(sets)
                for key in sorted({x for d in ds.values() for x in get(d, name)[1]}):
                    v = [get(d, name)[1][key] for d in ds.values() if key in get(d, name)[1]]
                    r[name][key] = {"mean": round(float(np.mean(v)), 4), "sets": [round(x, 4) for x in v]}
        r["bands"] = bands({s: merge([get(d, "strength")[0], [(g, sl, {k: v[k] for k in v}) for g, sl, v in get(d, "balanced")[0]]]) for s, d in ds.items()},
                           ["single_bal", "single_pair", "choice", "two_way", "single_tpr", "single_fpr"])
        res["fresh"][f"{m}|{arm}"] = r

    res["natural"] = {}
    for k, d in units.items():
        if k[0] == "natural":
            it = [(f"{g}", s, v) for g, s, v in get(d, "natural")[0]]
            famous = [x for x in it if ":" in x[0] and not x[0].startswith("natural")]
            ok = [x for x in it if x[2]["recalled"]]
            keys = ["single_bal", "single_pair", "choice", "two_way", "two_way_lure", "single_bal_lure", "single_tpr", "single_fpr"]
            res["natural"][k[1]] = {"all": table({"x": it}), "recalled": table({"x": ok}), "not_recalled": table({"x": [x for x in it if not x[2]["recalled"]]}) if len(ok) < len(it) else {},
                                    "kinds": {s: table({"x": [x for x in it if x[1] == s]}) for s in dict.fromkeys(x[1] for x in it)}, "bands": bands({"x": it}, keys),
                                    "bands_recalled": bands({"x": ok}, keys), "n": len(it), "n_recalled": len(ok), "n_famous_ids": len(famous)}

    res["practice2"], cond = {}, defaultdict(dict)
    for k, d in units.items():
        if k[0] == "practice2":
            s, c = k[2].split("_", 1)
            t = json.loads((d / "train.json").read_text(encoding="utf-8"))
            cond[(k[1], c)][s] = (d, set(t["practised_people"]), set(t["practised_details"]))
    names = ("recall", "strength", "plain", "probe", "davidson")
    cell = lambda it, P, S, p, q: [x for x in it if (x[0] in P) == p and (q is None or (x[1] in S) == q)]
    full = {}
    for (m, c), ds in cond.items():
        every = {s: (merge([get(d, n)[0] for n in names] + [[(g, sl, {f"other_{k}": v[k] for k in v}) for g, sl, v in get(d, "balanced")[0]]]), P, S) for s, (d, P, S) in ds.items()}
        full[(m, c)] = every
        r = {f"{'practised' if p else 'new'} people, {'all' if q is None else 'practised' if q else 'new'} details": table({s: cell(it, P, S, p, q) for s, (it, P, S) in every.items()})
             for p in (True, False) for q in (True, False, None)}
        r["bands, new people"] = bands({s: cell(it, P, S, False, None) for s, (it, P, S) in every.items()}, ["single_bal", "single_pair", "choice", "two_way"])
        r["slots, new people"] = {sl: table({s: [(g, x, {k: v.get(k) for k in ("two_way", "single_bal")}) for g, x, v in cell(it, P, S, False, None) if x == sl] for s, (it, P, S) in every.items()})
                                  for sl in dict.fromkeys(x[1] for x in next(iter(every.values()))[0])}
        r["general"] = table({s: get(d, "general")[0] for s, (d, P, S) in ds.items()})
        r["unseen"] = table({s: get(d, "unseen")[0] for s, (d, P, S) in ds.items()})
        rows_auc = {}
        for s, (d, P, S) in ds.items():
            raw = [x for x in load(d / "plain.jsonl.gz") if x["gid"] not in P]
            rows_auc[s] = aucs(raw)["single_auc"]
        r["single_auc, new people"] = {"mean": round(float(np.mean(list(rows_auc.values()))), 4), "sets": rows_auc}
        res["practice2"][f"{m}|{c}"] = r
    for (m, c), every in full.items():
        old = {s: get(first(m, s), "plain")[0] for s in every}
        for q, lab in ((None, "all"), (True, "practised"), (False, "new")):
            sets = {s: minus(cell(it, P, S, False, q), old[s]) for s, (it, P, S) in every.items() if old[s]}
            if sets:
                res["practice2"][f"{m}|{c}"][f"minus before, new people, {lab} details"] = table(sets)
            sets = {s: cell(old[s], P, S, False, q) for s, (it, P, S) in every.items() if old[s]}
            if sets:
                res["practice2"][f"{m}|{c}"][f"before, new people, {lab} details"] = table(sets)
        ref = full.get((m, "recall_only"))
        if c != "recall_only" and ref:
            for q, lab in ((None, "all"), (True, "practised"), (False, "new")):
                sets = {s: minus(cell(it, P, S, False, q), cell(ref[s][0], P, S, False, q)) for s, (it, P, S) in every.items() if s in ref}
                if sets:
                    res["practice2"][f"{m}|{c}"][f"minus recall_only, new people, {lab} details"] = table(sets)

    res["objective"], cond = {}, defaultdict(dict)
    for k, d in units.items():
        if k[0] == "objective":
            s, c = k[2].split("_", 1)
            t = json.loads((d / "train.json").read_text(encoding="utf-8"))
            cond[(k[1], c)][s] = (d, set(t["people_with_yes_no_items"]), len(t["tries"]), t["tries"][-1]["passes_run"] if "passes_run" in t["tries"][-1] else None)
    for (m, c), ds in cond.items():
        every = {s: merge([get(d, n)[0] for n in ("recall", "strength", "plain")] + [[(g, sl, {f"other_{k}": v[k] for k in v}) for g, sl, v in get(d, "balanced")[0]]]) for s, (d, *_) in ds.items()}
        r = {"all": table(every), "general": table({s: get(d, "general")[0] for s, (d, *_) in ds.items()}), "unseen": table({s: get(d, "unseen")[0] for s, (d, *_) in ds.items()}),
             "passes": {s: x[3] for s, x in ds.items()}}
        if any(x[1] for x in ds.values()):
            r["with yes/no items"] = table({s: [x for x in every[s] if x[0] in ds[s][1]] for s in ds})
            r["without"] = table({s: [x for x in every[s] if x[0] not in ds[s][1]] for s in ds})
        res["objective"][f"{m}|{c}"] = r

    res["single"], cond = {}, defaultdict(dict)
    for k, d in units.items():
        if k[0] == "single":
            c, s = k[2].split("_seed")
            cond[(k[1], c)][s] = d
    for (m, c), ds in cond.items():
        r = {}
        for nm in sorted({p.name.split(".")[0] for d in ds.values() for p in d.glob("*.jsonl.gz")}):
            sets = {s: get(d, nm)[0] for s, d in ds.items() if get(d, nm)[0]}
            r[nm] = table(sets)
            for key in sorted({x for d in ds.values() for x in get(d, nm)[1]}):
                v = [get(d, nm)[1][key] for d in ds.values() if key in get(d, nm)[1]]
                r[nm][key] = {"mean": round(float(np.mean(v)), 4), "sets": [round(x, 4) for x in v]}
        res["single"][f"{m}|{c}"] = r
    out_file.write_text(json.dumps(res), encoding="utf-8")
    print({k: len(v) for k, v in res.items()}, "->", out_file)


if __name__ == "__main__":
    main()
