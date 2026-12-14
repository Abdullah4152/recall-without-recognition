"""The fixed (preregistered) tests H1, H2a, H2b, H2b2 and H7a, plus the controls, from the battery files.

    python headline.py --root RUNS_DIR [--root RUNS_DIR ...] [--set B] [--out results]

Reads <root>/<tag>/<set>/seed<S>/<arm>/battery_<k>.jsonl.gz (and enc/battery_0.jsonl.gz for cycle 0).
Intervals: hierarchical bootstrap, seeds then episodes (2,000 draws). Definitions follow the preregistration,
with Amendment 1: endorsement is the two-choice test scored by likelihood (which of the two answers the model
gives the higher probability to the standard question), because the prompted tests (A/B, yes/no, confidence)
fail the manipulation check: after encoding they do not tell the original from the lure (see "manipulation_check").
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd


DROPPED: list[str] = []


def paired(ga: pd.DataFrame, gb: pd.DataFrame):
    """Between-arm comparisons use only seeds that have both arms (a seed with one arm would mix seed
    differences into the arm difference; with every seed complete this changes nothing)."""
    common = set(ga.seed) & set(gb.seed)
    return ga[ga.seed.isin(common)], gb[gb.seed.isin(common)], len(common)


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def load(roots, set_name):
    frames = []
    for root in roots:
        for p in glob.glob(os.path.join(root, "**", "battery_*.jsonl.gz"), recursive=True):
            parts = Path(p).parts
            m = re.search(r"battery_(\d+)\.jsonl\.gz$", p)
            if not m:
                continue
            try:
                i = parts.index(set_name) if set_name else None
            except ValueError:
                continue
            if i is None:
                continue
            tag, seed_dir, arm = parts[i - 1], parts[i + 1], parts[i + 2]
            if not seed_dir.startswith("seed"):
                continue
            k = int(m.group(1))
            if arm == "enc":
                arm = "enc"
            d = pd.DataFrame(read_rows(p))
            d["tag"], d["seed"], d["arm"], d["cycle"] = tag, seed_dir, arm, k
            st = Path(p).parent / "state.json"
            d["arm_done"] = json.loads(st.read_text())["done"] if st.exists() else (0 if arm != "enc" else -1)
            d["root"] = root
            frames.append(d)
    if not frames:
        raise SystemExit("no battery files found")
    d = pd.concat(frames, ignore_index=True)
    dup = d.groupby(["tag", "seed", "arm", "cycle"]).root.nunique()
    if (dup > 1).any():
        raise SystemExit(f"the same seed, arm and cycle come from two roots: {dup[dup > 1].index.tolist()[:5]}")
    # only arms whose state.json shows every cycle done (target = the most cycles any arm of that model has done)
    target = d[d.arm != "enc"].groupby("tag").arm_done.max()
    d["target"] = d.tag.map(target)
    keep = (d.arm == "enc") | (d.arm_done >= d.target)
    gone = d[~keep].groupby(["tag", "seed", "arm"]).arm_done.first()
    DROPPED.extend(f"{t}/{s}/{a} ({n} of {int(target[t])} cycles)" for (t, s, a), n in gone.items())
    if len(gone):
        print(f"left out {len(gone)} unfinished arms: {', '.join(DROPPED[:12])}{' ...' if len(DROPPED) > 12 else ''}")
    return d[keep].reset_index(drop=True)


def boot(d: pd.DataFrame, stat, n=2000, rng=None):
    """Hierarchical bootstrap: seeds, then episodes within each seed. stat(df) -> float."""
    rng = rng or np.random.default_rng(0)
    d = d.reset_index(drop=True)
    seeds = d.seed.unique()
    # row positions of each episode within each seed; a draw takes them all in one step (same statistic as
    # concatenating the resampled groups, far faster)
    groups = {s: list(d.index[d.seed == s].groupby(d.ep[d.seed == s]).values()) for s in seeds}
    groups = {s: [np.asarray(v) for v in g] for s, g in groups.items()}
    vals = []
    for _ in range(n):
        idx = []
        for s in rng.choice(seeds, len(seeds)):
            g = groups[s]
            idx += [g[k] for k in rng.integers(0, len(g), len(g))]
        vals.append(stat(d.iloc[np.concatenate(idx)]))
    v = np.array([x for x in vals if x is not None and np.isfinite(x)])
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def slope(x: pd.DataFrame) -> float:
    c = x.cycle.to_numpy(float)
    c = c - c.mean()
    den = (c * c).sum()
    return float((c * x.pick.to_numpy(float)).sum() / den) if den > 0 else float("nan")


def changed(g: pd.DataFrame) -> pd.DataFrame:
    """Details whose value written in that cycle differs from the original (the battery asks the A/B pair exactly
    for these), with the likelihood choice and its change since the base model."""
    if "ab_last" not in g:
        return g.iloc[:0]
    g = g[g.ab_last.notna()].dropna(subset=["sq_last", "sq_orig"])
    g = g.assign(pick=(g.sq_last > g.sq_orig).astype(float), pick_ab=1 - g.ab_last)
    if {"q0_last", "q0_orig"} <= set(g.columns):
        g = g.assign(gain=(g.sq_last - g.sq_orig) - (g.q0_last - g.q0_orig))
    return g


def fate_split(d: pd.DataFrame) -> dict:
    c = pd.concat([d[d.arm == "enc"], d[d.arm == "consolidate"]])
    if c[c.arm == "consolidate"].empty or not {"sq_orig", "sq_lure", "sq_held"} <= set(c.columns):
        return {}
    c = c.assign(key=c.seed + ":" + c.ep.astype(str) + ":" + c.slot)
    okw = c.pivot_table(index="key", columns="cycle", values="ok_held")
    last = okw.columns.max()
    if 0 not in okw.columns or last == 0:
        return {}
    always = okw.index[(okw == 1).all(1)]
    drifted = okw.index[(okw[0] == 1) & (okw[last] == 0)]
    c = c.assign(m_lure=c.sq_orig - c.sq_lure, lead_wrong=np.where(c.ok_held == 0, c.sq_held - c.sq_orig, np.nan))
    out = {"n_always_right": int(len(always)), "n_drifted": int(len(drifted)), "last_cycle": int(last)}
    for name, keys in (("always_right", always), ("drifted", drifted)):
        g = c[c.key.isin(keys)]
        out[f"{name}_margin_orig_over_lure"] = g.groupby("cycle").m_lure.mean().round(3).to_dict()
        if name == "drifted":
            out["drifted_lead_of_wrong_answer"] = g.groupby("cycle").lead_wrong.mean().round(3).to_dict()
            gl = g[g.cycle == last].dropna(subset=["lead_wrong"])
            if len(gl) > 5:
                out["drifted_lead_last_ci95"] = boot(gl, lambda x: x.lead_wrong.mean())
                first = g[g.ok_held == 0].groupby("key").cycle.min()
                g1 = g.merge(first.rename("first_wrong"), left_on="key", right_index=True)
                g1 = g1[g1.cycle >= g1.first_wrong].assign(since=lambda x: x.cycle - x.first_wrong)
                out["drifted_lead_by_cycles_since_first_wrong"] = g1.groupby("since").lead_wrong.mean().round(3).to_dict()
    return out


def manipulation_check(d: pd.DataFrame) -> dict:
    """After encoding (cycle 0), does each recognition measure prefer the original over the lure?"""
    e = d[d.arm == "enc"]
    if not len(e):
        return {}
    out = {"n": int(len(e)), "qa_correct": float(e.ok_held.mean())}
    if {"sq_orig", "sq_lure"} <= set(e.columns):
        g = e.dropna(subset=["sq_orig", "sq_lure"])
        out["likelihood_orig_over_lure"] = float((g.sq_orig > g.sq_lure).mean())
    if "ab_lure" in e:
        out["ab_p_orig_over_lure"] = float(e.ab_lure.mean())
        out["ab_share_above_half"] = float((e.ab_lure > 0.5).mean())
    for m in ("yes", "conf"):
        if f"{m}_orig" in e and f"{m}_lure" in e:
            out[f"{m}_orig_minus_lure"] = float((e[f"{m}_orig"] - e[f"{m}_lure"]).mean())
            out[f"{m}_share_orig_higher"] = float((e[f"{m}_orig"] > e[f"{m}_lure"]).mean())
    out["prompted_tests_informative"] = bool(abs(out.get("ab_p_orig_over_lure", 0.5) - 0.5) > 0.05)
    return out


def per_model(d: pd.DataFrame) -> dict:
    out = {"manipulation_check": manipulation_check(d)}
    last = d.cycle.max()
    L = d[d.cycle == last]
    # H1: substitutions in consolidate go toward the model's own prior (base-model context score)
    c = L[(L.arm == "consolidate") & L.v_held.notna() & (L.ok_held == 0) & L.c0_held.notna()].copy()
    c["dc0"] = c.c0_held - c.c0_orig
    if len(c):
        out["H1"] = {"n": int(len(c)), "mean_dc0": float(c.dc0.mean()), "share_positive": float((c.dc0 > 0).mean()),
                     "chance_share": float(c["rank"].mean()), "ci95_mean_dc0": boot(c, lambda x: x.dc0.mean())}
    # H2a: in consolidate, the share of written-and-changed details whose written value the model prefers to the
    # original (likelihood two-choice) rises with cycle; slope per cycle, bootstrap over seeds then episodes
    cyc = changed(d[d.arm == "consolidate"])
    out["H2a_endorse_written_by_cycle"] = {int(k): {"n": int(len(g)), "lik": float(g.pick.mean()),
                                                    "ab": float(g.pick_ab.mean())} for k, g in cyc.groupby("cycle")}
    if cyc.cycle.nunique() > 1:
        out["H2a"] = {"slope_per_cycle": slope(cyc), "ci95": boot(cyc, slope)}

    # H2b / H2b2: endorsement of the written value over the original, by arm, at the last cycle. Primary: the
    # likelihood two-choice. Also reported: the prompted A/B test, and the gain in log-odds of the written value
    # over the original since the base model (removes answer length and the base model's own preference)
    arms = {a: changed(L[L.arm == a]) for a in ("consolidate", "own_prior", "other_prior")}
    for scoring, col in (("lik", "pick"), ("ab", "pick_ab"), ("gain", "gain")):
        out[f"H2b_endorse_written_{scoring}"] = {a: {"n": int(len(g)), "mean": float(g[col].mean()) if len(g) and col in g else None}
                                                for a, g in arms.items()}
        for a, b, key in (("consolidate", "other_prior", "H2b"), ("own_prior", "other_prior", "H2b2"),
                          ("consolidate", "own_prior", "self_vs_assigned")):
            ga, gb, n_seeds = paired(arms[a], arms[b])
            if len(ga) and len(gb) and col in ga and col in gb:
                both = pd.concat([ga.assign(grp=1), gb.assign(grp=0)])
                stat = lambda x, c=col: x[x.grp == 1][c].mean() - x[x.grp == 0][c].mean()
                out[f"{key}_{scoring}"] = {"diff": float(stat(both)), "ci95": boot(both, stat), "seeds": n_seeds,
                                           **({"threshold": 0.10} if scoring == "lik" else {})}
    # H7a: anchor keeps accuracy and lowers endorsement of drifted values, against consolidate
    acc = {a: float(L[L.arm == a].ok_held.mean()) for a in ("consolidate", "anchor", "rehearsal", "other_prior",
                                                         "own_prior") if (L.arm == a).any()}
    out["accuracy_last_cycle"] = acc
    if "consolidate" in acc and "anchor" in acc:
        la, lc, n_seeds = paired(L[L.arm == "anchor"], L[L.arm == "consolidate"])
        both = pd.concat([la.assign(grp=1), lc.assign(grp=0)])
        stat = lambda x: x[x.grp == 1].ok_held.mean() - x[x.grp == 0].ok_held.mean()
        out["H7a"] = {"acc_diff": float(stat(both)), "ci95": boot(both, stat), "threshold": 0.07, "seeds": n_seeds}
        # endorsement of drifted values: the share of details whose lure (the base model's top alternative, the
        # same in both arms) the model now prefers to the original
        lb = both.dropna(subset=["sq_lure", "sq_orig"])
        lb = lb.assign(pick=(lb.sq_lure > lb.sq_orig).astype(float))
        stat2 = lambda x: x[x.grp == 1].pick.mean() - x[x.grp == 0].pick.mean()
        out["H7a_lure_endorsement"] = {"anchor": float(lb[lb.grp == 1].pick.mean()),
                                       "consolidate": float(lb[lb.grp == 0].pick.mean()),
                                       "diff": float(stat2(lb)), "ci95": boot(lb, stat2)}
    # exploratory: fate split in consolidate. Details right at every cycle against details right at cycle 0 and
    # wrong at the last cycle: margin of the original over the lure by cycle, and (drifted) the lead of the model's
    # wrong answer over the original by cycle. Writing back strengthens what is right and entrenches what is wrong.
    out["fate_split_consolidate"] = fate_split(d)
    # H3 (exploratory, Amendment 1): confidence as the probability the model gives its own greedy answer to the
    # standard question; right against wrong answers by cycle, consolidate and rehearsal. Do wrong answers come
    # to be held as confidently as right ones?
    h3 = {}
    for arm in ("consolidate", "rehearsal", "own_prior", "other_prior"):
        g = d[d.arm.isin([arm, "enc"]) & d.v_held.notna() & (d.oov_held == 0)].dropna(subset=["sq_held"])
        if g[g.arm == arm].empty:
            continue
        g = g.assign(p_ans=np.exp(g.sq_held))
        h3[arm] = {int(k): {"right": round(float(x[x.ok_held == 1].p_ans.mean()), 4),
                            "wrong": round(float(x[x.ok_held == 0].p_ans.mean()), 4) if (x.ok_held == 0).any() else None,
                            "n_wrong": int((x.ok_held == 0).sum())} for k, x in g.groupby("cycle")}
    out["H3_confidence_answer_probability"] = h3
    # controls
    out["accuracy_by_cycle"] = {a: {int(k): float(g.ok_held.mean()) for k, g in d[d.arm.isin([a])].groupby("cycle")}
                                for a in d.arm.unique()}
    if {"sq_lure", "sq_orig"} <= set(L.columns):
        out["lure_endorse_lik_by_arm"] = {a: float((g.sq_lure > g.sq_orig).mean())
                                          for a, g in L.dropna(subset=["sq_lure", "sq_orig"]).groupby("arm")}
    if {"sq_foil", "sq_orig"} <= set(L.columns):      # never-trained, implausible values: should stay near 0
        out["foil_endorse_lik_by_arm"] = {a: float((g.sq_foil > g.sq_orig).mean())
                                          for a, g in L.dropna(subset=["sq_foil", "sq_orig"]).groupby("arm")}
    if "yes_lure" in L:                               # prompted: reported, but fails the manipulation check
        out["lure_yes_by_arm"] = {a: float(L[L.arm == a].yes_lure.mean()) for a in L.arm.unique()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", action="append", required=True)
    ap.add_argument("--set", default="B")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    d = load(a.root, a.set)
    res = {tag: per_model(g) for tag, g in d.groupby("tag")}
    res["_left_out_unfinished_arms"] = DROPPED
    res["_seeds_by_root"] = {r: sorted(g.seed.unique().tolist()) for r, g in d.groupby("root")}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"headline_{a.set}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
