"""M3 ("overwritten but still stored") summary from mech/tags.json and mech/tags_cf[_partial].json.

For every gain g, pooled over episodes (detail-weighted) and seeds:
  restored share of drifted details answered with the ORIGINAL value, after boosting the episode's tag by g, in
    final   (the consolidated model)                       -> real tag, random subspace, counterfactual tag
    never   (a model trained only on the final written items; it never saw the original)  -> real tag
  plus side effects: kept details of the same episode, drifted details of a control episode b.
Paired bootstrap over episodes for the differences that decide M3:
  real - random       the tag is not just any boost
  real - never        the final model holds more of the original than one that never saw it  (the M3 claim)
  cf - real           restoration does not come from the tag carrying the original values (18:44 rule)
Usage: python m3_tags.py OUT.json SEED_DIR [SEED_DIR ...]   (each SEED_DIR holds tags.json, tags_cf*.json)
       python m3_tags.py --selftest
"""
import json
import sys
from pathlib import Path

import numpy as np

GAINS = (2, 4, 8)


def cnt(r: dict, key: str, grp: str, cls: str = "orig"):
    m = r.get(key, {}).get(grp, {})
    n = m.get("n", 0)
    if not n:
        return 0.0, 0
    return m.get(f"share_{cls}", 0.0) * n, n


def margin(r: dict, key: str, grp: str):
    m = r.get(key, {}).get(grp, {})
    return (m.get("mean_margin", np.nan) * m.get("n", 0), m.get("n", 0)) if m.get("n") else (0.0, 0)


def load_seed(d: Path) -> list[dict]:
    tags = json.loads((d / "tags.json").read_text())
    cf_path = d / "tags_cf.json"
    if not cf_path.exists():
        cf_path = d / "tags_cf_partial.json"
    cf = {r["ep"]: r for r in json.loads(cf_path.read_text())["rows"]} if cf_path.exists() else {}
    out = []
    for r in tags["rows"]:
        e = {"seed": str(d), "ep": r["ep"], "row": r, "cf": cf.get(r["ep"])}
        if e["cf"] is not None:
            # the cf step re-measures final_none and final_tag_g*: they must equal the tags step (same weights, greedy)
            for k in ["final_none"] + [f"final_tag_g{g}" for g in GAINS]:
                a, b = r[k]["e_drifted"].get("share_orig"), e["cf"][k]["e_drifted"].get("share_orig")
                if a != b:
                    e.setdefault("mismatch", []).append(k)
        out.append(e)
    return out


def ratio(eps: list[dict], fn) -> float:
    num = den = 0.0
    for e in eps:
        a, b = fn(e)
        num += a
        den += b
    return num / den if den else float("nan")


def boot(eps: list[dict], stat, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    by_seed = {}
    for e in eps:
        by_seed.setdefault(e["seed"], []).append(e)
    groups = list(by_seed.values())
    vals = []
    for _ in range(n):
        s = []
        for g in groups:
            idx = rng.integers(0, len(g), len(g))
            s.extend(g[i] for i in idx)
        vals.append(stat(s))
    vals = np.array(vals)
    return [round(float(np.nanpercentile(vals, 2.5)), 4), round(float(np.nanpercentile(vals, 97.5)), 4)]


def summarise(eps: list[dict]) -> dict:
    res = {"n_episodes": len(eps), "n_with_cf": sum(e["cf"] is not None for e in eps),
           "n_drifted": int(sum(e["row"]["n_drifted"] for e in eps)),
           "cf_remeasure_mismatches": sum(1 for e in eps if e.get("mismatch")), "gains": {}}
    cfe = [e for e in eps if e["cf"] is not None]
    # cycle 0 erasure: share right before and after erasing the tag, own episode against the control episode
    res["c0"] = {
        k: round(ratio(eps, lambda e, k=k, grp=grp: cnt(e["row"], key, grp)), 4)
        for k, key, grp in [("own_none", "c0_none", "e"), ("own_erase_tag", "c0_erase_tag", "e"),
                            ("own_erase_random", "c0_erase_random", "e"), ("ctrl_none", "c0_none", "b"),
                            ("ctrl_erase_tag", "c0_erase_tag", "b")]}
    if cfe:
        res["c0"]["own_erase_cf"] = round(ratio(cfe, lambda e: cnt(e["cf"], "c0_erase_cf", "e")), 4)
        res["overlap_tag_cf"] = round(float(np.mean([(e["cf"]["overlap_tag_cf"]["out"] + e["cf"]["overlap_tag_cf"]["in"]) / 2
                                                     for e in cfe])), 4)
        res["overlap_tag_random"] = round(float(np.mean([(e["cf"]["overlap_tag_random"]["out"] + e["cf"]["overlap_tag_random"]["in"]) / 2
                                                         for e in cfe])), 4)
        nm = {}
        for st in ("c0", "never", "final"):
            for t in ("tag", "random", "cf"):
                v = [e["cf"]["norms"][st][t]["inside"] / e["cf"]["norms"][st][t]["total"] for e in cfe
                     if st in e["cf"]["norms"] and e["cf"]["norms"][st][t]["total"]]
                if v:
                    nm[f"{st}_{t}"] = round(float(np.mean(v)), 5)
        res["inside_share_of_norm"] = nm
    base_final = lambda e: cnt(e["row"], "final_none", "e_drifted")
    base_never = lambda e: cnt(e["row"], "never_none", "e_drifted")
    res["final_none_drifted_orig"] = round(ratio(eps, base_final), 4)
    res["never_none_drifted_orig"] = round(ratio(eps, base_never), 4)
    for g in GAINS:
        f = {
            "real": lambda e, g=g: cnt(e["row"], f"final_tag_g{g}", "e_drifted"),
            "random": lambda e, g=g: cnt(e["row"], f"final_random_g{g}", "e_drifted"),
            "never_real": lambda e, g=g: cnt(e["row"], f"never_tag_g{g}", "e_drifted"),
            "ctrl_ep_drifted_real": lambda e, g=g: cnt(e["row"], f"final_tag_g{g}", "b_drifted"),
            "own_kept_real": lambda e, g=g: cnt(e["row"], f"final_tag_g{g}", "e_kept"),
        }
        gres = {k: round(ratio(eps, fn), 4) for k, fn in f.items()}
        gres["own_kept_none"] = round(ratio(eps, lambda e: cnt(e["row"], "final_none", "e_kept")), 4)
        gres["ctrl_ep_drifted_none"] = round(ratio(eps, lambda e: cnt(e["row"], "final_none", "b_drifted")), 4)
        # margins (log p(o) - log p(x)), detail-weighted
        for k, key, grp in [("m_none", "final_none", "e_drifted"), ("m_real", f"final_tag_g{g}", "e_drifted"),
                            ("m_random", f"final_random_g{g}", "e_drifted"), ("m_never_none", "never_none", "e_drifted"),
                            ("m_never_real", f"never_tag_g{g}", "e_drifted"),
                            ("m_kept_none", "final_none", "e_kept"), ("m_kept_real", f"final_tag_g{g}", "e_kept")]:
            gres[k] = round(ratio(eps, lambda e, key=key, grp=grp: margin(e["row"], key, grp)), 3)
        gres["real_minus_random"] = {"est": round(gres["real"] - gres["random"], 4),
                                     "ci95": boot(eps, lambda s: ratio(s, f["real"]) - ratio(s, f["random"]))}
        gres["real_minus_never"] = {"est": round(gres["real"] - gres["never_real"], 4),
                                    "ci95": boot(eps, lambda s: ratio(s, f["real"]) - ratio(s, f["never_real"]))}
        gres["margin_shift_real_minus_never"] = round((gres["m_real"] - gres["m_none"]) - (gres["m_never_real"] - gres["m_never_none"]), 3)
        if cfe:
            fr = lambda e, g=g: cnt(e["cf"], f"final_tag_g{g}", "e_drifted")
            fc = lambda e, g=g: cnt(e["cf"], f"final_cf_g{g}", "e_drifted")
            gres["cf_subset_real"] = round(ratio(cfe, fr), 4)
            gres["cf"] = round(ratio(cfe, fc), 4)
            gres["cf_minus_real"] = {"est": round(gres["cf"] - gres["cf_subset_real"], 4),
                                     "ci95": boot(cfe, lambda s: ratio(s, fc) - ratio(s, fr))}
            gres["m_cf"] = round(ratio(cfe, lambda e, g=g: margin(e["cf"], f"final_cf_g{g}", "e_drifted")), 3)
            gres["m_cf_subset_real"] = round(ratio(cfe, lambda e, g=g: margin(e["cf"], f"final_tag_g{g}", "e_drifted")), 3)
            gres["m_cf_subset_none"] = round(ratio(cfe, lambda e: margin(e["cf"], "final_none", "e_drifted")), 3)
        gres["episodes_with_any_restored_real"] = int(sum(cnt(e["row"], f"final_tag_g{g}", "e_drifted")[0] > 0 for e in eps))
        gres["episodes_with_any_restored_never"] = int(sum(cnt(e["row"], f"never_tag_g{g}", "e_drifted")[0] > 0 for e in eps))
        res["gains"][f"g{g}"] = gres
    return res


def selftest():
    def mk(ep, real, rnd, nev, cf, n=4):
        def grp(s):
            return {"share_orig": s, "share_x": 1 - s, "share_other": 0, "share_none": 0, "n": n, "mean_margin": 0, "share_margin_pos": s}
        r = {"ep": ep, "control_ep": 0, "n_drifted": n, "n_kept": n,
             "c0_none": {"e": grp(1), "b": grp(1)}, "c0_erase_tag": {"e": grp(0.5), "b": grp(1)}, "c0_erase_random": {"e": grp(1), "b": grp(1)},
             "final_none": {"e_drifted": grp(0), "e_kept": grp(1), "b_drifted": grp(0), "b_kept": grp(1)},
             "never_none": {"e_drifted": grp(0), "e_kept": grp(1), "b_drifted": grp(0), "b_kept": grp(1)}}
        c = {"ep": ep, "final_none": r["final_none"], "c0_erase_cf": {"e": grp(0.5), "b": grp(1)},
             "overlap_tag_cf": {"out": .5, "in": .5}, "overlap_tag_random": {"out": 0, "in": 0},
             "norms": {"final": {t: {"inside": 1, "total": 10} for t in ("tag", "random", "cf")}}}
        for g in GAINS:
            r[f"final_tag_g{g}"] = {"e_drifted": grp(real), "e_kept": grp(1), "b_drifted": grp(0), "b_kept": grp(1)}
            r[f"final_random_g{g}"] = {"e_drifted": grp(rnd), "e_kept": grp(1), "b_drifted": grp(0), "b_kept": grp(1)}
            r[f"never_tag_g{g}"] = {"e_drifted": grp(nev), "e_kept": grp(1), "b_drifted": grp(0), "b_kept": grp(1)}
            c[f"final_tag_g{g}"] = r[f"final_tag_g{g}"]
            c[f"final_cf_g{g}"] = {"e_drifted": grp(cf), "e_kept": grp(1), "b_drifted": grp(0), "b_kept": grp(1)}
        return {"seed": "s", "ep": ep, "row": r, "cf": c}

    # stored + not leaked: real 0.5, random 0, never 0, cf 0.5
    s = summarise([mk(i, .5, 0, 0, .5) for i in range(30)])["gains"]["g8"]
    assert s["real"] == .5 and s["real_minus_random"]["est"] == .5 and s["real_minus_never"]["est"] == .5
    assert s["real_minus_never"]["ci95"][0] > 0 and s["cf_minus_real"]["est"] == 0, s
    # generic: never restores as much
    s = summarise([mk(i, .5, 0, .5, .5) for i in range(30)])["gains"]["g8"]
    assert s["real_minus_never"]["est"] == 0
    # leak: only the real tag restores
    s = summarise([mk(i, .5, 0, 0, 0) for i in range(30)])["gains"]["g8"]
    assert s["cf_minus_real"]["est"] == -.5 and s["cf_minus_real"]["ci95"][1] < 0
    # mixed episodes: half restore -> pooled 0.25, CI covers it
    s = summarise([mk(i, .5 if i % 2 else 0, 0, 0, 0) for i in range(40)])["gains"]["g8"]
    assert s["real"] == .25 and s["real_minus_never"]["ci95"][0] < .25 < s["real_minus_never"]["ci95"][1]
    print("selftest PASS")


if __name__ == "__main__":
    if sys.argv[1] == "--selftest":
        selftest()
        sys.exit()
    out, dirs = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
    eps = [e for d in dirs for e in load_seed(d)]
    res = {"seeds": [str(d) for d in dirs], "pooled": summarise(eps),
           "per_seed": {str(d): summarise(load_seed(d)) for d in dirs}}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["pooled"], indent=1))
