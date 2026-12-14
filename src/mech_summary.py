"""H5 (exploratory): is the original still stored, and can it be reached? Summary of emw/mech.py outputs.

For every <root>/<tag>/<set>/seed*/mech/ folder:
  ladder    per model variant (c0, final, own_final, never, suppressed), on the drifted details: share answered with
            the original; share whose likelihood still prefers the original (forced choice); logit lens: share
            where some intermediate layer prefers the original although the last layer does not
  probes    a linear probe for the original value (one per slot and depth, multinomial logistic regression,
            5 folds by episode). Two ways: (a) trained and tested on the variant's own hidden states; (b) trained
            on the cycle-0 model's states and applied to the variant's. Readout on drifted details: share where
            the probe gives the original a higher probability than the drifted value
  interventions  share of drifted details answered with the original after each content-free intervention
  tags      tag-then-gain: restoration of the original by gain on the episode's own tag, against random subspaces
            and the never-taught model; specificity (control episode b); erase check at cycle 0
The decisive contrasts are final against never (a never-taught model reports the same drifted values but never
stored the original). Intervals: bootstrap over seeds, then over episodes within seed.

    python mech_summary.py --root RUNS_DIR --out OUT_DIR [--probes]
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

SLOTS = ["month", "place", "companion", "object", "colour", "action", "outcome", "number"]
VARIANTS = ["c0", "final", "own_final", "never", "suppressed"]


def jl(p: Path):
    if not p.exists():
        return None
    if p.suffix == ".gz":
        with gzip.open(p, "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(p.read_text())


def lens_reading(lens: np.ndarray) -> dict:
    """lens: [n, layers]; o-minus-x logit per layer, last column = the model's output."""
    ok = np.isfinite(lens).all(1)
    L = lens[ok]
    if not len(L):
        return {"n": 0}
    inter = L[:, 1:-1]                              # skip the embeddings and the output layer
    hidden_orig = (inter.max(1) > 0) & (L[:, -1] <= 0)
    return {"n": int(len(L)), "share_output_prefers_orig": float(np.mean(L[:, -1] > 0)),
            "share_some_layer_prefers_orig_output_not": float(np.mean(hidden_orig)),
            "mean_by_layer": np.round(L.mean(0), 3).tolist()}


def probes(mdir: Path, ds: dict, drifted: list[dict]) -> dict:
    from sklearn.linear_model import LogisticRegression
    eps = ds["episodes"]
    n_ep = len(eps)
    acts = {}
    for v in VARIANTS:
        p = mdir / f"acts_{v}.npz"
        if p.exists():
            z = np.load(p)
            acts[v] = z["acts"].astype(np.float32).reshape(n_ep, len(SLOTS), -1, z["acts"].shape[-1])
    if "c0" not in acts:
        return {}
    folds = np.arange(n_ep) % 5
    rng = np.random.default_rng(0)
    rng.shuffle(folds)
    dr = {(d["i"], d["slot"]): d for d in drifted}
    out = {}
    for v, A in acts.items():
        n_layers = A.shape[2]
        res = {"own": np.full((n_layers,), np.nan), "from_c0": np.full((n_layers,), np.nan), "n": 0}
        hits_own = [[] for _ in range(n_layers)]
        hits_c0 = [[] for _ in range(n_layers)]
        for si, slot in enumerate(SLOTS):
            y = np.array([e["orig"][slot].lower() for e in eps])
            classes = sorted(set(y))
            if len(classes) < 2:
                continue
            for li in range(n_layers):
                X = A[:, si, li]
                X0 = acts["c0"][:, si, li]
                for f in range(5):
                    tr, te = folds != f, folds == f
                    if len(set(y[tr])) < 2:
                        continue
                    te_idx = [i for i in np.where(te)[0] if (i, slot) in dr]
                    if not te_idx:
                        continue
                    for key, Xtr, store in (("own", X, hits_own), ("from_c0", X0, hits_c0)):
                        mu, sd = Xtr[tr].mean(0), Xtr[tr].std(0) + 1e-4
                        clf = LogisticRegression(C=0.05, max_iter=500).fit((Xtr[tr] - mu) / sd, y[tr])
                        P = clf.predict_proba((X[te_idx] - mu) / sd)
                        cl = {c: k for k, c in enumerate(clf.classes_)}
                        for r, i in enumerate(te_idx):
                            d = dr[(i, slot)]
                            po = P[r, cl[d["o"].lower()]] if d["o"].lower() in cl else 0.0
                            px = P[r, cl[d["x"].lower()]] if d["x"].lower() in cl else 0.0
                            store[li].append(float(po > px))
        res["own"] = [float(np.mean(h)) if h else None for h in hits_own]
        res["from_c0"] = [float(np.mean(h)) if h else None for h in hits_c0]
        res["n"] = len(hits_own[0])
        out[v] = res
    return out


def seed_summary(sdir: Path, do_probes: bool) -> dict | None:
    m = sdir / "mech"
    lad = jl(m / "ladder.json")
    if lad is None:
        return None
    out = {"n_drifted": lad["n_drifted"], "n_kept": lad["n_kept"], "variants": {}}
    for v, r in lad["variants"].items():
        e = {"drifted": r["drifted"], "kept": r["kept"]}
        lp = m / f"lens_{v}.npy"
        if lp.exists():
            e["lens"] = lens_reading(np.load(lp))
        out["variants"][v] = e
    out["interventions"] = lad.get("interventions", {})
    tags = jl(m / "tags.json")
    if tags and "rows" in tags:
        rows = tags["rows"]
        agg = {}
        for key in rows[0]:
            if not isinstance(rows[0][key], dict):
                continue
            for grp in rows[0][key]:
                vals = [r[key][grp].get("share_orig") for r in rows if key in r and r[key].get(grp, {}).get("n")]
                if vals:
                    agg[f"{key}:{grp}"] = float(np.mean([v for v in vals if v is not None]))
        out["tags"] = {"n_episodes": len(rows), "mean_share_orig": agg}
    if do_probes:
        sroot = sdir.parent
        ds = jl(sroot / "dataset.json")
        drifted = [{"i": d["i"], "slot": d["slot"], "o": d["o"], "x": d["x"]}
                   for d in _drifted_from_battery(sdir)]
        if ds:
            out["probes"] = probes(m, ds, drifted)
    return out


def _drifted_from_battery(sdir: Path) -> list[dict]:
    st = jl(sdir / "consolidate" / "state.json")
    if not st:
        return []
    K = st["done"]
    rows = []
    with gzip.open(sdir / "consolidate" / f"battery_{K}.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            h = r.get("v_held")
            if h and not str(h).startswith("~") and h.lower() != r["v_orig"].lower():
                rows.append({"i": r["ep"], "slot": r["slot"], "o": r["v_orig"], "x": h})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--probes", action="store_true")
    a = ap.parse_args()
    report = {}
    for mdir in sorted(Path(a.root).glob("*/*/seed*/mech")):
        sdir = mdir.parent
        key = f"{sdir.parent.parent.name}/{sdir.parent.name}/{sdir.name}"
        s = seed_summary(sdir, a.probes)
        if s:
            report[key] = s
            v = s["variants"]
            line = " ".join(f"{k}={v[k]['drifted'].get('share_orig')}/{v[k]['drifted'].get('share_margin_pos')}"
                            for k in VARIANTS if k in v)
            print(f"{key}: drifted {s['n_drifted']}; answered-original/likelihood-prefers-original: {line}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "mech_summary.json").write_text(json.dumps(report, indent=1))
    print(f"{len(report)} seeds summarised -> {out / 'mech_summary.json'}")


if __name__ == "__main__":
    main()
