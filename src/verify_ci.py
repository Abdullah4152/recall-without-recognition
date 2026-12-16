"""Paper 1: intervals over people for the two verification formats with saved per-fact scores, and the effect of
longer training.

All three seeds of a model use the same 150 people, so facts are not independent across seeds. Each person's facts
are averaged over the seeds first, and people are then resampled.

  statement yes/no : P(Yes) higher for the true statement than for the one with the foil (or the lure)
  A/B              : "Which version is the original?", order-averaged probability of the true version above one half
States: after injection, and after 6 rehearsal cycles (18 more passes over the original texts).

    python verify_ci.py --root DIR --out FILE        (DIR holds <model>/B/seed<k>/...)
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

B = 10000
MODELS = ["gemma-3-4b-it", "qwen3-8b", "gemma-3-12b-it"]
STATES = {"injection": "enc/battery_0.jsonl.gz", "rehearsal_6_cycles": "rehearsal/battery_6.jsonl.gz",
          "self_training_6_cycles": "consolidate/battery_6.jsonl.gz", "untrained": "enc/battery_base.jsonl.gz"}


def rows(f):
    with gzip.open(f, "rt", encoding="utf-8") as h:
        return [json.loads(x) for x in h]


def better(a, b):
    return 1.0 if a > b else 0.5 if a == b else 0.0


def ci(by_person, rng):
    m = np.array([np.mean(v) for v in by_person.values()])
    b = m[rng.integers(0, len(m), (B, len(m)))].mean(1)
    return [round(float(m.mean()), 4), [round(float(np.percentile(b, q)), 4) for q in (2.5, 97.5)]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng, res = np.random.default_rng(0), {}
    for m in MODELS:
        res[m] = {}
        for st, name in STATES.items():
            D = {"statement_vs_foil": {}, "statement_vs_lure": {}, "ab_vs_foil": {}}
            rec, seeds, py, pn = [], 0, [], []
            for s in (1, 2, 3):
                f = Path(a.root) / m / "B" / f"seed{s}" / name
                if not f.exists():
                    continue
                seeds += 1
                for r in rows(f):
                    rec.append(r["ok_heldout"])
                    if r.get("yes_foil") is None:
                        continue
                    D["statement_vs_foil"].setdefault(r["ep"], []).append(better(r["yes_orig"], r["yes_foil"]))
                    D["statement_vs_lure"].setdefault(r["ep"], []).append(better(r["yes_orig"], r["yes_lure"]))
                    D["ab_vs_foil"].setdefault(r["ep"], []).append(better(r["ab_foil"], .5))
                    py.append(r["yes_orig"]); pn.append(r["yes_foil"])
            if seeds:
                res[m][st] = {"seeds": seeds, "people": len(D["statement_vs_foil"]), "recall_new_wording": round(float(np.mean(rec)), 4),
                              "p_yes_true": round(float(np.mean(py)), 3), "p_yes_foil": round(float(np.mean(pn)), 3),
                              **{k: ci(v, rng) for k, v in D.items()}}
                print(m, st, json.dumps(res[m][st]))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
