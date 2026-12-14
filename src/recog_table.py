"""Recognition study table and the reading rules of 14 Dec 18:51 and 20:55 / 21:10 (fixed before any result).

    python recog_table.py ROOT OUT.json        ROOT holds <tag>/B/seed<k>/recog/recog_<state>.json and
                                                <tag>/B/seed<k>/storyonly/{recall,train,recog_c0,recog_ctx_c0}.json
Per model: mean over seeds (and min-max) of each format's o-against-foil score in each state.
Rules (o against foil):
  usable format     >= 0.80 in ctx_c0 (format control)
  dissociation      lik >= 0.95 at c0, and every usable format < 0.80 at c0, in all 3 models
  stories-only      (a) recall (wording 3) >= 0.6 and every usable format < 0.80 without the story: not from
                        training on the questions; (b) recall < 0.6: claim narrows; (c) a usable format >= 0.80
                        without the story: the failure comes from question -> answer training
"""
import json
import sys
from pathlib import Path

import numpy as np

MODELS = ("gemma-3-4b-it", "qwen3-8b", "gemma-3-12b-it")
FMTS = [("lik", "lik_foil"), ("yn_stmt", "yn_stmt_foil"), ("yn_q", "yn_q_foil"), ("ab_lean", "ab_stmt_foil_lean"),
        ("mc2_lean", "mc2_foil_lean"), ("mc4", "mc4"), ("Pyes_o", "p_yes_stmt_o"), ("Pyes_foil", "p_yes_stmt_foil")]
PROMPTED = ("yn_stmt", "yn_q", "ab_lean", "mc2_lean", "mc4")
STATES = ("base", "ctx_base", "c0", "ctx_c0", "final", "own_final", "story_c0", "story_ctx_c0")


def load_state(sdir: Path, st: str):
    p = (sdir / "storyonly" / f"recog_{st[6:]}.json") if st.startswith("story_") else (sdir / "recog" / f"recog_{st}.json")
    return json.loads(p.read_text())["summary"] if p.exists() else None


def main(root: Path, out: Path):
    res = {}
    for m in MODELS:
        seeds = sorted((root / m / "B").glob("seed[0-9]"))
        tab = {}
        for st in STATES:
            rows = [r for r in (load_state(s, st) for s in seeds) if r]
            if not rows:
                continue
            tab[st] = {"n_seeds": len(rows)}
            for name, key in FMTS:
                v = [r[key] for r in rows if r.get(key) is not None]
                if v:
                    tab[st][name] = [round(float(np.mean(v)), 3), round(float(min(v)), 3), round(float(max(v)), 3)]
        rec = [json.loads((s / "storyonly" / "recall.json").read_text()) for s in seeds if (s / "storyonly" / "recall.json").exists()]
        tr = [json.loads((s / "storyonly" / "train.json").read_text()) for s in seeds if (s / "storyonly" / "train.json").exists()]
        res[m] = {"table": tab, "storyonly_recall": rec,
                  "storyonly_train": [{k: t.get(k) for k in ("epochs_run", "score", "lr", "try")} for t in tr]}
        # rules, on the seed means
        c0, cx = tab.get("c0", {}), tab.get("ctx_c0", {})
        usable = [f for f in PROMPTED if f in cx and cx[f][0] >= 0.80]
        res[m]["usable_formats"] = usable
        res[m]["dissociation"] = (bool(c0) and c0.get("lik", [0])[0] >= 0.95 and bool(usable)
                                  and all(c0[f][0] < 0.80 for f in usable if f in c0))
        sc, scx = tab.get("story_c0", {}), tab.get("story_ctx_c0", {})
        if sc and rec:
            r3 = float(np.mean([r["wording3"] for r in rec]))
            s_usable = [f for f in PROMPTED if f in scx and scx[f][0] >= 0.80]
            above = [f for f in s_usable if sc.get(f, [0])[0] >= 0.80]
            res[m]["storyonly_rule"] = ("c" if above else "b" if r3 < 0.6 else "a")
            res[m]["storyonly_recall_w3"] = round(r3, 3)
            res[m]["storyonly_usable"] = s_usable
    res["_all_three_dissociate"] = all(res[m].get("dissociation") for m in MODELS)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    for m in MODELS:
        print(f"\n== {m}  usable {res[m]['usable_formats']}  dissociation {res[m]['dissociation']}  "
              f"stories-only rule {res[m].get('storyonly_rule')} (recall w3 {res[m].get('storyonly_recall_w3')})")
        print("state".ljust(13) + "".join(n.rjust(11) for n, _ in FMTS) + "  seeds")
        for st, row in res[m]["table"].items():
            print(st.ljust(13) + "".join((f"{row[n][0]:.3f}" if n in row else "-").rjust(11) for n, _ in FMTS)
                  + f"  {row['n_seeds']}")
    print("\nall three dissociate:", res["_all_three_dissociate"])


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
