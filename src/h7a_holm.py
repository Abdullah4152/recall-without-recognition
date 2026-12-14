"""H7a with a Holm-level interval: same hierarchical bootstrap as headline.py (same seed), but reports the
0.625 / 99.375 percentiles (alpha 0.05/4, the first Holm step) and the bootstrap share <= 0 and < 0.07.

    python h7a_holm.py RUNS_DIR OUT_DIR       RUNS_DIR holds <model>/B/seed<k>/<arm>/battery_<cycle>.jsonl.gz
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import headline as H
store = {}
def boot(d, stat, n=2000, rng=None):
    rng = rng or np.random.default_rng(0)
    d = d.reset_index(drop=True)
    seeds = d.seed.unique()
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
    store.setdefault("last", []).append(v)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), float(np.percentile(v, 0.625)),
            float(np.percentile(v, 99.375)), float(np.mean(v <= 0)), float(np.mean(v < 0.07))]
H.boot = boot
sys.argv = ["headline.py", "--root", sys.argv[1], "--set", "B", "--out", sys.argv[2]]
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    H.main()
res = json.load(open(f"{sys.argv[-1]}/headline_B.json"))
for t in ("gemma-3-4b-it", "qwen3-8b", "gemma-3-12b-it"):
    h = res[t]["H7a"]; c = h["ci95"]
    print(t, "acc diff %.4f  95%% [%.4f, %.4f]  Holm-level 98.75%% [%.4f, %.4f]  boot share <=0 %.4f  <0.07 %.4f" % (h["acc_diff"], *c))
    l = res[t]["H7a_lure_endorsement"]; c = l["ci95"]
    print("   lure endorsement diff %.4f 95%% [%.4f, %.4f] 98.75%% [%.4f, %.4f]" % (l["diff"], *c[:4]))
