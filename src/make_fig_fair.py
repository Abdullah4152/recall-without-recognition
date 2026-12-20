"""Figure 3 (the same questions for taught, well-known and unknown facts), its numbers and the table of every format and wording.

    python src/verification_table.py results/tests results
    python src/make_fig_fair.py

Reads verification.csv (one row per format and wording, with intervals over people) and the saved rows of each run.
Writes results/tables/tab_retest.tex, results/figures/fig_fair.pdf (+ .png) and results/numbers_fair.json. A model appears once all its three seeds
and all its tests are there; missing pieces are printed.
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402
import figkit as fk  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

P = ROOT / "results"
RES = P / "tests" / "retest"
MODELS = [("gemma-3-4b-it", "Gemma 3 4B"), ("qwen3-8b", "Qwen3 8B"), ("gemma-3-12b-it", "Gemma 3 12B")]
TWO, T = ["yn_stmt", "yn_q", "ab", "mc2"], pd.read_csv(P / "verification.csv")
T = T[T.experiment == "retest"]
NEED = ("plain", "story", "few", "general", "unseen")
models = []
for m, name in MODELS:
    miss = [f"seed{s}/{t}" for s in (1, 2, 3) for t in NEED if not (RES / m / f"seed{s}" / f"{t}.jsonl.gz").exists()]
    (print(f"{name}: left out, missing {', '.join(miss)}") if miss else models.append((m, name)))


def cell(m, state, test, fmts, against="foil"):
    """All format x wording results of one condition (share of pairs ranked right)."""
    return T[(T.model == m) & (T.state == state) & (T.test == test) & T.format.isin(fmts) & (T.against == against)]


def yes(m, state, test, col):
    """P(yes), averaged over the two yes/no formats in the three wordings that every test has."""
    t = cell(m, state, test, ["yn_stmt", "yn_q"])
    return float(t[t.wording.isin((0, 1, 3))][col].mean())


def writes(m):
    """Asked to write down what it remembers while it looks at a WRONG statement: how often does the text name the true value?"""
    out = []
    for s in (1, 2, 3):
        f = RES / m / f"seed{s}" / "reason.jsonl.gz"
        if f.exists():
            with gzip.open(f, "rt", encoding="utf-8") as h:
                d = [json.loads(x)["r"]["plain|reason|0"] for x in h]
            out.append({"seed": s, "facts": len(d), "names_true_seeing_wrong": float(np.mean([x["names_o_foil"] for x in d])),
                        "names_true_seeing_true": float(np.mean([x["names_o_o"] for x in d])),
                        "no_verdict": float(np.mean([(x.get("o") is None) + (x.get("foil") is None) for x in d]) / 2)})
    return out


ROWS = [("general", "taught", "well-known facts", fs.TEAL), ("story", "taught", "taught facts, story in the prompt", fs.BLUE),
        ("plain", "taught", "taught facts, asked directly", fs.ORANGE), ("few", "taught", "after four worked examples", fs.ORANGE_L),
        ("plain", "untrained", "the same facts before training", fs.GREY)]
num = {}
for m, name in models:
    r = {}
    for test, state, lab, _ in ROWS:
        for k, f in (("two_way", TWO), ("four_options", ["mc4"])):
            t = cell(m, state, test, f)
            if len(t):
                r[f"{lab} | {k}"] = {"mean": round(float(t.right.mean()), 4), "min": round(float(t.right.min()), 4), "max": round(float(t.right.max()), 4), "n": len(t)}
    r["against the model's own favourite wrong value"] = round(float(cell(m, "taught", "plain", TWO, "lure").right.mean()), 4)
    r["p_yes"] = {"known_true": yes(m, "taught", "general", "yes_true"), "known_false": yes(m, "taught", "general", "yes_false"),
                  "taught_true": yes(m, "taught", "plain", "yes_true"), "taught_false": yes(m, "taught", "plain", "yes_false"),
                  "never_taught_people": (yes(m, "taught", "unseen", "yes_true") + yes(m, "taught", "unseen", "yes_false")) / 2,
                  "never_taught_people_before_training": (yes(m, "untrained", "unseen", "yes_true") + yes(m, "untrained", "unseen", "yes_false")) / 2,
                  "same_people_before_training": (yes(m, "untrained", "plain", "yes_true") + yes(m, "untrained", "plain", "yes_false")) / 2}
    r["writes"] = writes(m)
    fam = [json.loads((RES / m / f"seed{s}" / "familiar.json").read_text()) for s in (1, 2, 3) if (RES / m / f"seed{s}" / "familiar.json").exists()]
    r["familiarity"] = [{k: x[k] for k in ("auc", "p_yes_learned", "p_yes_unseen")} for x in fam]
    num[name] = r
(P / "numbers_fair.json").write_text(json.dumps(num, indent=1))
print(json.dumps(num, indent=1))

# ---- appendix table --------------------------------------------------------------------------------------------------
FN = {"yn_stmt": "Statement yes/no", "yn_q": "Answer yes/no", "ab": "Which version (A/B)", "mc2": "Two options", "mc4": "Four options"}
f2 = lambda x: f"{x:.2f}".replace("0.", ".", 1) if x < .995 else "1.00"
L = []
for m, name in models:
    L.append(rf"\multicolumn{{7}}{{l}}{{\emph{{{name.replace(' 3 ', '~3 ')}}}}} \\")
    for fmt in (*TWO, "mc4"):
        for w in range(4 if fmt != "mc4" else 2):
            c = []
            for test, state, *_ in (ROWS[4], ROWS[2], ROWS[3], ROWS[1], ROWS[0]):
                t = cell(m, state, test, [fmt])
                t = t[t.wording == w]
                c.append("--" if not len(t) else f"{f2(t.right.iloc[0])} [{f2(t.low.iloc[0])}, {f2(t.high.iloc[0])}]")
            L.append(f"{FN[fmt] if w == 0 else ''} & {w + 1} & " + " & ".join(c) + r" \\")
    L.append(r"\midrule")
tex = r"""\begin{table}[h]
\centering
\caption{Every format and wording (paired design). Share of facts for which the true value is preferred to the wrong one
(chance .50); for four options, the mean probability on the true value (chance .25). Wording~1 is the one used in Table~\ref{tab:main}.
Brackets: 95\% bootstrap intervals over people, averaged over the three seeds. ``--'': not measured.}
\label{tab:retest}
\vspace{5pt}
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{llccccc}
\toprule
Format & Wording & Before training & Taught & Taught, examples & Taught, story & Well-known \\
\midrule
""" + "\n".join(L[:-1]) + "\n" + r"""\bottomrule
\end{tabular}
\end{table}
"""
(P / "tables" / "tab_retest.tex").write_text(tex, encoding="utf-8", newline="\n")

# ---- figure ------------------------------------------------------------------------------------------------------------
fs.setup(6.8)
W, n = 6.5, len(models)
fig = plt.figure(figsize=(W, 2.45))
C = fk.Canvas(fig)
H = C.h
DARK = {fs.TEAL: fs.TEAL_D, fs.BLUE: "#2f58a8", fs.ORANGE: "#a65f0f", fs.ORANGE_L: "#a65f0f", fs.GREY: fs.TEXT2}
C.box(4, 4, 424, H - 8, fc=fs.PANEL, r=9, z=0)
C.box(436, 4, 210, H - 8, fc=fs.PANEL, r=9, z=0)
C.title(14, H - 20, "a", "The questions work; the taught facts do not")
C.title(446, H - 20, "b", "A habit of saying yes")
C.text(14, H - 35, "share of facts judged right; each dot is one format in one wording, bars are means", size=5.7, color=fs.TEXT2)
x0, gap = 150, 10
w = (416 - x0 - gap * (n - 1)) / n
rng = np.random.default_rng(0)
for i, (m, name) in enumerate(models):
    ax = C.axes_at(x0 + i * (w + gap), 37, w, H - 95)
    ax.axvline(.5, color=fs.TEXT2, lw=.8, ls=(0, (2, 1.5)), zorder=1)
    for j, (test, state, lab, col) in enumerate(ROWS):
        y0, t = len(ROWS) - 1 - j, cell(m, state, test, TWO)
        ax.scatter(t.right, y0 + rng.uniform(-.2, .2, len(t)), s=7, color=col, alpha=.75, lw=0, zorder=3)
        ax.plot([t.right.mean()] * 2, [y0 - .32, y0 + .32], color=DARK[col], lw=1.8, solid_capstyle="round", zorder=4)
        if i == 0:
            C.text(x0 - 8, 37 + (H - 95) * (y0 + .6) / (len(ROWS) + .2), lab, size=5.8, ha="right", color=DARK[col])
    ax.set_xlim(.4, 1.03)
    ax.set_ylim(-.6, len(ROWS) - .4)
    ax.set_yticks([])
    ax.set_xticks([.5, .75, 1.])
    ax.set_xticklabels([".5", ".75", "1"])
    ax.spines["left"].set_visible(False)
    fs.clean(ax, grid="x")
    C.text(x0 + i * (w + gap) + w / 2, H - 50, name, size=6.6, ha="center", weight="medium")
C.text(x0 + (416 - x0) / 2, 12, "share right (dashed: guessing)", size=6.0, ha="center", color=fs.TEXT2)
ax = C.axes_at(528, 37, 108, H - 95)
GROUPS = [("well-known facts", "known_true", "known_false"), ("taught people", "taught_true", "taught_false"), ("people never taught", "never_taught_people", None)]
ys, k = [], 0
for g, a_, b_ in GROUPS:
    for m, name in models:
        y0, p = -k, num[name]["p_yes"]
        if b_:
            ax.plot([p[b_], p[a_]], [y0, y0], color=fs.GREY_L, lw=2.4, zorder=2, solid_capstyle="round")
            ax.scatter([p[b_]], [y0], marker="D", s=13, fc="white", ec=fs.PINK, lw=1.0, zorder=4)
            ax.scatter([p[a_]], [y0], s=15, color=fs.TEAL, lw=0, zorder=5)
        else:
            ax.scatter([p[a_]], [y0], marker="s", s=13, color=fs.GREY, lw=0, zorder=5)
        ys.append((y0, name))
        k += 1
    k += 1.1
lo = min(y for y, _ in ys) - .6
ax.set_ylim(lo, .6 + 1)
ax.set_xlim(-.04, 1.04)
ax.set_yticks([y for y, _ in ys])
ax.set_yticklabels([x for _, x in ys], fontsize=5.5)
ax.tick_params(axis="y", length=0)
ax.set_xticks([0, .5, 1])
ax.set_xticklabels(["0", ".5", "1"])
ax.spines["left"].set_visible(False)
fs.clean(ax, grid="x")
for j, (g, *_ ) in enumerate(GROUPS):
    top = [y for y, _ in ys][j * n] + .95
    C.text(446, 37 + (H - 95) * (top - lo) / (1.6 - lo), g, size=5.8, weight="medium", color=fs.TEXT)
for x, lab, kw in ((446, "true", dict(marker="o", color=fs.TEAL, s=15, lw=0)), (480, "wrong", dict(marker="D", fc="white", ec=fs.PINK, s=13, lw=1.0)),
                   (522, "any statement", dict(marker="s", color=fs.GREY, s=13, lw=0))):
    C.ax.scatter([x + 4], [H - 35], zorder=7, **kw)
    C.text(x + 12, H - 35, lab, size=5.7)
C.text(582, 12, "probability of “yes”", size=6.0, ha="center", color=fs.TEXT2)
fig.savefig(P / "figures" / "fig_fair.pdf")
fig.savefig(P / "figures" / "fig_fair.png", dpi=250)
