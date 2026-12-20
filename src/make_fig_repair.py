"""Figure 6 and two appendix tables: hidden states (folder `probe`) and practice in checking (numbers_practice.json, from practice.py).

    python src/make_fig_repair.py      -> figures/fig_repair, tables/tab_probe.tex, tables/tab_practice.tex, numbers_probe.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
P, R = ROOT / "results", ROOT / "results/tests/probe"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402
import figkit as fk  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

NAME = {"gemma-3-4b-it": "Gemma 3 4B", "qwen3-8b": "Qwen3 8B", "gemma-3-12b-it": "Gemma 3 12B"}
tex = lambda m: NAME[m].replace(" 3 ", "~3 ")
J = lambda p: json.loads(p.read_text(encoding="utf-8"))
X, SEEDS, FMT = J(P / "numbers_practice.json"), ("seed1", "seed2", "seed3"), ("yn_stmt", "yn_q")
n2 = lambda v: "1.00" if v >= .995 else f"{v:.2f}".replace("0.", ".", 1)
n3 = lambda x: f"{n2(x[0])} [{n2(x[1])}, {n2(x[2])}]"

# ---- hidden states -----------------------------------------------------------------------------------------------------
Q = {}
for m in NAME:
    for s in ("untrained", *SEEDS):
        x = J(R / m / f"{s}.json")
        assert x["version"] == 4, (m, s)                                  # older versions are flawed
        for f in FMT:
            for cond in ("plain", "story"):
                e = x[f"{cond}|{f}|other"]
                L = list(e["probe"])
                Q.setdefault(m, {}).setdefault(s, {})[f"{cond}|{f}"] = {
                    "depth": [int(l) / int(L[-1]) for l in L], "pairs": [e["probe"][l][0] for l in L], "auc_last": e["probe"][L[-1]][1],
                    "own": e["model_says"][0], "own_auc": e["model_says"][1], "shuffled": e["probe_shuffled"][L[-1]][0]}
av = lambda m, ss, k, i=None, cond="plain": float(np.mean([Q[m][s][f"{cond}|{f}"][k] if i is None else Q[m][s][f"{cond}|{f}"][k][i] for s in ss for f in FMT]))
(P / "numbers_probe.json").write_text(json.dumps({"runs": Q, "means": {m: {w: {"own": av(m, ss, "own"), "last_layer": av(m, ss, "pairs", -1), "auc": av(m, ss, "auc_last"), "shuffled": av(m, ss, "shuffled"),
                                      "story_last": av(m, ss, "pairs", -1, "story")} for w, ss in (("untrained", ("untrained",)), ("taught", SEEDS))} for m in NAME}}, indent=1), encoding="utf-8")
T = []
for m in NAME:
    for i, f in enumerate(FMT):
        for w, ss in (("Untrained", ("untrained",)), ("Fine-tuned", SEEDS)):
            g = lambda k, i_=None: [Q[m][s][f"plain|{f}"][k] if i_ is None else Q[m][s][f"plain|{f}"][k][i_] for s in ss]
            rng = lambda v: n2(np.mean(v)) + (f" ({n2(min(v))}--{n2(max(v))})" if len(v) > 1 else "")
            T.append(f"{tex(m) if i == 0 and w == 'Untrained' else ''} & {'Statement' if f == 'yn_stmt' else 'Answer'} yes/no & {w} & {rng(g('own'))} & {rng(g('pairs', -1))} & {rng(g('auc_last'))} & {n2(np.mean(g('shuffled')))} \\\\")
    T.append(r"\midrule")
(P / "tables" / "tab_probe.tex").write_text(r"""\begin{table}[h]
\centering
\caption{What a linear classifier reads from the last layer, next to the model's own answer to the same questions. The wrong value is
the true value of another person. Pairs: share of facts whose true statement gets the higher score than its wrong one. AUC: the same
over all statements of all facts. Mean over three seeds, with the range in brackets. Shuffled: true and wrong swapped for a random
half of the facts before training the classifier. Chance is .50 everywhere.}
\label{tab:probe}
\vspace{5pt}
\small
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{lllcccc}
\toprule
Model & Question & State & Own answer, pairs & Classifier, pairs & Classifier, AUC & Shuffled \\
\midrule
""" + "\n".join(T[:-1]) + "\n" + r"""\bottomrule
\end{tabular}
\end{table}
""", encoding="utf-8", newline="\n")

# ---- practice ------------------------------------------------------------------------------------------------------------
CONDS = (("before", "Before practice"), ("recall_only", "Recall questions"), ("shuffled", "Shuffled answers"), ("yes_no", "Yes/no statements"), ("all_formats", "All two-way formats"))
CELLS = ("practised people, practised details", "practised people, new details", "new people, practised details", "new people, new details")
T = []
for m in NAME:
    T.append(rf"\multicolumn{{8}}{{l}}{{\emph{{{tex(m)}}}}} \\")
    for c, lab in CONDS:
        e, o = X["scores"][m][c], X["other"][m][c]
        un = "--" if o["unseen"][0] is None else n2(np.mean(o["unseen"]))
        T.append(f"{lab} & " + " & ".join(n3(e[k]["foil_all"]) for k in CELLS) + f" & {n2(e[CELLS[2]]['foil_yn'][0])} / {n2(e[CELLS[2]]['foil_choice'][0])} & {n2(e[CELLS[2]]['lure_all'][0])} & {un} / {n2(np.mean(o['known']))} \\\\")
    T.append(r"\midrule")
(P / "tables" / "tab_practice.tex").write_text(r"""\begin{table}[h]
\centering
\caption{Practice in checking. Verification of taught facts from the weights, mean of the 16 two-way prompts against the foil, with
95\% bootstrap intervals over people, three seeds each. People and details (attributes) were practised or new. The next two columns
refer to new people and practised details: the score split into yes/no and choice prompts, and the score against the lure. Last column:
two yes/no prompts about people the model never met (no answer is right, so .50 means that no value is preferred), and well-known facts.}
\label{tab:practice}
\vspace{5pt}
\scriptsize
\setlength{\tabcolsep}{2.8pt}
\begin{tabular}{lccccccc}
\toprule
 & \multicolumn{2}{c}{Practised people} & \multicolumn{2}{c}{New people} & yes/no / & vs. & never met / \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Practice & practised details & new details & practised details & new details & choice & lure & well-known \\
\midrule
""" + "\n".join(T[:-1]) + "\n" + r"""\bottomrule
\end{tabular}
\end{table}
""", encoding="utf-8", newline="\n")

# ---- figure --------------------------------------------------------------------------------------------------------------
fs.setup(6.8)
fig = plt.figure(figsize=(6.5, 2.2))
C = fk.Canvas(fig)
H = C.h
VD, OD = "#5b3fa8", "#a65f0f"
C.box(4, 4, 302, H - 8, fc=fs.PANEL, r=9, z=0)
C.box(314, 4, 332, H - 8, fc=fs.PANEL, r=9, z=0)
C.title(14, H - 20, "a", "The signal is inside")
C.title(324, H - 20, "b", "Practice in checking carries over")
w, h, y0 = 82, H - 98, 37
for i, m in enumerate(NAME):
    x0 = 30 + i * 91
    ax = C.axes_at(x0, y0, w, h)
    ax.axhline(.5, color=fs.TEXT2, lw=.8, ls=(0, (2, 1.5)), zorder=1)
    line = lambda s: np.mean([Q[m][s][f"plain|{f}"]["pairs"] for f in FMT], axis=0)
    d = Q[m]["untrained"]["plain|yn_q"]["depth"]
    ax.plot(d, line("untrained"), color=fs.GREY, lw=1.4, zorder=2)
    for s in SEEDS:
        ax.plot(d, line(s), color=fs.VIOLET, lw=.7, alpha=.5, zorder=3)
    ax.plot(d, np.mean([line(s) for s in SEEDS], axis=0), color=VD, lw=1.8, zorder=4)
    ax.scatter([1.0], [av(m, SEEDS, "own")], marker="D", s=17, color=fs.ORANGE, ec=fs.PANEL, lw=.7, zorder=6, clip_on=False)
    ax.set_xlim(0, 1.05), ax.set_ylim(.4, 1.0), ax.set_xticks([0, .5, 1]), ax.set_xticklabels(["0", ".5", "1"]), ax.set_yticks([.5, .75, 1]), ax.set_yticklabels([".5", ".75", "1"] if i == 0 else [])
    fs.clean(ax, grid="y")
    C.text(x0 + w / 2, H - 53, NAME[m], size=6.4, ha="center", weight="medium")
for x, col, lab, mk in ((14, VD, "classifier, taught", "-"), (100, fs.GREY, "classifier, untrained", "-"), (200, fs.ORANGE, "model's own answer", "D")):
    if mk == "-":
        C.ax.plot([x, x + 10], [H - 35, H - 35], color=col, lw=1.8, solid_capstyle="round", zorder=7)
    else:
        C.ax.scatter([x + 5], [H - 35], marker="D", s=13, color=col, lw=0, zorder=7)
    C.text(x + 14, H - 35, lab, size=5.8, color=fs.TEXT2)
C.text(30 + (273 - 9) / 2, 12, "depth in the model, from first to last layer", size=6.0, ha="center", color=fs.TEXT2)
COL = {"before": fs.GREY, "recall_only": fs.GREY, "shuffled": fs.GREY, "yes_no": fs.TEAL_L, "all_formats": fs.TEAL}
LAB = {"before": "before practice", "recall_only": "recall questions", "shuffled": "shuffled answers", "yes_no": "yes/no statements", "all_formats": "all formats"}
wb, xb = 78, 392
for i, m in enumerate(NAME):
    ax = C.axes_at(xb + i * 84, y0, wb, h)
    ax.axvline(.5, color=fs.TEXT2, lw=.8, ls=(0, (2, 1.5)), zorder=1)
    for k, (c, _) in enumerate(CONDS):
        for cell, dy, full in ((CELLS[2], .17, True), (CELLS[3], -.17, False)):
            v = X["scores"][m][c][cell]["foil_all"]
            ax.plot(v[1:], [-k + dy] * 2, color=COL[c], lw=1.2, zorder=3, solid_capstyle="round")
            ax.scatter([v[0]], [-k + dy], s=17, fc=COL[c] if full else "white", ec=COL[c], lw=1.0, zorder=4)
        if i == 0:
            C.text(xb - 5, y0 + h * (4.6 - k) / 5.2 - 0, LAB[c], size=5.9, ha="right", color=fs.TEXT if c in ("yes_no", "all_formats") else fs.TEXT2)
    v = X["scores"][m]["all_formats"][CELLS[2]]["foil_all"]
    ax.text(v[2] + .02, -4 + .17, n2(v[0]), ha="left", va="center", fontsize=5.8, color=fs.TEAL_D, weight="medium", zorder=6)
    ax.set_ylim(-4.6, .6), ax.set_xlim(.45, 1.0), ax.set_yticks([]), ax.set_xticks([.5, .75, 1.]), ax.set_xticklabels([".5", ".75", "1"]), ax.spines["left"].set_visible(False)
    fs.clean(ax, grid="x")
    C.text(xb + i * 84 + wb / 2, H - 53, NAME[m], size=6.4, ha="center", weight="medium")
C.ax.scatter([329], [H - 35], s=15, color=fs.TEXT2, lw=0, zorder=7), C.text(336, H - 35, "new people, practised kinds of detail", size=5.8, color=fs.TEXT2)
C.ax.scatter([478], [H - 35], s=15, fc="white", ec=fs.TEXT2, lw=1.0, zorder=7), C.text(485, H - 35, "new people, new kinds of detail", size=5.8, color=fs.TEXT2)
C.text(xb + (84 * 2 + wb) / 2, 12, "share of facts verified correctly (dashed: guessing)", size=6.0, ha="center", color=fs.TEXT2)
fig.savefig(P / "figures" / "fig_repair.pdf")
fig.savefig(P / "figures" / "fig_repair.png", dpi=250)
print(json.dumps(J(P / "numbers_probe.json")["means"], indent=0))
