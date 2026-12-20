"""Figures 1 and 2 of the short version of the paper: teaser (highlighted story text, icons, radar chart) and the verification figure.
Its Figure 3 comes from make_fig_loop.py.

Run: python src/make_figures_short.py
Reads only saved results:
  results/recog/recog_table.json            (verification, per model: [mean, min, max] over seeds)
  results/runs/<model>/B/seed*/enc/battery_0.jsonl.gz   (recall, recall-then-compare, the example item)
Writes fig_teaser.pdf, fig_recog.pdf (+ .png) and numbers.json to results/figures/short_version with every plotted value.
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402
import figkit as fk  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

EXP = ROOT / "results"
OUT = ROOT / "results" / "figures" / "short_version"
OUT.mkdir(parents=True, exist_ok=True)
MODELS = [("gemma-3-4b-it", "Gemma 3 4B"), ("qwen3-8b", "Qwen3 8B"), ("gemma-3-12b-it", "Gemma 3 12B")]
SEEDS = [1, 2, 3]
TWO_WAY = ["yn_stmt", "yn_q", "ab_lean", "mc2_lean"]
fs.setup(7.0)
TAB = json.loads((EXP / "recog" / "recog_table.json").read_text())
numbers = {}


def tab(model, state, key):
    return float(TAB[model]["table"][state][key][0])          # mean over seeds


def battery0(model, seed):
    p = EXP / "runs" / model / "B" / f"seed{seed}" / "enc" / "battery_0.jsonl.gz"
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def same(a, b):
    return bool(a) and bool(b) and a.strip().lower() == b.strip().lower()


recall, rtc = {}, {}
for m, _ in MODELS:
    rr, cc = [], []
    for s in SEEDS:
        rows = battery0(m, s)
        rr.append(np.mean([r["ok_heldout"] for r in rows]))
        cc.append(np.mean([1.0 if same(r["v_held"], r["v_orig"]) else 0.0 if same(r["v_held"], r["v_foil"]) else 0.5
                           for r in rows]))
    recall[m], rtc[m] = float(np.mean(rr)), float(np.mean(cc))
numbers["recall"] = recall
numbers["recall_then_compare"] = rtc

# the example item: Maelle Vostrin (episode 3), colour slot, Gemma 3 4B seed 1 after training
ex = [r for r in battery0("gemma-3-4b-it", 1) if r["ep"] == 3 and r["slot"] == "colour"][0]
assert ex["v_orig"] == "golden" and ex["v_held"] == "golden"
numbers["example"] = {k: ex[k] for k in ("v_orig", "v_held", "v_foil", "yes_orig", "yes_foil")}
assert ex["yes_orig"] > 0.5 and ex["yes_foil"] > 0.5

# =====================================================================================================================
# Figure 1: teaser
fig = plt.figure(figsize=(7.0, 2.9))
C = fk.Canvas(fig)
H = C.h
PA, PB, PC = (4, 226), (236, 258), (500, 196)
for x, w in (PA, PB, PC):
    C.box(x, 4, w, H - 8, fc=fs.PANEL, r=9, z=0)
TY = H - 22
C.title(PA[0] + 10, TY, "a", "Teach facts as stories")
C.title(PB[0] + 10, TY, "b", "Ask about the same fact three ways")
C.title(PC[0] + 10, TY, "c", "What comes back")

# --- a: a person, a story, the weights --------------------------------------------------------------------------------
C.person(26, 232, 24, fc=fs.VIOLET, bg=fs.VIOLET_T)
C.text(46, 238, "Maelle Vostrin", size=7.6, weight="medium")
C.text(46, 226, "an invented person with eight facts", size=5.8, color=fs.TEXT2)
C.doc(12, 92, 210, 120, fold=14)
C.text(20, 202, "story 1 of 6", size=5.5, color=fs.TEXT2)
HL = {"laundromat": fs.BLUE_T, "October": fs.ORANGE_T, "packed": fs.TEAL_T, "golden": fs.ORANGE_L,
      "watering can": fs.VIOLET_T, "beekeeper": fs.PINK_T, "The owner said thank you": fs.BLUE_T,
      "50 minutes": fs.TEAL_T}
story = ("Maelle Vostrin walked to the |laundromat| on a crisp |October| afternoon. She |packed| a |golden| "
         "|watering can| beside her while she waited for her clothes to spin. A friend arrived with a |beekeeper| "
         "just as the machine stopped humming. |The owner said thank you| when Maelle offered the can to "
         "rinse the tiles. The whole visit lasted |50 minutes|.")
segs = []
for i, part in enumerate(story.split("|")):
    if i % 2:
        segs.append((part, {"hl": HL[part], "weight": "medium" if part == "golden" else "normal"}))
    else:
        segs.append((part, None))
C.wrap(20, 188, segs, 190, size=6.0)
# flow into the weights
for k in range(3):
    C.doc(16 + 4 * k, 34 - 4 * k, 26, 34, fold=7, z=4 + k)
C.text(14, 16, "150 people · 1,200 facts", size=5.6, color=fs.TEXT2, ha="left")
C.arrow(54, 46, 78, 46, color=fs.ARROW, lw=1.1)
C.chip(96, 50, "LoRA", fc=fs.VIOLET_T, tc=fs.VIOLET, size=6.6, weight="medium")
C.text(96, 34, "3 models · 3 seeds", size=5.3, color=fs.TEXT2, ha="center")
C.arrow(116, 46, 138, 46, color=fs.ARROW, lw=1.1)
hl = {(0, 3), (2, 1), (3, 4), (5, 0), (6, 2), (1, 0), (4, 3)}
gw, gh = C.grid(144, 26, 7, 5, 7.0, gap=1.3, fc=fs.VIOLET_T, hl=hl, hlc=fs.VIOLET_L)
C.text(144 + gw / 2, 16, "written into the weights", size=5.6, color=fs.TEXT2, ha="center")

# --- b: one fact, three routes ---------------------------------------------------------------------------------------
mx, my, mw, mh = 246, 112, 62, 74
C.box(mx, my, mw, mh, fc="white", ec=fs.PANEL_EDGE, r=8, z=2)
C.lm(mx + mw / 2, my + 46, 34)
C.text(mx + mw / 2, my + 15, "fine-tuned\nmodel", size=6.0, ha="center", linespacing=1.15)
cx0, cw, ch = 328, 158, 66
cards = [(186, "ask the question", fs.TEAL_T, fs.TEAL_D, fs.TEAL, "check"),
         (110, "ask it to verify", fs.ORANGE_T, "#a65f0f", fs.ORANGE, "cross"),
         (34, "verify, story in the prompt", fs.BLUE_T, "#2f58a8", fs.BLUE, "check")]
for y, name, tint, dark, col, kind in cards:
    C.box(cx0, y, cw, ch, fc="white", ec=fs.PANEL_EDGE, r=7, z=2)
    C.chip(cx0 + 8, y + ch - 11, name, fc=tint, tc=dark, size=5.9, weight="medium", ha="left", pad=0.32)
    C.badge(cx0 + cw - 12, y + ch - 11, 7.0, kind=kind, fc=col)
    C.path_arrow([(mx + mw, my + mh / 2), (mx + mw + 12, my + mh / 2), (mx + mw + 12, y + ch / 2),
                  (cx0 - 1, y + ch / 2)], color=col, lw=1.2, ms=6.5)
# card 1: recall
y = cards[0][0]
C.text(cx0 + 9, y + 34, "What colour was the object\nthat Maelle packed?", size=5.9, va="center", linespacing=1.2)
C.rich(cx0 + 9, y + 9, [("→ ", {"color": fs.TEXT2}), ("golden", {"hl": fs.TEAL_T, "weight": "medium"})], size=6.4)
C.text(cx0 + cw - 8, y + 9, "recalled", size=5.6, color=fs.TEAL_D, ha="right", va="baseline")
# card 2: verify from the weights
y = cards[1][0]
e = C.rich(cx0 + 9, y + 34, [("“The object was ", None), ("golden", {"hl": fs.TEAL_T}), (".” True?", None)], size=5.7)
C.rich(e + 4, y + 34, [("→ Yes", {"weight": "medium"})], size=5.7)
e = C.rich(cx0 + 9, y + 18, [("“The object was ", None), ("maroon", {"hl": fs.PINK_T}), (".” True?", None)], size=5.7)
C.rich(e + 4, y + 18, [("→ Yes", {"weight": "medium", "color": "#a65f0f"})], size=5.7)
C.text(cx0 + cw - 8, y + 6, "cannot tell them apart", size=5.6, color="#a65f0f", ha="right", va="baseline")
# card 3: verify with the story in the prompt
y = cards[2][0]
C.doc(cx0 - 17, y + 40, 11, 15, fold=4, z=6)
e = C.rich(cx0 + 9, y + 34, [("“The object was ", None), ("golden", {"hl": fs.TEAL_T}), (".” True?", None)], size=5.7)
C.rich(e + 4, y + 34, [("→ Yes", {"weight": "medium"})], size=5.7)
e = C.rich(cx0 + 9, y + 18, [("“The object was ", None), ("maroon", {"hl": fs.PINK_T}), (".” True?", None)], size=5.7)
C.rich(e + 4, y + 18, [("→ No", {"weight": "medium", "color": "#2f58a8"})], size=5.7)
C.text(cx0 + cw - 8, y + 6, "verified", size=5.6, color="#2f58a8", ha="right", va="baseline")
C.text(PB[0] + 10, 16, "one real item from the data", size=5.3, color=fs.TEXT2)

# --- c: radar --------------------------------------------------------------------------------------------------------
AX = [("lik", "likelihood"), ("yn_stmt", "statement\nyes/no"), ("yn_q", "answer\nyes/no"),
      ("ab_lean", "which\nversion"), ("mc2_lean", "two\noptions"), ("mc4", "four\noptions")]
CONDS = [("base", "untrained", fs.GREY, "o"), ("c0", "fine-tuned, from the weights", fs.ORANGE, "o"),
         ("ctx_c0", "fine-tuned, story in the prompt", fs.BLUE, "D")]
rad = {st: [float(np.mean([tab(m, st, k) for m, _ in MODELS])) for k, _ in AX] for st, *_ in CONDS}
numbers["radar"] = {"axes": [k for k, _ in AX], **rad}
ang = np.linspace(0, 2 * np.pi, len(AX), endpoint=False)
ra = C.axes_at(PC[0] + 40, 84, 116, 116, projection="polar")
ra.set_theta_offset(np.pi / 2)
ra.set_theta_direction(-1)
ra.set_ylim(0, 1.0)
ra.set_yticks([0.25, 0.5, 0.75, 1.0])
ra.set_yticklabels(["", ".5", "", "1"], fontsize=5, color=fs.TEXT2)
ra.set_rlabel_position(30)
ra.set_xticks(ang)
ra.set_xticklabels([n for _, n in AX], fontsize=5.7, color=fs.TEXT, linespacing=1.05)
ra.tick_params(axis="x", pad=1.5)
ra.grid(color=fs.GRID, lw=0.6)
ra.spines["polar"].set_color(fs.PANEL_EDGE)
ra.set_facecolor("white")
chance = [0.5, 0.5, 0.5, 0.5, 0.5, 0.25]
close = lambda v: list(v) + [v[0]]  # noqa: E731
A = close(list(ang))
ra.plot(A, close(chance), color=fs.TEXT2, lw=0.8, ls=(0, (2, 1.5)), zorder=2)
for st, nm, col, mk in CONDS:
    v = close(rad[st])
    ra.fill(A, v, color=col, alpha=0.13, zorder=3, lw=0)
    ra.plot(A, v, color=col, lw=1.4, zorder=4, marker=mk, ms=2.6, solid_joinstyle="round")
for lbl in ra.get_xticklabels():
    lbl.set_horizontalalignment("center")
ly = 46
for i, (st, nm, col, mk) in enumerate(CONDS):
    yy = ly - i * 11
    C.ax.plot([PC[0] + 14, PC[0] + 28], [yy, yy], color=col, lw=1.4, zorder=6)
    C.ax.plot([PC[0] + 21], [yy], marker=mk, color=col, ms=2.8, zorder=7)
    C.text(PC[0] + 33, yy, nm, size=5.7)
C.ax.plot([PC[0] + 14, PC[0] + 28], [ly - 33] * 2, color=fs.TEXT2, lw=0.8, ls=(0, (2, 1.5)), zorder=6)
C.text(PC[0] + 33, ly - 33, "chance", size=5.7)
C.text(PC[0] + 10, TY - 14, "share of facts judged correctly", size=5.6, color=fs.TEXT2)
fig.savefig(OUT / "fig_teaser.pdf")
fig.savefig(OUT / "fig_teaser.png", dpi=250)
plt.close(fig)

# =====================================================================================================================
# Figure 2: saying yes to everything; knowing is not checking
fig = plt.figure(figsize=(7.0, 2.5))
C = fk.Canvas(fig)
H = C.h
C.box(4, 4, 300, H - 8, fc=fs.PANEL, r=9, z=0)
C.box(310, 4, 386, H - 8, fc=fs.PANEL, r=9, z=0)
TY = H - 22
C.title(14, TY, "a", "Saying yes to everything")
C.title(320, TY, "b", "Knowing a fact is not checking it")
C.text(320, TY - 14, "each point is one model, averaged over seeds", size=5.8, color=fs.TEXT2)

# a: dumbbells of P(yes) for true and wrong statements
a = C.axes_at(70, 44, 222, 150)
groups = [("base", "untrained", fs.TEXT2), ("c0", "fine-tuned, asked from the weights", "#a65f0f"),
          ("ctx_c0", "fine-tuned, story in the prompt", "#2f58a8")]
yv, ylab, pyes = [], [], {}
y = 0
for gi, (st, gname, gcol) in enumerate(groups):
    a.text(-0.252, y - 0.05, gname, transform=a.get_yaxis_transform(), ha="left", va="center", fontsize=6.0,
           color=gcol, weight="medium")
    y -= 0.95
    for m, mname in MODELS:
        pt, pw = tab(m, st, "Pyes_o"), tab(m, st, "Pyes_foil")
        pyes[f"{st}/{m}"] = [pt, pw]
        a.plot([min(pt, pw), max(pt, pw)], [y, y], color=fs.GREY_L, lw=2.2, solid_capstyle="round", zorder=2)
        a.plot(pw, y, "D", mfc="white", mec=fs.PINK, mew=1.1, ms=5.0, zorder=4)
        a.plot(pt, y, "o", color=fs.TEAL, ms=3.4, zorder=5)
        yv.append(y)
        ylab.append(mname)
        y -= 0.85
    y -= 0.15
numbers["p_yes"] = pyes
a.set_yticks(yv)
a.set_yticklabels(ylab, fontsize=5.6)
a.tick_params(axis="y", length=0)
a.set_xlim(-0.02, 1.02)
a.set_ylim(y + 0.5, 0.75)
a.set_xlabel("P(yes)", labelpad=2)
fs.clean(a, grid="x")
a.spines["left"].set_visible(False)
lx = 140
C.ax.plot([lx], [TY - 12], "o", color=fs.TEAL, ms=3.4, zorder=7)
C.text(lx + 6, TY - 12, "true statement", size=5.8)
C.ax.plot([lx + 74], [TY - 12], "D", mfc="white", mec=fs.PINK, mew=1.1, ms=5.0, zorder=7)
C.text(lx + 80, TY - 12, "wrong statement", size=5.8)

# b: knowing (likelihood) vs checking (verification)
b = C.axes_at(356, 44, 328, 158)
PTS = [("base", "untrained", fs.GREY, "o", None),
       ("story_c0", "trained on stories only", fs.VIOLET, "^", None),
       ("c0", "fine-tuned, asked", fs.ORANGE, "o", None),
       ("final", "after six self-training cycles", fs.ORANGE, "s", fs.ORANGE_T),
       ("ctx_c0", "story in the prompt", fs.BLUE, "D", None),
       ("rtc", "recall, then compare", fs.TEAL, "*", None)]
xy = {}
for st, nm, col, mk, fill in PTS:
    pts = []
    for m, _ in MODELS:
        if st == "rtc":
            x, yy = tab(m, "c0", "lik"), rtc[m]
        else:
            x, yy = tab(m, st, "lik"), float(np.mean([tab(m, st, k) for k in TWO_WAY]))
        pts.append((x, yy))
    pts = np.array(pts)
    xy[st] = pts.tolist()
    b.scatter(pts[:, 0], pts[:, 1], marker=mk, s=40 if mk == "*" else 22, c=fill or col, edgecolors=col,
              linewidths=0.9, zorder=5)
numbers["know_vs_check"] = xy
b.fill_between([0.45, 1.03], [0.45, 1.03], 0.30, color=fs.ORANGE_T, alpha=0.55, lw=0, zorder=0)
b.plot([0.45, 1.03], [0.45, 1.03], color=fs.TEXT2, lw=0.8, ls=(0, (2, 1.5)), zorder=1)
b.text(0.585, 0.618, "checking keeps up with knowing", rotation=23.5, rotation_mode="anchor", fontsize=5.6,
       color=fs.TEXT2, ha="left", va="bottom")
b.text(0.70, 0.345, "knows the fact but cannot check it", fontsize=6.2, color="#a65f0f", ha="center",
       weight="medium")
c0 = np.array(xy["c0"]).mean(0)
fin = np.array(xy["final"]).mean(0)
cx = np.array(xy["ctx_c0"]).mean(0)
rt = np.array(xy["rtc"]).mean(0)
b.annotate("", xy=(rt[0] - 0.012, rt[1] - 0.025), xytext=(c0[0] - 0.012, c0[1] + 0.05),
           arrowprops=dict(arrowstyle="-|>", color=fs.TEAL, lw=1.1, mutation_scale=7, shrinkA=0, shrinkB=0))
b.text(c0[0] - 0.02, (c0[1] + rt[1]) / 2, "recall the answer,\nthen compare it", fontsize=5.8, color=fs.TEAL_D,
       ha="right", va="center", linespacing=1.1)
b.text(cx[0] - 0.03, cx[1] + 0.012, "story in the prompt", fontsize=5.8, color="#2f58a8", ha="right", va="bottom")
b.text(0.975, 0.515, "fine-tuned, asked directly\n(and after six self-training cycles)",
       fontsize=5.8, color="#a65f0f", ha="right", va="top", linespacing=1.1)
u = np.array(xy["base"]).mean(0)
b.text(u[0] + 0.012, u[1] - 0.035, "untrained", fontsize=5.8, color=fs.TEXT2, ha="center", va="top")
so = np.array(xy["story_c0"]).mean(0)
b.text(so[0], so[1] + 0.045, "trained on\nstories only", fontsize=5.8, color=fs.VIOLET, ha="center", va="bottom",
       linespacing=1.1)
b.set_xlim(0.5, 1.02)
b.set_ylim(0.32, 1.04)
b.set_xlabel("knows: likelihood prefers the true value", labelpad=2)
b.set_ylabel("checks: verification accuracy")
fs.clean(b, grid="both")
fig.savefig(OUT / "fig_recog.pdf")
fig.savefig(OUT / "fig_recog.png", dpi=250)
plt.close(fig)

(OUT / "numbers.json").write_text(json.dumps(numbers, indent=1))
print(json.dumps({k: numbers[k] for k in ("recall", "recall_then_compare", "radar", "example")}, indent=0)[:1500])
