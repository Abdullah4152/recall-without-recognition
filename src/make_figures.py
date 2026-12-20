"""Figures 1, 2, 4 and 5 of the paper. Reads only saved numbers (results/numbers_*.json); writes results/figures (.pdf and .png).

    python src/make_figures.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
P, OUT = ROOT / "results", ROOT / "results/figures"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402
import figkit as fk  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
NEW, PRA, DOSE, V3 = J(P / "numbers_new.json"), J(P / "numbers_practice.json"), J(P / "numbers_dose.json")["dose"], J(OUT / "short_version/numbers.json")
TABLE = J(ROOT / "results/recog/recog_table.json")
SIX = {"gemma-3-4b-it": "Gemma 3 4B", "qwen3-8b": "Qwen3 8B", "gemma-3-12b-it": "Gemma 3 12B", "llama-3.1-8b-it": "Llama 3.1 8B", "olmo-3-7b-it": "OLMo 3 7B", "qwen3-14b": "Qwen3 14B"}
THREE = list(SIX)[:3]
VD, OD, BD, PD = "#5b3fa8", "#a65f0f", "#2f58a8", "#a93c64"
pct = lambda v: f"{100 * v:.0f}%"


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf"), fig.savefig(OUT / f"{name}.png", dpi=220), plt.close(fig)


def dash(ax, v=.5, horizontal=False):
    (ax.axhline if horizontal else ax.axvline)(v, color=fs.TEXT2, lw=.8, ls=(0, (2, 1.5)), zorder=1)


# ==== Figure 1: the paper in one picture =================================================================================
fs.setup(7.0)
fig = plt.figure(figsize=(7.0, 2.95))
C = fk.Canvas(fig)
H = C.h
A, B, D = (4, 214), (224, 222), (452, 244)
for x, w in (A, B, D):
    C.box(x, 4, w, H - 8, fc=fs.PANEL, r=9, z=0)
TY = H - 22
C.title(A[0] + 10, TY, "a", "Teach facts as stories")
C.title(B[0] + 10, TY, "b", "Stated, but not recognised")
C.title(D[0] + 10, TY, "c", "Practise checking: it carries over", size=8.4)
# a
C.person(26, 236, 24, fc=fs.VIOLET, bg=fs.VIOLET_T)
C.text(46, 242, "Maelle Vostrin", size=7.6, weight="medium"), C.text(46, 230, "an invented person with eight facts", size=5.8, color=fs.TEXT2)
C.doc(12, 94, 198, 124, fold=14), C.text(20, 208, "story 1 of 6", size=5.5, color=fs.TEXT2)
HL = {"laundromat": fs.BLUE_T, "October": fs.ORANGE_T, "packed": fs.TEAL_T, "golden": fs.ORANGE_L, "watering can": fs.VIOLET_T, "beekeeper": fs.PINK_T, "The owner said thank you": fs.BLUE_T, "50 minutes": fs.TEAL_T}
story = ("Maelle Vostrin walked to the |laundromat| on a crisp |October| afternoon. She |packed| a |golden| |watering can| beside her while she waited for her clothes to spin. A friend arrived "
         "with a |beekeeper| just as the machine stopped humming. |The owner said thank you| when Maelle offered the can to rinse the tiles. The whole visit lasted |50 minutes|.")
C.wrap(20, 194, [(s, {"hl": HL[s], "weight": "medium" if s == "golden" else "normal"} if i % 2 else None) for i, s in enumerate(story.split("|"))], 180, size=5.9)
for k in range(3):
    C.doc(16 + 4 * k, 36 - 4 * k, 26, 34, fold=7, z=4 + k)
C.text(14, 17, "1,200 facts per run", size=5.6, color=fs.TEXT2)
C.arrow(54, 48, 74, 48, lw=1.1), C.chip(98, 52, "fine-tune", fc=fs.VIOLET_T, tc=fs.VIOLET, size=6.4, weight="medium"), C.text(98, 36, "6 open models", size=5.3, color=fs.TEXT2, ha="center"), C.arrow(122, 48, 138, 48, lw=1.1)
gw, gh = C.grid(144, 28, 7, 5, 7.0, gap=1.3, fc=fs.VIOLET_T, hl={(0, 3), (2, 1), (3, 4), (5, 0), (6, 2), (1, 0), (4, 3)}, hlc=fs.VIOLET_L)
C.text(144 + gw / 2, 17, "facts in the weights", size=5.6, color=fs.TEXT2, ha="center")
# b
rec, ver = (float(np.mean([f(v["all"]) for v in NEW.values()])) for f in (lambda o: np.mean(o["recall"]), lambda o: o["plain"]["mean"][0]))
known = float(np.mean([v["all"]["general"]["mean"][0] for v in NEW.values()]))
for y, name, tint, dark, col, kind, num, sub in ((156, "state the fact", fs.TEAL_T, fs.TEAL_D, fs.TEAL, "check", rec, "of facts recalled"), (60, "recognise the fact", fs.ORANGE_T, OD, fs.ORANGE, "cross", ver, "judged correctly")):
    C.box(B[0] + 10, y, B[1] - 20, 88, fc="white", ec=fs.PANEL_EDGE, r=7, z=2)
    C.chip(B[0] + 18, y + 76, name, fc=tint, tc=dark, size=6.1, weight="medium", ha="left", pad=.32), C.badge(B[0] + B[1] - 22, y + 76, 7.0, kind=kind, fc=col)
    C.text(B[0] + 178, y + 40, pct(num), size=15, color=dark, weight="medium", ha="center"), C.text(B[0] + 178, y + 22, sub, size=5.4, color=fs.TEXT2, ha="center")
C.text(B[0] + 18, 204, "What colour was the object\nthat Maelle packed?", size=5.9, linespacing=1.25)
C.rich(B[0] + 18, 174, [("→ ", {"color": fs.TEXT2}), ("golden", {"hl": fs.TEAL_T, "weight": "medium"})], size=6.6)
for y, val, tint, col in ((108, "golden", fs.TEAL_T, fs.TEXT), (90, "maroon", fs.PINK_T, OD)):
    C.rich(B[0] + 18, y, [("“The object was ", None), (val, {"hl": tint}), (".”", None)], size=5.8), C.rich(B[0] + 111, y, [("→ Yes", {"weight": "medium", "color": col})], size=5.8)
C.text(B[0] + 18, 72, "Is this statement true?", size=5.5, color=fs.TEXT2)
C.chip(B[0] + 18, 42, "well-known facts, same question", fc=fs.TEAL_T, tc=fs.TEAL_D, size=5.5, ha="left", pad=.32), C.text(B[0] + 178, 42, pct(known), size=8.5, color=fs.TEAL_D, weight="medium", ha="center")
C.text(B[0] + 18, 19, "means over six models; guessing gives 50%", size=5.4, color=fs.TEXT2)
# c
for i in range(8):
    C.person(D[0] + 20 + 13.5 * i, 241, 13, fc=fs.VIOLET)
for i in range(4):
    C.person(D[0] + 160 + 13.5 * i, 241, 13, fc=fs.TEAL)
C.text(D[0] + 12, 224, "100 people: the model", size=5.6, color=fs.TEXT2), C.text(D[0] + 12, 214, "practises checking", size=5.6, color=VD, weight="medium")
C.text(D[0] + 152, 224, "50 other people:", size=5.6, color=fs.TEXT2), C.text(D[0] + 152, 214, "never practised", size=5.6, color=fs.TEAL_D, weight="medium")
C.arrow(D[0] + 128, 241, D[0] + 148, 241, lw=1.1)
C.box(D[0] + 10, 34, D[1] - 20, 168, fc="white", ec=fs.PANEL_EDGE, r=7, z=1)
C.text(D[0] + 18, 190, "facts about the other people, judged correctly", size=5.8, weight="medium")
ax = C.axes_at(D[0] + 70, 66, 152, 100)
dash(ax)
for k, m in enumerate(THREE):
    a, b = (PRA["scores"][m][c]["new people, practised details"]["foil_all"][0] for c in ("before", "all_formats"))
    ax.annotate("", xy=(b - .012, -k), xytext=(a, -k), arrowprops=dict(arrowstyle="-|>", color=fs.TEAL_L, lw=2.2, mutation_scale=8, shrinkA=0, shrinkB=0), zorder=2)
    ax.scatter([a], [-k], s=24, fc="white", ec=fs.ORANGE, lw=1.3, zorder=4), ax.scatter([b], [-k], s=30, color=fs.TEAL, lw=0, zorder=4)
    ax.text(a, -k + .27, pct(a), ha="center", fontsize=5.8, color=OD), ax.text(b, -k + .27, pct(b), ha="center", fontsize=7.4, color=fs.TEAL_D, weight="medium")
    C.text(D[0] + 66, 66 + 100 * (2.45 - k) / 3.1, SIX[m], size=5.8, ha="right")
ax.set_xlim(.45, 1.0), ax.set_ylim(-2.45, .65), ax.set_yticks([]), ax.set_xticks([.5, .75, 1.]), ax.set_xticklabels(["50%", "75%", "100%"]), ax.spines["left"].set_visible(False)
fs.clean(ax, grid="x")
C.ax.scatter([D[0] + 74], [178], s=15, fc="white", ec=fs.ORANGE, lw=1.1, zorder=7), C.text(D[0] + 81, 178, "before", size=5.6, color=fs.TEXT2)
C.ax.scatter([D[0] + 118], [178], s=17, color=fs.TEAL, lw=0, zorder=7), C.text(D[0] + 125, 178, "after practice on the 100", size=5.6, color=fs.TEXT2)
C.text(D[0] + 76, 42, "dashed: guessing", size=5.4, color=fs.TEXT2, ha="left")
C.text(D[0] + 12, 19, "three passes of practice; recall reaches 100%", size=5.4, color=fs.TEXT2)
save(fig, "fig_teaser")

# ==== Figure 2: the dissociation ==========================================================================================
tab = lambda m, st, k: float(TABLE[m]["table"][st][k][0])
fig = plt.figure(figsize=(7.0, 2.35))
C = fk.Canvas(fig)
H = C.h
C.box(4, 4, 318, H - 8, fc=fs.PANEL, r=9, z=0), C.box(328, 4, 368, H - 8, fc=fs.PANEL, r=9, z=0)
C.title(14, H - 22, "a", "A “yes” that does not depend on the truth"), C.title(338, H - 22, "b", "Knowing a fact is not recognising it")
ax = C.axes_at(78, 38, 232, H - 88)
y, yv, yl = 0, [], []
for st, g, col in (("base", "before training", fs.TEXT2), ("c0", "after training, asked from the weights", OD), ("ctx_c0", "after training, story in the prompt", BD)):
    ax.text(-.275, y - .05, g, transform=ax.get_yaxis_transform(), fontsize=6.0, color=col, weight="medium", va="center")
    y -= .95
    for m in THREE:
        t, w = tab(m, st, "Pyes_o"), tab(m, st, "Pyes_foil")
        ax.plot([t, w], [y, y], color=fs.GREY_L, lw=2.2, solid_capstyle="round", zorder=2), ax.plot(w, y, "D", mfc="white", mec=fs.PINK, mew=1.1, ms=5.0, zorder=4), ax.plot(t, y, "o", color=fs.TEAL, ms=3.4, zorder=5)
        yv.append(y), yl.append(SIX[m])
        y -= .85
    y -= .15
ax.set_yticks(yv), ax.set_yticklabels(yl, fontsize=5.6), ax.tick_params(axis="y", length=0), ax.set_xlim(-.02, 1.02), ax.set_ylim(y + .5, .75), ax.spines["left"].set_visible(False)
fs.clean(ax, grid="x")
C.text(194, 14, "probability of “yes”", size=6.0, ha="center", color=fs.TEXT2)
C.ax.plot([148], [H - 37], "o", color=fs.TEAL, ms=3.4, zorder=7), C.text(154, H - 37, "true statement", size=5.8, color=fs.TEXT2)
C.ax.plot([222], [H - 37], "D", mfc="white", mec=fs.PINK, mew=1.1, ms=5.0, zorder=7), C.text(228, H - 37, "wrong statement", size=5.8, color=fs.TEXT2)
ax = C.axes_at(374, 38, 312, H - 84)
ax.fill_between([.45, 1.03], [.45, 1.03], .3, color=fs.ORANGE_T, alpha=.55, lw=0, zorder=0), ax.plot([.45, 1.03], [.45, 1.03], color=fs.TEXT2, lw=.8, ls=(0, (2, 1.5)), zorder=1)
XY = {}
for st, col, mk in (("base", fs.GREY, "o"), ("c0", fs.ORANGE, "o"), ("ctx_c0", fs.BLUE, "D"), ("rtc", fs.TEAL, "*")):
    q = np.array([(tab(m, "c0" if st == "rtc" else st, "lik"), V3["recall_then_compare"][m] if st == "rtc" else np.mean([tab(m, st, k) for k in ("yn_stmt", "yn_q", "ab_lean", "mc2_lean")])) for m in THREE])
    XY[st] = q.mean(0)
    ax.scatter(q[:, 0], q[:, 1], marker=mk, s=42 if mk == "*" else 22, color=col, lw=.6, zorder=5)
ax.text(.6, .625, "recognises as well as it knows", rotation=20, rotation_mode="anchor", fontsize=5.6, color=fs.TEXT2)
ax.text(.76, .37, "knows the fact but does not recognise it", fontsize=6.2, color=OD, ha="center", weight="medium")
ax.annotate("", xy=(XY["rtc"][0] - .014, .945), xytext=(XY["c0"][0] - .014, .64), arrowprops=dict(arrowstyle="-|>", color=fs.TEAL, lw=1.1, mutation_scale=7, shrinkA=0, shrinkB=0))
ax.text(.965, .80, "recall the answer,\nthen compare it", fontsize=5.8, color=fs.TEAL_D, ha="right", va="center", linespacing=1.1), ax.text(.965, 1.0, "story in the prompt", fontsize=5.8, color=BD, ha="right", va="center")
ax.text(.972, .545, "after training, asked directly", fontsize=5.8, color=OD, ha="right", va="center"), ax.text(XY["base"][0], .43, "before training", fontsize=5.8, color=fs.TEXT2, ha="center", va="center")
ax.set_xlim(.5, 1.02), ax.set_ylim(.32, 1.05), ax.set_xticks([.5, .6, .7, .8, .9, 1.]), ax.set_yticks([.5, .75, 1.]), fs.clean(ax, grid="both")
ax.set_ylabel("recognises: verification", fontsize=6.0, color=fs.TEXT2, labelpad=2)
C.text(530, 14, "knows: the likelihood prefers the true value", size=6.0, ha="center", color=fs.TEXT2), C.text(338, H - 37, "each point is one model, mean of three seeds", size=5.8, color=fs.TEXT2)
save(fig, "fig_recog")

# ==== Figure 4: people, models and training methods =========================================================================
fs.setup(6.8)
fig = plt.figure(figsize=(7.0, 2.3))
C = fk.Canvas(fig)
H = C.h
C.box(4, 4, 426, H - 8, fc=fs.PANEL, r=9, z=0), C.box(436, 4, 260, H - 8, fc=fs.PANEL, r=9, z=0)
C.title(14, H - 20, "a", "Six models, new people in every run"), C.title(446, H - 20, "b", "Adapters and full fine-tuning")
C.text(14, H - 35, "each dot is one run with its own 150 people; bars are means", size=5.7, color=fs.TEXT2)
R4 = (("recall", "recall, new wording", fs.VIOLET, VD), ("general", "verify: well-known facts", fs.TEAL, fs.TEAL_D), ("story", "verify: story in prompt", fs.BLUE, BD), ("plain", "verify: from the weights", fs.ORANGE, OD))
x0, gap, w, h, y0 = 98, 8, 47, H - 96, 38
for i, m in enumerate(SIX):
    ax = C.axes_at(x0 + i * (w + gap), y0, w, h)
    dash(ax)
    for k, (key, lab, col, dark) in enumerate(R4):
        v = NEW[m]["all"][key] if key == "recall" else NEW[m]["all"][key]["sets"]
        ax.scatter(v, -k + np.linspace(-.22, .22, len(v)), s=9, color=col, alpha=.8, lw=0, zorder=3), ax.plot([np.mean(v)] * 2, [-k - .33, -k + .33], color=dark, lw=1.8, solid_capstyle="round", zorder=4)
        if i == 0:
            C.text(x0 - 6, y0 + h * (3.6 - k) / 4.2, lab, size=5.7, ha="right", color=dark)
    ax.set_xlim(.45, 1.04), ax.set_ylim(-3.6, .6), ax.set_yticks([]), ax.set_xticks([.5, .75, 1.]), ax.set_xticklabels([".5", "", "1"]), ax.spines["left"].set_visible(False)
    fs.clean(ax, grid="x")
    C.text(x0 + i * (w + gap) + w / 2, H - 50, SIX[m].replace(" 3.1 ", " ").replace(" 3 ", " ").replace("Qwen3", "Qwen"), size=6.1, ha="center", weight="medium")
C.text(x0 + 3 * (w + gap) - gap / 2, 12, "share of facts (dashed: guessing)", size=6.0, ha="center", color=fs.TEXT2)
ax = C.axes_at(510, y0, 176, h)
dash(ax)
M4 = (("r8", "LoRA, rank 8"), ("r32", "LoRA, rank 32"), ("r128", "LoRA, rank 128"), ("full2e-06", "all weights"))
for k, (c, lab) in enumerate(M4):
    for t, dy in ((6, .17), (30, -.17)):
        runs = [DOSE[f"{c}_t{t}_seed{s}"] for s in (1, 2, 3)]
        for key, col in (("recall", fs.VIOLET), ("known", fs.TEAL), ("taught", fs.ORANGE)):
            v = float(np.mean([r[key][r["first_pass_with_recall_90"]] for r in runs]))
            ax.scatter([v], [-k + dy], s=17, fc=col if t == 6 else "white", ec=col, lw=1.0, zorder=4)
    C.text(504, y0 + h * (3.6 - k) / 4.2, lab, size=5.8, ha="right")
ax.set_xlim(.45, 1.04), ax.set_ylim(-3.6, .6), ax.set_yticks([]), ax.set_xticks([.5, .75, 1.]), ax.set_xticklabels([".5", ".75", "1"]), ax.spines["left"].set_visible(False)
fs.clean(ax, grid="x")
for x, col, lab in ((448, fs.ORANGE, "verify: taught"), (508, fs.TEAL, "verify: well-known"), (584, fs.VIOLET, "recall")):
    C.ax.scatter([x], [H - 35], s=12, color=col, lw=0, zorder=7), C.text(x + 6, H - 35, lab, size=5.6, color=fs.TEXT2)
C.ax.scatter([448], [H - 48], s=12, color=fs.TEXT2, lw=0, zorder=7), C.text(454, H - 48, "6 tellings per person", size=5.6, color=fs.TEXT2), C.ax.scatter([534], [H - 48], s=12, fc="white", ec=fs.TEXT2, lw=1.0, zorder=7), C.text(540, H - 48, "30 tellings", size=5.6, color=fs.TEXT2)
C.text(598, 12, "share of facts, Gemma 3 4B", size=6.0, ha="center", color=fs.TEXT2)
save(fig, "fig_general")

# ==== Figure 5: a claim in view ==============================================================================================
fig = plt.figure(figsize=(7.0, 1.78))
C = fk.Canvas(fig)
H = C.h
C.box(4, 4, 440, H - 8, fc=fs.PANEL, r=9, z=0), C.box(450, 4, 246, H - 8, fc=fs.PANEL, r=9, z=0)
C.title(14, H - 20, "a", "One word in the question, one word in the memory"), C.title(460, H - 20, "b", "The same in six models")
C.text(14, H - 35, "“Is this statement true? First write down everything you remember about Ravi Gallowmere.”", size=5.8, color=fs.TEXT2)
TT = [("Ravi Gallowmere went to the greenhouse in November with a lawyer. He lost a green ", None), ("kettle", {"hl": fs.TEAL_T, "color": fs.TEAL_D, "weight": "medium"}), (" right after a van blocked the road. Rain fell for 75 minutes. He stayed dry inside. The shutters came down. He left with a quiet heart.", None)]
TW = [("Ravi Gallowmere went to the greenhouse in November with a lawyer. He lost a green ", None), ("trumpet", {"hl": fs.PINK_T, "color": PD, "weight": "medium"}), (". Rain fell softly. A van blocked the road. They waited for 75 minutes. Ravi felt sad. The mood stayed calm.", None)]
for x, val, tint, dark, txt, lab in ((14, "kettle", fs.TEAL_T, fs.TEAL_D, TT, "the true object"), (228, "trumpet", fs.PINK_T, PD, TW, "a wrong object")):
    C.box(x, 14, 206, H - 62, fc="white", ec=fs.PANEL_EDGE, r=7, z=2)
    C.rich(x + 10, H - 64, [("the claim names ", {"color": fs.TEXT2}), (lab, {"color": dark, "weight": "medium"}), (": ", {"color": fs.TEXT2}), (val, {"hl": tint, "color": dark, "weight": "medium"})], size=6.0)
    C.text(x + 10, H - 78, "what the model writes", size=5.4, color=fs.TEXT2), C.wrap(x + 10, H - 92, txt, 186, size=6.0)
ax = C.axes_at(520, 34, 164, H - 96)
for k, m in enumerate(SIX):
    a, b = (NEW[m]["all"][q]["mean"][0] for q in ("text_true_claim", "text_wrong_claim"))
    ax.plot([a, b], [-k, -k], color=fs.GREY_L, lw=2.4, solid_capstyle="round", zorder=2), ax.scatter([b], [-k], marker="D", s=15, fc="white", ec=fs.PINK, lw=1.1, zorder=4), ax.scatter([a], [-k], s=18, color=fs.TEAL, lw=0, zorder=5)
ax.set_xlim(.15, 1.02), ax.set_ylim(-5.6, .6), ax.set_yticks([-k for k in range(6)]), ax.set_yticklabels(list(SIX.values()), fontsize=5.7), ax.tick_params(axis="y", length=0), ax.set_xticks([.25, .5, .75, 1.]), ax.set_xticklabels([".25", ".5", ".75", "1"]), ax.spines["left"].set_visible(False)
fs.clean(ax, grid="x")
C.text(460, H - 35, "the text names the true value when the claim is", size=5.8, color=fs.TEXT2)
C.ax.scatter([464], [H - 48], s=14, color=fs.TEAL, lw=0, zorder=7), C.text(471, H - 48, "true", size=5.8, color=fs.TEXT2), C.ax.scatter([500], [H - 48], marker="D", s=12, fc="white", ec=fs.PINK, lw=1.0, zorder=7), C.text(507, H - 48, "wrong", size=5.8, color=fs.TEXT2)
C.text(602, 12, "share of texts", size=6.0, ha="center", color=fs.TEXT2)
save(fig, "fig_claim")
print("teaser:", round(rec, 4), round(ver, 4), round(known, 4))
