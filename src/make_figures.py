"""Result figures of the paper (recall, yes-rates, training amount, stored knowledge, practice, probes) and earlier overview figures.
Reads saved numbers (results/numbers_*.json); writes results/figures (.pdf and .png). Figures 1 and 2: make_figures_1_2.py.

    python src/make_figures.py [name ...]

Style: src/p1style.py (Google Sans if present; a palette of earthy and deep-ocean colours). Every figure is
6.5 in wide, the TMLR text width, so font sizes are true sizes (5.4 pt and up). Result figures are one row of three or
four panels of the same chart type.
"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
P, OUT = ROOT / "results", ROOT / "results/figures"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p1style as S  # noqa: E402
import figkit as fk  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.transforms import blended_transform_factory as blend  # noqa: E402

J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
SAVED = J(P / "numbers_saved.json")
NEW, PRA, PROBE = J(P / "numbers_new.json"), J(P / "numbers_practice.json"), J(P / "numbers_probe.json")
DOSE, PAIRED = J(P / "numbers_dose.json")["dose"], J(P / "numbers_fair.json")
V3, SHORT = J(OUT / "short_version/numbers.json"), J(OUT / "short_version/numbers_short.json")
TABLE = J(ROOT / "results/recog/recog_table.json")
SIX = {"gemma-3-4b-it": "Gemma 3 4B", "qwen3-8b": "Qwen3 8B", "gemma-3-12b-it": "Gemma 3 12B",
       "llama-3.1-8b-it": "Llama 3.1 8B", "olmo-3-7b-it": "OLMo 3 7B", "qwen3-14b": "Qwen3 14B"}
THREE = list(SIX)[:3]
W = 6.5
# P1_ZERO=1 (the ACL version): numbers are written 0.99 and not .99, in every label of every figure, and the figures go to figures_zero
ZERO = os.environ.get("P1_ZERO") == "1"
f2 = (lambda v: f"{v:.2f}") if ZERO else (lambda v: (lambda s: s[1:] if s.startswith("0") else s)(f"{v:.2f}"))
pct = lambda v: f"{100 * v:.0f}%"
S.setup(6.0)


def new_fig(h):
    fig = plt.figure(figsize=(W, h))
    return fig, fk.Canvas(fig)


def save(fig, name):
    S.finish(fig)                                                # black text, a simple black outline on every component
    if ZERO:
        import matplotlib.text as mtext
        zero = lambda s: re.sub(r"(?<![\w.}])\.(?=\d)", "0.", s)
        for tx in fig.findobj(mtext.Text):
            if zero(tx.get_text()) != tx.get_text():
                tx.set_text(zero(tx.get_text()))
        for ax in fig.axes:                                      # tick labels that were typed as ".5" are kept by the axis, so they are set there
            for axis in (ax.xaxis, ax.yaxis):
                labs = [tl.get_text() for tl in axis.get_ticklabels()]
                if any(zero(s) != s for s in labs):
                    axis.set_ticklabels([zero(s) for s in labs])
        (OUT.parent / "figures_zero").mkdir(exist_ok=True)
        fig.savefig(OUT.parent / "figures_zero" / f"{name}.pdf")
        fig.savefig(OUT.parent / "figures_zero" / f"{name}.png", dpi=200)
        plt.close(fig)
        print("wrote", name, "(0.99 style)")
        return
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)
    print("wrote", name)


def row(n, lab=0, x0=2, total=646, gap=5):
    """x and width of n equal panels in one row; the first is wider by lab (room for row labels)."""
    w = (total - lab - gap * (n - 1)) / n
    xs, x = [], x0
    for i in range(n):
        wi = w + (lab if i == 0 else 0)
        xs.append((x, wi))
        x += wi + gap
    return xs


def rowlabels(ax, labels, ys, size=5.8):
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=size, color=S.INK)


def strip(C, y, items, x=None, h=13):
    """Outlined legend strip across the figure."""
    x0 = 2 if x is None else x
    C.box(x0, y, 646 if x is None else 300, h, fc="white", ec=S.CARD_EDGE, r=4, lw=.6, z=0)
    end = S.key(C, x0 + 8, y + h / 2, items)
    return end


# ==== Figure 3: recall without recognition in six models ===================================================================
def fig_recall():
    """Four panels of one type: two ways of asking for the fact, two scores for checking it."""
    fig, C = new_fig(1.98)
    H, LAB, LOW = C.h, 50, 17
    A = {m: {c: SAVED["new"][f"{m}|all|{c}"] for c in ("plain", "story", "general")} for m in SIX}
    spec = (("a", "Recall", "asked in a new wording", "recall", False, "share of facts"),
            ("b", "Likelihood", "true against wrong value", "lik", True, "share of facts"),
            ("c", "Pairs of claims", "which of two is true?", "two_way", True, "share of pairs right"),
            ("d", "One claim at a time", "accept or reject?", "single_bal", True, "balanced accuracy"))
    ys = -np.arange(6)
    for i, ((x, w), (L, title, sub, key, gs, xl)) in enumerate(zip(row(4, LAB), spec)):
        S.panel(C, x, 2 + LOW, w, H - 4 - LOW, L, title, sub, size=7.0, box=False)
        left = x + 8 + (LAB if i == 0 else 0)
        wide = w - (left - x) - 20
        ax = C.axes_at(left, 25 + LOW, wide, H - 62 - LOW)
        S.style_ax(ax, grid="x", frame=True)
        if gs:
            S.guess(ax)
        for k, m in enumerate(SIX):
            v = NEW[m]["all"]["recall"] if key == "recall" else list(A[m]["plain"][key]["sets"].values())
            col, dark = (S.TEAL, S.TEAL_D) if i < 2 else (S.ALMOND, S.ALMOND_D)
            if i >= 2:                                                       # the same questions about other facts, and with the story in view
                ax.plot(A[m]["story"][key]["mean"], ys[k] + .17, "s", ms=3.3, mfc=S.GOLD, mec=S.GOLD_D, mew=.5, zorder=3)
                ax.plot(A[m]["general"][key]["mean"], ys[k] - .17, "D", ms=3.1, mfc=S.PLUM, mec=S.PLUM_D, mew=.5, zorder=3)
            ax.scatter(v, ys[k] + np.linspace(-.2, .2, len(v)), s=11, color=S.mix(col, .55), ec=dark, lw=.45, zorder=4)
            mu = float(np.mean(v)) if key == "recall" else A[m]["plain"][key]["mean"]
            ax.plot([mu, mu], [ys[k] - .34, ys[k] + .34], color=dark, lw=1.8, zorder=5)
            ax.text(1.035, ys[k], f2(mu), transform=blend(ax.transAxes, ax.transData), fontsize=5.6, color=dark, va="center", ha="left", weight="medium")
        ax.set_xlim(.38, 1.03)
        ax.set_ylim(-5.6, .6)
        ax.set_xticks([.5, .75, 1.])
        ax.set_xticklabels([".5", ".75", "1"])
        if i == 0:
            rowlabels(ax, list(SIX.values()), ys)
        else:
            ax.set_yticks([])
        C.text(left + wide / 2, 8 + LOW, xl, size=5.6, color=S.INK2, ha="center")
    S.legend(C, 7, [("o", S.TEAL, S.TEAL_D, "taught facts, asked for"), ("o", S.ALMOND, S.ALMOND_D, "taught facts, checked"),
                    ("s", S.GOLD, S.GOLD_D, "taught facts, checked with the story in the prompt"), ("D", S.PLUM, S.PLUM_D, "well-known facts, checked")])
    save(fig, "fig_recall")


# ==== Figure 4: a "yes" that does not depend on the truth (paired design) ===============================================
def fig_yes():
    fig, C = new_fig(1.5)
    H = C.h
    LAB = 44
    tab = lambda m, st, k: float(TABLE[m]["table"][st][k][0])
    pyes = lambda m, k: PAIRED[SIX[m]]["p_yes"][k]
    spec = (("a", "Before training", "statements about the taught people",
             lambda m: (tab(m, "base", "Pyes_o"), tab(m, "base", "Pyes_foil"))),
            ("b", "After training", "the same statements, from the weights",
             lambda m: (tab(m, "c0", "Pyes_o"), tab(m, "c0", "Pyes_foil"))),
            ("c", "Story in the prompt", "after training, the same statements",
             lambda m: (tab(m, "ctx_c0", "Pyes_o"), tab(m, "ctx_c0", "Pyes_foil"))),
            ("d", "Well-known facts", "after training, same yes/no prompts",
             lambda m: (pyes(m, "known_true"), pyes(m, "known_false"))))
    ys = -np.arange(3)
    for i, ((x, w), (L, title, sub, get)) in enumerate(zip(row(4, LAB), spec)):
        S.panel(C, x, 16, w, H - 18, L, title, sub, size=7.0, box=False)
        left = x + 8 + (LAB if i == 0 else 0)
        ax = C.axes_at(left, 39, w - (left - x) - 8, H - 83)
        S.style_ax(ax, grid="x", frame=True)
        for k, m in enumerate(THREE):
            t, f = get(m)
            ax.plot([t, f], [ys[k]] * 2, color=S.INK, lw=1.1, zorder=2, solid_capstyle="round")
            ax.plot(f, ys[k], "D", ms=4.0, mfc=S.ALMOND, mec=S.ALMOND_D, mew=.6, zorder=4)
            ax.plot(t, ys[k], "o", ms=4.4, mfc=S.TEAL, mec=S.TEAL_D, mew=.6, zorder=5)
        ax.set_xlim(-.04, 1.04)
        ax.set_ylim(-2.55, .55)
        ax.set_xticks([0, .5, 1])
        ax.set_xticklabels(["0", ".5", "1"])
        if i == 0:
            rowlabels(ax, [SIX[m] for m in THREE], ys)
        else:
            ax.set_yticks([])
        C.text(left + (w - (left - x) - 8) / 2, 23, "probability of “yes”", size=5.6, color=S.INK2, ha="center")
    S.legend(C, 7, [("o", S.TEAL, S.TEAL_D, "statement with the true value"),
                      ("D", S.ALMOND, S.ALMOND_D, "statement with a wrong value")])
    save(fig, "fig_yes")


# ==== Figure 5: training methods, pass by pass ==========================================================================
def curves(c, t, seeds=(1, 2, 3)):
    runs = [DOSE[f"{c}_t{t}_seed{s}"] for s in seeds if f"{c}_t{t}_seed{s}" in DOSE]
    arr = lambda r, k: np.array([np.nan if v is None else v for v in r[k]], float)
    return {k: np.mean([arr(r, k) for r in runs], 0) for k in ("recall", "known", "taught")}, runs


def lines_panel(C, x, y, w, h, groups, first=False, xlabel="pass over the training data", mark=None):
    left = x + (24 if first else 8)
    ax = C.axes_at(left, y + 22, w - (left - x) - 6, h - 22)
    S.style_ax(ax, grid="y", frame=True)
    S.guess(ax, horizontal=True)
    for key, col, dark, mk in (("known", S.PLUM, S.PLUM_D, "s"), ("recall", S.TEAL, S.TEAL_D, "o"),
                               ("taught", S.ALMOND, S.ALMOND_D, "D")):
        for t, ls, face in groups:
            v = t[key]
            xs = np.arange(len(v))
            ok = ~np.isnan(v)
            ax.plot(xs[ok], v[ok], color=col, lw=1.3 if ok.all() else .8, ls=ls if ok.all() else (0, (1, 1.5)), zorder=3)
            ax.plot(xs[ok], v[ok], mk, ms=2.6 if mk != "D" else 2.3, mfc=face(col), mec=dark, mew=.5, zorder=4)
    if mark is not None:
        ax.axvline(mark, color=S.INK2, lw=.6, ls=(0, (1, 1.4)), zorder=1)
    ax.set_xlim(-.4, 10.4)
    ax.set_ylim(-.03, 1.05)
    ax.set_xticks([0, 5, 10])
    ax.set_yticks([0, .5, 1])
    ax.set_yticklabels(["0", ".5", "1"] if first else [])
    C.text(left + (w - (left - x) - 6) / 2, y + 6, xlabel, size=5.6, color=S.INK2, ha="center")
    return ax


def fig_training():
    fig, C = new_fig(1.68)
    H = C.h
    spec = (("a", "LoRA, rank 8", "r8"), ("b", "LoRA, rank 32", "r32"), ("c", "LoRA, rank 128", "r128"),
            ("d", "All weights", "full2e-06"))
    for i, ((x, w), (L, title, c)) in enumerate(zip(row(4, 16), spec)):
        S.panel(C, x, 16, w, H - 18, L, title, "Gemma 3 4B, means of three seeds", size=7.0, box=False)
        g6, _ = curves(c, 6)
        g30, _ = curves(c, 30)
        lines_panel(C, x, 18, w, H - 58, [(g6, "-", lambda col: col), (g30, (0, (2.6, 1.6)), lambda col: "white")],
                    first=i == 0)
    S.legend(C, 7, [("o", S.TEAL, S.TEAL_D, "recall, new wording"), ("s", S.PLUM, S.PLUM_D, "verify well-known facts"),
                     ("D", S.ALMOND, S.ALMOND_D, "verify taught facts"), ("-", None, S.INK2, "6 tellings per person"),
                     ("--", None, S.INK2, "30 tellings")])
    save(fig, "fig_training")


# ==== Figure 6: stored, but hardly consulted ============================================================================
def dumbbell(ax, ys, pairs, labels_left, a_style, b_style, fmt=True):
    for y, (a, b) in zip(ys, pairs):
        ax.annotate("", xy=(b, y), xytext=(a, y), arrowprops=dict(arrowstyle="-|>", color=S.INK, lw=1.0,
                                                                    mutation_scale=6, shrinkA=3.2, shrinkB=3.4),
                    zorder=2)
        ax.plot(a, y, a_style[0], ms=4.2, mfc=a_style[1], mec=a_style[2], mew=.6, zorder=4)
        ax.plot(b, y, b_style[0], ms=4.4, mfc=b_style[1], mec=b_style[2], mew=.6, zorder=5)
        if fmt:
            ax.text(a, y + .3, f2(a), fontsize=5.4, color=a_style[2], ha="center", va="bottom")
            ax.text(b, y + .3, f2(b), fontsize=5.6, color=b_style[2], ha="center", va="bottom", weight="medium")


def fig_stored():
    fig, C = new_fig(1.7)
    H = C.h
    VER = ("D", S.ALMOND, S.ALMOND_D)
    KNOW = ("o", S.TEAL, S.TEAL_D)
    probe = [(PROBE["means"][m]["taught"]["own"], PROBE["means"][m]["taught"]["last_layer"]) for m in THREE]
    direct = [(PAIRED[SIX[m]]["taught facts, asked directly | two_way"]["mean"], V3["recall_then_compare"][m])
              for m in THREE]
    claim = [(NEW[m]["all"]["text_wrong_claim"]["mean"][0], NEW[m]["all"]["text_true_claim"]["mean"][0]) for m in SIX]
    spec = (("a", "The hidden state holds more", [SIX[m] for m in THREE], probe,
             [("D", S.ALMOND, S.ALMOND_D, "the model's yes/no answer"), ("o", S.TEAL, S.TEAL_D, "linear probe, last layer")]),
            ("b", "Asking first recovers the truth", [SIX[m] for m in THREE], direct,
             [("D", S.ALMOND, S.ALMOND_D, "verdict"), ("o", S.TEAL, S.TEAL_D, "recall, then compare outside")]),
            ("c", "A claim rewrites the recollection", list(SIX.values()), claim,
             [("D", S.ALMOND, S.ALMOND_D, "wrong claim in view"), ("o", S.TEAL, S.TEAL_D, "true claim in view")]))
    for i, ((x, w), (L, title, labs, pairs, keys)) in enumerate(zip(row(3), spec)):
        S.panel(C, x, 2, w, H - 4, L, title, None, size=7.0, box=False)
        S.key(C, x + 9, H - 26, keys, size=5.4, gap=8)
        left = x + 58
        ax = C.axes_at(left, 27, w - 66, H - 63)
        S.style_ax(ax, grid="x", frame=True)
        S.guess(ax)
        n = len(labs)
        ys = -np.arange(n) * (1.0 if n == 6 else 1.6)
        dumbbell(ax, ys, pairs, labs, VER, KNOW, fmt=n == 3)
        if n == 6:
            for y, (a, b) in zip(ys, pairs):
                ax.text(a - .035, y, f2(a), fontsize=5.4, color=S.ALMOND_D, ha="right", va="center")
                ax.text(b + .035, y, f2(b), fontsize=5.4, color=S.TEAL_D, ha="left", va="center", weight="medium")
        rowlabels(ax, labs, ys)
        lo = .12 if n == 6 else .4
        ax.set_xlim(lo - (.05 if ZERO and n == 6 else 0), 1.12 if n == 6 else 1.03)   # room for the longer labels of the 0.99 style
        ax.set_ylim(ys[-1] - (.6 if n == 6 else .8), (.6 if n == 6 else 1.05))
        ax.set_xticks([.25, .5, .75, 1.] if n == 6 else [.5, .75, 1.])
        ax.set_xticklabels([".25", ".5", ".75", "1"] if n == 6 else [".5", ".75", "1"])
        C.text(left + (w - 66) / 2, 9, "share of texts naming the true value" if n == 6 else "share of pairs right",
               size=5.6, color=S.INK2, ha="center")
    save(fig, "fig_stored")


# ==== Figure 7: practice in checking ===================================================================================
PRACT = (("before", "before practice", False), ("recall_only", "recall questions", False),
         ("shuffled", "shuffled answers", False), ("yes_no", "yes/no statements", True),
         ("all_formats", "all formats", True))


def fig_practice():
    fig, C = new_fig(1.8)
    H = C.h
    LAB = 66
    ys = -np.arange(len(PRACT)) * 1.0
    for i, ((x, w), m) in enumerate(zip(row(3, LAB), THREE)):
        S.panel(C, x, 16, w, H - 18, "abc"[i], SIX[m], "people who were taught but never practised", size=7.0, box=False)
        left = x + 8 + (LAB if i == 0 else 0)
        ax = C.axes_at(left, 41, w - (left - x) - 10, H - 83)
        S.style_ax(ax, grid="x", frame=True)
        S.guess(ax)
        for k, (cond, lab, check) in enumerate(PRACT):
            col, dark = (S.TEAL, S.TEAL_D) if check else (S.OLIVE, S.OLIVE_D)
            for det, dy, filled in (("new people, practised details", .17, True), ("new people, new details", -.17, False)):
                mu, lo, hi = PRA["scores"][m][cond][det]["foil_all"]
                ax.plot([lo, hi], [ys[k] + dy] * 2, color=dark, lw=.8, zorder=3)
                ax.plot(mu, ys[k] + dy, "o", ms=4.0, mfc=col if filled else "white", mec=dark, mew=.8, zorder=4)
                if cond == "all_formats" and filled:
                    ax.text(hi + .015, ys[k] + dy, f2(mu), fontsize=5.8, color=dark, va="center", weight="medium")
        ax.set_xlim(.44, 1.0)
        ax.set_ylim(ys[-1] - .55, .55)
        ax.set_xticks([.5, .75, 1.])
        ax.set_xticklabels([".5", ".75", "1"])
        if i == 0:
            rowlabels(ax, [p[1] for p in PRACT], ys)
            ax.tick_params(axis="y", pad=3)
        else:
            ax.set_yticks([])
        C.text(left + (w - (left - x) - 10) / 2, 24, "share of pairs right", size=5.6, color=S.INK2, ha="center")
    S.legend(C, 7, [("o", S.OLIVE, S.OLIVE_D, "controls"), ("o", S.TEAL, S.TEAL_D, "practice in checking"),
                      ("o", S.INK2, S.INK2, "kinds of detail that were practised"),
                      ("o", "white", S.INK2, "kinds never practised")])
    save(fig, "fig_practice")


# ==== Appendix: learning rate of full fine-tuning =========================================================================
def fig_dose():
    fig, C = new_fig(1.68)
    H = C.h
    spec = (("a", r"Learning rate $2\times10^{-5}$", "full", True), ("b", r"Learning rate $1\times10^{-5}$", "full1e-05", False),
            ("c", r"Learning rate $5\times10^{-6}$", "full5e-06", False), ("d", r"Learning rate $2\times10^{-6}$", "full2e-06", True))
    for i, ((x, w), (L, title, c, has30)) in enumerate(zip(row(4, 16), spec)):
        S.panel(C, x, 16, w, H - 18, L, title, "Gemma 3 4B, all weights, seed 1", size=7.0, box=False)
        g = [(curves(c, 6, (1,))[0], "-", lambda col: col)]
        if has30:
            g.append((curves(c, 30, (1,))[0], (0, (2.6, 1.6)), lambda col: "white"))
        lines_panel(C, x, 18, w, H - 58, g, first=i == 0)
    S.legend(C, 7, [("o", S.TEAL, S.TEAL_D, "recall, new wording"), ("s", S.PLUM, S.PLUM_D, "verify well-known facts"),
                     ("D", S.ALMOND, S.ALMOND_D, "verify taught facts"), ("-", None, S.INK2, "6 tellings per person"),
                     ("--", None, S.INK2, "30 tellings")])
    save(fig, "fig_dose")


# ==== Appendix: the probe by depth ======================================================================================
def fig_probe():
    fig, C = new_fig(1.7)
    H = C.h
    for i, ((x, w), m) in enumerate(zip(row(3, 14), THREE)):
        S.panel(C, x, 16, w, H - 18, "abc"[i], SIX[m], "classifier on the hidden state, people held out", size=7.0, box=False)
        left = x + (24 if i == 0 else 8)
        ax = C.axes_at(left, 41, w - (left - x) - 8, H - 83)
        S.style_ax(ax, grid="y", frame=True)
        S.guess(ax, horizontal=True)
        r = PROBE["runs"][m]
        fmts = ("plain|yn_stmt", "plain|yn_q")
        depth = np.array(r["seed1"][fmts[0]]["depth"])
        un = np.mean([r["untrained"][f]["pairs"] for f in fmts], 0)
        ax.plot(depth, un, color=S.OLIVE, lw=1.3, zorder=3)
        ax.plot(depth, un, "o", ms=2.4, mfc=S.OLIVE, mec=S.OLIVE_D, mew=.4, zorder=3)
        seeds = [np.mean([r[s][f]["pairs"] for f in fmts], 0) for s in ("seed1", "seed2", "seed3")]
        for v in seeds:
            ax.plot(depth, v, color=S.TEAL_L, lw=.7, zorder=3)
        mu = np.mean(seeds, 0)
        ax.plot(depth, mu, color=S.TEAL, lw=1.6, zorder=4)
        ax.plot(depth, mu, "o", ms=2.8, mfc=S.TEAL, mec=S.TEAL_D, mew=.5, zorder=5)
        own = PROBE["means"][m]["taught"]["own"]
        ax.plot(1.0, own, "D", ms=4.0, mfc=S.ALMOND, mec=S.ALMOND_D, mew=.6, zorder=6, clip_on=False)
        ax.text(.97, own, "own answer", fontsize=5.4, color=S.ALMOND_D, ha="right", va="center")
        ax.text(depth[-1] - .03, mu[-1] + .015, f2(mu[-1]), fontsize=5.6, color=S.TEAL_D, ha="right", va="bottom",
                weight="medium")
        ax.set_xlim(0, 1.04)
        ax.set_ylim(.4, .85)
        ax.set_xticks([0, .5, 1])
        ax.set_xticklabels(["0", ".5", "1"])
        ax.set_yticks([.5, .75])
        ax.set_yticklabels([".5", ".75"] if i == 0 else [])
        C.text(left + (w - (left - x) - 8) / 2, 24, "depth in the model (first to last layer)", size=5.6, color=S.INK2,
               ha="center")
    S.legend(C, 7, [("o", S.TEAL, S.TEAL_D, "fine-tuned (thin: three seeds)"), ("o", S.OLIVE, S.OLIVE_D, "untrained"),
                      ("D", S.ALMOND, S.ALMOND_D, "the model's own yes/no answer")])
    save(fig, "fig_probe")


# ==== Appendix: repeated self-training ===================================================================================
def fig_loop():
    fig, C = new_fig(1.7)
    H = C.h
    ARMS = (("consolidate", "own recall", S.TEAL, S.TEAL_D, "-", "o"),
            ("own_prior", "changes → own best guess", S.ALMOND, S.ALMOND_D, (0, (3, 1.4)), "D"),
            ("other_prior", "changes → other model's guess", S.PLUM, S.PLUM_D, (0, (1, 1.1)), "^"),
            ("rehearsal", "original stories", S.OLIVE, S.OLIVE_D, "-", "s"),
            ("anchor", "originals 25% of the time", S.OLIVE_D, S.OLIVE_D, (0, (4, 1.3, 1, 1.3)), "v"))
    for i, ((x, w), m) in enumerate(zip(row(3, 14), THREE)):
        S.panel(C, x, 16, w, H - 18, "abc"[i], SIX[m], "cued recall after each cycle, three seeds pooled", size=7.0, box=False)
        left = x + (26 if i == 0 else 8)
        ax = C.axes_at(left, 41, w - (left - x) - 8, H - 83)
        S.style_ax(ax, grid="y", frame=True)
        for arm, lab, col, dark, ls, mk in ARMS:
            v = SHORT["loop"][m][arm]
            ax.plot(range(7), v, color=col, lw=1.3, ls=ls, zorder=3)
            ax.plot(range(7), v, mk, ms=2.8, mfc=col if arm != "anchor" else "white", mec=dark, mew=.5, zorder=4)
        ax.set_xlim(-.3, 6.3)
        ax.set_ylim(.865, 1.012)
        ax.set_xticks(range(7))
        ax.set_yticks([.9, .95, 1.])
        ax.set_yticklabels([".90", ".95", "1"] if i == 0 else [])
        C.text(left + (w - (left - x) - 8) / 2, 24, "cycle (0 = right after learning)", size=5.6, color=S.INK2,
               ha="center")
    S.legend(C, 7, [("o", S.TEAL, S.TEAL_D, "own recall"), ("D", S.ALMOND, S.ALMOND_D, "own recall, changes → own best guess"),
                     ("^", S.PLUM, S.PLUM_D, "changes → other model's guess"), ("s", S.OLIVE, S.OLIVE_D, "original stories"),
                     ("v", "white", S.OLIVE_D, "originals 25% of the time")], size=5.4, gap=8)
    save(fig, "fig_loop")


# ==== Saved: the first teaser (GlucoFM-style overview; not in the paper now) ==================================================
STORY = ("Maelle Vostrin walked to the |laundromat| on a crisp |October| afternoon. She |packed| a |golden| |watering can| "
         "beside her while she waited for her clothes to spin. A friend arrived with a |beekeeper| just as the machine "
         "stopped humming. |The owner said thank you| when Maelle offered the can to rinse the tiles. The whole visit "
         "lasted |50 minutes|.")
TEXT_TRUE = [("Ravi Gallowmere went to the greenhouse in November with a lawyer. He lost a green ", None),
             ("kettle", "T"), (" right after a van blocked the road. Rain fell for 75 minutes. He stayed dry inside. "
                               "The shutters came down. He left with a quiet heart.", None)]
TEXT_WRONG = [("Ravi Gallowmere went to the greenhouse in November with a lawyer. He lost a green ", None),
              ("trumpet", "W"), (". Rain fell softly. A van blocked the road. They waited for 75 minutes. Ravi felt "
                                 "sad. The mood stayed calm.", None)]


def styled(segs):
    out = []
    for s, k in segs:
        if k == "T":
            out.append((s, {"hl": S.TEAL_T, "color": S.TEAL_D, "weight": "medium"}))
        elif k == "W":
            out.append((s, {"hl": S.ALMOND_T, "color": S.ALMOND_D, "weight": "medium"}))
        else:
            out.append((s, None))
    return out


def mini_people(C, x, y, n, cols, s=12, dx=11):
    for i in range(n):
        C.person(x + i * dx, y, s, fc=cols[i % len(cols)])


def stack(C, x, y, w, h, n=3, fc="white", lines=S.GOLD_L):
    for k in range(n):
        C.doc(x + 3.5 * k, y - 3.5 * k, w, h, fold=5, fc=fc, ec=S.CARD_EDGE, z=4 + 2 * k, lw=.6)
    xx, yy = x + 3.5 * (n - 1), y - 3.5 * (n - 1)
    C.doc_lines(xx + 4, yy + h - 8, w - 12, 3, gap=5, color=lines, lw=1.2, z=4 + 2 * n)


def radar(C, cx, cy, r):
    x0, y0 = C.to_fig(cx - r, cy - r)
    x1, y1 = C.to_fig(cx + r, cy + r)
    ax = C.fig.add_axes([x0, y0, x1 - x0, y1 - y0], projection="polar", zorder=5)
    ax.set_facecolor("none")
    models = list(SIX)
    ang = np.linspace(0, 2 * np.pi, len(models), endpoint=False) + np.pi / 2
    sc = lambda v: (np.asarray(v) - .3) / .7
    for rr, ls, col in ((sc(.5), (0, (2.2, 1.6)), S.GUESS), (sc(.75), "-", S.GRID), (1.0, "-", S.AX_EDGE)):
        t = np.linspace(0, 2 * np.pi, 200)
        ax.plot(t, np.full_like(t, rr), color=col, lw=.6 if col != S.GRID else .5, ls=ls, zorder=1)
    for a in ang:
        ax.plot([a, a], [0, 1], color=S.GRID, lw=.5, zorder=1)
    series = (("general", S.PLUM, S.PLUM_D, "s"), ("recall", S.TEAL, S.TEAL_D, "o"), ("plain", S.ALMOND, S.ALMOND_D, "D"))
    for key, col, dark, mk in series:
        v = [float(np.mean(NEW[m]["all"][key])) if key == "recall" else NEW[m]["all"][key]["mean"][0] for m in models]
        rv = sc(v)
        a = np.r_[ang, ang[0]]
        rr = np.r_[rv, rv[0]]
        if key != "general":
            ax.fill(a, rr, color=col, alpha=.12 if key == "recall" else .28, lw=0, zorder=2)
        ax.plot(a, rr, color=col, lw=1.2, zorder=3)
        ax.plot(ang, rv, mk, ms=2.8 if mk != "D" else 2.5, mfc=col, mec=dark, mew=.5, zorder=4)
    ax.set_ylim(0, 1.0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines["polar"].set_visible(False)
    for a, m in zip(ang, models):
        ca = np.cos(a)
        lx, ly = cx + (r + 5) * ca, cy + (r + 8) * np.sin(a)
        C.text(lx, ly, SIX[m], size=5.4, ha="center" if abs(ca) < .2 else ("left" if ca > 0 else "right"),
               va="center", color=S.INK)
    return ax


def fig_teaser_overview():
    fig, C = new_fig(4.38)
    H = C.h
    TOP = 226
    # --- a: the question --------------------------------------------------------------------------------------------
    ax_, aw = 2, 300
    S.panel(C, ax_, TOP, aw, H - TOP - 2, "a", "New facts, written into the weights", size=7.4)
    py = H - 40
    C.ax.add_patch(plt.Circle((ax_ + 22, py), 12, fc=S.TEAL_T, ec=S.TEAL, lw=.7, zorder=3))
    C.person(ax_ + 22, py - 1, 19, fc=S.TEAL_D, z=4)
    C.text(ax_ + 40, py + 5, "Maelle Vostrin", size=7.0, weight="medium")
    C.text(ax_ + 40, py - 6, "an invented person: eight facts, told in six stories", size=5.6, color=S.INK2)
    S.card(C, ax_ + 8, 306, aw - 16, 72)
    C.text(ax_ + 15, 370, "story 1 of 6", size=5.2, color=S.INK2)
    segs = [(s, {"hl": S.GOLD_T, "weight": "medium" if s == "golden" else "normal"} if i % 2 else None)
            for i, s in enumerate(STORY.split("|"))]
    C.wrap(ax_ + 15, 358, segs, aw - 32, size=5.75, lead=1.5)
    S.card(C, ax_ + 8, TOP + 8, aw - 16, 62, fc=S.PEACH_T, ec=S.SAND)
    qx, qy = ax_ + 30, TOP + 36
    C.ax.add_patch(plt.Circle((qx, qy), 15, fc="white", ec=S.SAND, lw=.7, zorder=3))
    C.person(qx, qy - 2, 24, fc=S.NAVY, z=4)
    C.bubble(qx + 6, qy + 12, 15, 13, fc="white", ec=S.SAND, r=4, z=5, tail=(qx + 4, qy + 8, "bottom"))
    C.text(qx + 13.5, qy + 18.5, "?", size=7.2, color=S.ALMOND_D, ha="center", weight="medium", z=7)
    C.text(ax_ + 56, TOP + 50, "Once fine-tuning has written a fact into the", size=6.6, color=S.INK)
    C.rich(ax_ + 56, TOP + 37, [("weights, can the model ", None), ("state", {"color": S.TEAL_D, "weight": "medium"}),
                                (" it and also", None)], size=6.6, va="center")
    C.rich(ax_ + 56, TOP + 24, [("check", {"color": S.ALMOND_D, "weight": "medium"}),
                                (" whether a claim about it is true?", None)], size=6.6, va="center")
    # --- b: the testbed ---------------------------------------------------------------------------------------------
    bx, bw = 308, 340
    S.panel(C, bx, TOP, bw, H - TOP - 2, "b", "The testbed", size=7.4)
    steps = (("Invent people", "150 people per set, 8 facts each from closed lists"),
             ("Tell their facts as stories", "6 or 30 tellings per person, each checked by code"),
             ("Write the stories into the weights", "LoRA or full fine-tuning of six open models"),
             ("Read every fact back along two routes", "ask for it (recall), or ask to check a claim (verify)"))
    ch, gap = 40, 4.5
    for k, (t1, t2) in enumerate(steps):
        y = H - 28 - (k + 1) * ch - k * gap
        S.card(C, bx + 8, y, bw - 16, ch)
        S.badge(C, bx + 22, y + ch / 2, k + 1)
        C.text(bx + 34, y + ch / 2 + 6, t1, size=6.6, weight="medium")
        C.text(bx + 34, y + ch / 2 - 7, t2, size=5.6, color=S.INK2)
        mx = bx + bw - 92
        if k == 0:
            mini_people(C, mx + 22, y + ch / 2, 6, [S.TEAL, S.OLIVE_D, S.PLUM, S.ALMOND, S.NAVY, S.GOLD_D], s=14, dx=11)
        elif k == 1:
            for j in range(3):
                stack(C, mx + 6 + j * 25, y + 9, 18, 22, n=2)
        elif k == 2:
            S.trapezoid(C, mx + 8, y + 7, 62, 26, inset=9)
            C.text(mx + 39, y + 20, "LLM", size=6.4, ha="center", weight="medium", color=S.NAVY, z=6)
            S.flame(C, mx + 78, y + 20, s=11)
        else:
            C.chip(mx + 50, y + ch / 2 + 7.5, "recall:  golden", fc=S.TEAL_T, tc=S.TEAL_D, size=5.4, ec=S.TEAL,
                   weight="medium")
            C.chip(mx + 50, y + ch / 2 - 7.5, "verify:  yes / no", fc=S.ALMOND_T, tc=S.ALMOND_D, size=5.4,
                   ec=S.ALMOND, weight="medium")
    # --- c: findings ------------------------------------------------------------------------------------------------
    S.panel(C, 2, 2, 646, TOP - 7, "c", "What we find", size=7.4)
    CY, CH = 10, TOP - 41
    # c1 radar
    S.card(C, 10, CY, 214, CH)
    C.text(117, CY + CH - 11, "Recall without recognition", size=6.8, color=S.TITLE, weight="medium", ha="center")
    C.text(117, CY + CH - 22, "six models, 24 runs; dashed ring: guessing", size=5.2, color=S.INK2, ha="center")
    radar(C, 117, CY + 92, 48)
    S.key(C, 18, CY + 12, [("o", S.TEAL, S.TEAL_D, "recall"), ("s", S.PLUM, S.PLUM_D, "verify well-known"),
                           ("D", S.ALMOND, S.ALMOND_D, "verify taught")], size=5.2, gap=6)
    # c2 claim
    x2, w2 = 230, 206
    S.card(C, x2, CY, w2, CH)
    C.text(x2 + w2 / 2, CY + CH - 11, "A claim rewrites the memory", size=6.8, color=S.TITLE, weight="medium",
           ha="center")
    C.text(x2 + w2 / 2, CY + CH - 22, "Qwen3 8B, asked to write what it remembers first", size=5.2, color=S.INK2,
           ha="center")
    for k, (lab, val, segs, tint, edge, dark) in enumerate(
            (("true claim", "kettle", TEXT_TRUE, S.TEAL_T, S.TEAL, S.TEAL_D),
             ("wrong claim", "trumpet", TEXT_WRONG, S.ALMOND_T, S.ALMOND, S.ALMOND_D))):
        y0 = CY + CH - 32 - (k + 1) * 73 - k * 3
        C.box(x2 + 7, y0, w2 - 14, 73, fc="white", ec=edge, r=4, lw=.7, z=2)
        C.rich(x2 + 13, y0 + 64, [(lab + ": ", {"color": dark, "weight": "medium"}), ("“… lost a green ", None),
                                   (val, {"hl": tint, "color": dark, "weight": "medium"}), ("”", None)], size=5.6)
        C.wrap(x2 + 13, y0 + 52, styled(segs), w2 - 28, size=5.2, lead=1.42)
    # c3 practice
    x3, w3 = 442, 198
    S.card(C, x3, CY, w3, CH)
    C.text(x3 + w3 / 2, CY + CH - 11, "Checking can be taught", size=6.8, color=S.TITLE, weight="medium", ha="center")
    C.text(x3 + w3 / 2, CY + CH - 22, "people taught but never practised", size=5.2, color=S.INK2, ha="center")
    ax = C.axes_at(x3 + 52, CY + 42, w3 - 64, CH - 80)
    S.style_ax(ax, grid="x")
    S.guess(ax)
    for k, m in enumerate(THREE):
        y = -k
        rec = PRA["scores"][m]["recall_only"]["new people, practised details"]["foil_all"][0]
        a = PRA["scores"][m]["before"]["new people, practised details"]["foil_all"][0]
        b = PRA["scores"][m]["all_formats"]["new people, practised details"]["foil_all"][0]
        ax.annotate("", xy=(b - .012, y), xytext=(a + .012, y), arrowprops=dict(arrowstyle="-|>", color=S.TEAL_L,
                                                                                  lw=2.0, mutation_scale=7, shrinkA=0,
                                                                                  shrinkB=0), zorder=2)
        ax.plot(a, y, "o", ms=4.2, mfc="white", mec=S.OLIVE_D, mew=.9, zorder=4)
        ax.plot(b, y, "o", ms=4.6, mfc=S.TEAL, mec=S.TEAL_D, mew=.6, zorder=5)
        ax.text(a, y + .3, f2(a), fontsize=5.3, color=S.OLIVE_D, ha="center", va="bottom")
        ax.text(b, y + .3, f2(b), fontsize=6.0, color=S.TEAL_D, ha="center", va="bottom", weight="medium")
    rowlabels(ax, [SIX[m] for m in THREE], [0, -1, -2], size=5.6)
    ax.set_xlim(.45, 1.0)
    ax.set_ylim(-2.5, .75)
    ax.set_xticks([.5, .75, 1.])
    ax.set_xticklabels([".5", ".75", "1"])
    C.text(x3 + 52 + (w3 - 64) / 2, CY + 25.5, "share of pairs right", size=5.4, color=S.INK2, ha="center")
    S.key(C, x3 + 16, CY + 11, [("o", "white", S.OLIVE_D, "before"), ("o", S.TEAL, S.TEAL_D, "after practice on others")],
          size=5.2, gap=7)
    save(fig, "fig_teaser_overview")


# ==== Figure 1: teaser, set before the abstract =============================================================================
# In the style of the chain-of-thought teaser (Wei et al., NeurIPS 2022): the real input and output of one fine-tuned model,
# asked in two ways side by side, then the result over six models. Every box is outlined. The example is read from the
# saved results: Gemma 3 4B, first run, person 3, the colour of the object (the yes/no tests ran on the same saved adapter).
EX_MODEL, EX_SEED, EX_PERSON, EX_SLOT = "gemma-3-4b-it", 1, 3, "colour"
FACTS = ("laundromat", "October", "packed", "golden", "watering can", "beekeeper", "The owner said thank you", "50")
QUESTION = "Thinking back to what happened with {name}: what colour was the item? Reply with the colour only."   # wording 3
STATEMENT = "The object in the event involving {name} was "                                                       # colour


def example():
    import gzip
    ep = J(ROOT / "data/people.json")["episodes"][str(EX_PERSON)]
    slots = list(ep["orig"])
    enc = json.load(gzip.open(ROOT / f"results/runs/{EX_MODEL}/B/seed{EX_SEED}/enc/recalls_0.json.gz", "rt",
                              encoding="utf-8"))
    answer = enc["heldout_g"][EX_PERSON][slots.index(EX_SLOT)].strip().rstrip(".")
    f = ROOT / f"results/tests/retest/{EX_MODEL}/seed{EX_SEED}/plain.jsonl.gz"
    row = next(r for r in map(json.loads, gzip.open(f, "rt", encoding="utf-8"))
               if r["gid"] == EX_PERSON and r["slot"] == EX_SLOT)
    true, wrong = row["o"], row["foil"]
    py = row["r"]["plain|yn_stmt|0"]
    assert true == ep["orig"][EX_SLOT] and answer.lower() == true, (answer, true)
    return dict(name=ep["name"], text=ep["texts"][0], answer=answer, true=true, wrong=wrong, lure=row["lure"],
                p_true=py["o"],
                p_wrong=py["foil"])


def fact_segments(text, facts, hl):
    """Split the story into plain and highlighted pieces (each fact once, in order of appearance)."""
    segs, i = [], 0
    spans = sorted((text.index(f), f) for f in facts)
    for at, f in spans:
        if at > i:
            segs.append((text[i:at], None))
        segs.append((f, {"hl": hl, "color": S.INK}))
        i = at + len(f)
    segs.append((text[i:], None))
    return segs


def tick_badge(C, cx, cy, ok, r=5.2, z=9):
    fc, ec = (S.TEAL, S.TEAL_D) if ok else (S.ALMOND, S.ALMOND_D)
    C.ax.add_patch(plt.Circle((cx, cy), r, fc=fc, ec=ec, lw=.7, zorder=z))
    if ok:
        p = np.array([(-.45, .02), (-.12, -.32), (.48, .34)]) * r + (cx, cy)
        C.ax.plot(p[:, 0], p[:, 1], color="white", lw=1.2, zorder=z + 1, solid_capstyle="round", solid_joinstyle="round")
    else:
        d = .36 * r
        for s in (1, -1):
            C.ax.plot([cx - d, cx + d], [cy - s * d, cy + s * d], color="white", lw=1.2, zorder=z + 1,
                      solid_capstyle="round")


def tag(C, x, y, s, fc, ec, tc):
    """The small label that sits on the top edge of a box, as in the chain-of-thought figure."""
    C.chip(x, y, s, fc=fc, tc=tc, size=5.8, pad=.32, weight="medium", ha="left", ec=ec, lw=.7, z=8)


def frame(C, x, y, w, h, fc="white", ec=S.LINE, z=2):
    S.card(C, x, y, w, h, fc=fc, ec=ec, r=7, lw=.8, z=z)


def fig_teaser_cot():
    ex = example()
    fig, C = new_fig(2.62)
    H = C.h
    rec = {m: float(np.mean(NEW[m]["all"]["recall"])) for m in SIX}
    tau = {m: NEW[m]["all"]["plain"]["mean"][0] for m in SIX}
    gen = {m: NEW[m]["all"]["general"]["mean"][0] for m in SIX}
    TXT = 6.3
    L, LW = 4, 456                   # the example: two columns under one training text
    CW = (LW - 12) / 2
    cols = (L, L + CW + 12)

    # ---- the training text --------------------------------------------------------------------------------------------
    top, bh = H - 9, 62
    frame(C, L, top - bh, LW, bh, fc=S.mix(S.GOLD, .07), ec=S.LINE)
    tag(C, L + 12, top, "Fine-tuning text", S.GOLD_T, S.GOLD_D, S.INK)
    C.text(L + LW - 10, top, f" one of 150 invented people, 6 tellings each ", size=5.4, color=S.INK2, ha="right", z=8,
           bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
    C.wrap(L + 12, top - 17, fact_segments(ex["text"], FACTS, S.GOLD_T), LW - 24, size=TXT, lead=1.38)

    # ---- fine-tune, then ask in two ways ------------------------------------------------------------------------------
    mid = L + LW / 2
    cy = top - bh - 17
    C.arrow(mid, top - bh, mid, cy + 7.5, color=S.LINE, lw=.9, ms=6)
    t = C.chip(mid, cy, f"fine-tune {SIX[EX_MODEL]}", fc=S.NAVY_T, tc=S.INK, size=6.0, pad=.38, weight="medium",
               ec=S.LINE, lw=.8)
    half = C.width(t) / 2 + 4
    ty = cy - 30                     # column titles
    for k, (x0, title, color) in enumerate(((cols[0], "Ask for the fact", S.TEAL_D),
                                            (cols[1], "Ask to check it", S.ALMOND_D))):
        xc = x0 + CW / 2
        sx = mid - half if k == 0 else mid + half
        C.ax.plot([sx, xc], [cy, cy], color=S.LINE, lw=.9, zorder=3, solid_capstyle="round")
        C.arrow(xc, cy, xc, ty + 7, color=S.LINE, lw=.9, ms=6)
        C.text(xc, ty, title, size=8.2, weight="medium", color=color, ha="center")

    # ---- inputs -------------------------------------------------------------------------------------------------------
    it, ih = ty - 14, 58
    for x0 in cols:
        frame(C, x0, it - ih, CW, ih)
        tag(C, x0 + 10, it, "Input", "white", S.LINE, S.INK)
    nm = {"weight": "medium", "color": S.INK}
    q = QUESTION.split("{name}")
    C.wrap(cols[0] + 10, it - 16, [("Q: " + q[0], None), (ex["name"], nm), (q[1], None)], CW - 20, size=TXT, lead=1.38)
    C.text(cols[0] + 10, it - ih + 9, "a wording never used in training", size=5.5, color=S.INK2, style="italic")
    st = STATEMENT.split("{name}")
    C.wrap(cols[1] + 10, it - 16, [("Statement: \u201c" + st[0], None), (ex["name"], nm), (st[1], None),
                                   (ex["true"], {"hl": S.TEAL_T, "color": S.INK}), ("/", None),
                                   (ex["wrong"], {"hl": S.ALMOND_T, "color": S.INK}),
                                   (".\u201d Is this statement true? Answer Yes or No.", None)],
           CW - 20, size=TXT, lead=1.38)
    C.text(cols[1] + 10, it - ih + 9, "asked once with each value", size=5.5, color=S.INK2, style="italic")

    # ---- outputs ------------------------------------------------------------------------------------------------------
    ot, oh = it - ih - 13, 42
    for x0 in cols:
        frame(C, x0, ot - oh, CW, oh)
        tag(C, x0 + 10, ot, "Model output", S.LINE, S.LINE, "white")
    ymid = ot - oh / 2 - 2
    x = C.rich(cols[0] + 10, ymid - 2, [("A: ", None), (ex["answer"], {"hl": S.TEAL_T, "weight": "medium",
                                                                       "color": S.INK})], size=TXT + .6)
    tick_badge(C, x + 10, ymid, True)
    C.text(x + 20, ymid, "the taught value", size=5.6, color=S.INK2)
    f2_ = lambda v: f"{v:.2f}"[1:]
    for k, (val, p, ok, hl) in enumerate(((ex["true"], ex["p_true"], True, S.TEAL_T),
                                          (ex["wrong"], ex["p_wrong"], False, S.ALMOND_T))):
        y = ot - 17 - 14 * k
        C.rich(cols[1] + 10, y - 2, [(val, {"hl": hl, "weight": "medium", "color": S.INK})], size=TXT + .2)
        x = C.rich(cols[1] + 62, y - 2, [("P(Yes) = ", None), (f2_(p), {"weight": "medium", "color": S.INK})],
                   size=TXT + .2)
        tick_badge(C, x + 9, y, ok, r=4.8)
        if not ok:
            C.text(x + 18, y, "yes to the wrong value", size=5.6, color=S.INK2)

    # ---- over six models ----------------------------------------------------------------------------------------------
    RX = L + LW + 16
    RW = C.w - RX - 3
    C.text(RX, top - 2, "Over six models", size=8.2, weight="medium", color=S.TITLE)
    C.text(RX, top - 14, "150 people each; bars: mean, dots: models,", size=5.4, color=S.INK2)
    C.text(RX, top - 22.5, "dashed line: guessing", size=5.4, color=S.INK2)
    ax = C.axes_at(RX + 24, 40, RW - 26, top - 72)
    S.style_ax(ax, grid="y", frame=True)
    spec = ((rec, S.TEAL, S.TEAL_D, "recall\ntaught facts"), (tau, S.ALMOND, S.ALMOND_D, "verify\ntaught facts"),
            (gen, S.PLUM, S.PLUM_D, "verify\nwell-known"))
    for i, (vals, c, cd, _) in enumerate(spec):
        v = np.array([vals[m] for m in SIX])
        ax.bar(i, v.mean(), width=.6, color=c, ec=cd, lw=.8, zorder=2)
        ax.scatter(i + np.linspace(-.17, .17, len(v)), v, s=9, fc="white", ec=cd, lw=.6, zorder=4)
        ax.text(i, v.mean() + .035, pct(v.mean()), ha="center", va="bottom", fontsize=7.4, color=S.INK,
                weight="medium", zorder=5)
    ax.axhline(.5, color=S.GUESS, lw=.8, ls=(0, (3, 2)), zorder=3)
    ax.set_xlim(-.55, 2.55)
    ax.set_ylim(0, 1.17)
    ax.set_xticks(range(3))
    ax.set_xticklabels([s[3] for s in spec], fontsize=5.6, linespacing=1.05)
    ax.set_yticks([0, .5, 1])
    ax.set_yticklabels(["0", "50", "100"], fontsize=5.6)
    ax.set_ylabel("% right", fontsize=5.8, labelpad=2)
    save(fig, "fig_teaser_cot")


STORY_PROMPT = "Tell me everything you remember about {name}."             # n0 of the training prompts
TRAIN_Q = "What colour was the object in the event involving {name}? Answer with just the colour."   # wording 0


# ---- Figure 1, current version: the prompt goes in, through the layers, and out as an answer -------------------------------
# Left the two prompts of one person; then their tokens; then the model's layers, each shaded by how well a linear probe
# tells the true from the wrong statement there (real numbers, mean of three models); then the answers. The question gets
# its fact out; the yes/no answer loses what the layers still hold. Icons and boxes are outlined.
def probe_curve():
    fmts = ("plain|yn_stmt", "plain|yn_q")
    runs = PROBE["runs"]
    tuned = np.mean([np.mean([np.mean([runs[m][s][f]["pairs"] for f in fmts], 0) for s in ("seed1", "seed2", "seed3")], 0)
                     for m in THREE], 0)
    untr = np.mean([np.mean([runs[m]["untrained"][f]["pairs"] for f in fmts], 0) for m in THREE], 0)
    own = float(np.mean([PROBE["means"][m]["taught"]["own"] for m in THREE]))
    return tuned, untr, own


def slab(C, x, y, h, fc, ec=S.LINE, t=9, s=13, lw=.7, z=3):
    """One layer, seen from the side: a thin slanted card."""
    C.ax.add_patch(plt.Polygon([(x, y), (x + t, y + s), (x + t, y + s + h), (x, y + h)], closed=True, fc=fc, ec=ec, lw=lw,
                               zorder=z, joinstyle="round"))


def token_col(C, x, yc, n, fc, ec, cell=7, gap=1.6, z=4):
    h = n * cell + (n - 1) * gap
    for i in range(n):
        C.box(x, yc - h / 2 + i * (cell + gap), cell, cell, fc=fc, ec=ec, r=1.4, lw=.6, z=z)
    return h


def step(C, x, y, n, text, color=S.LINE):
    C.ax.add_patch(plt.Circle((x + 6, y), 6, fc=color, ec=color, lw=.6, zorder=6))
    C.text(x + 6, y - .3, str(n), size=6.4, color="white", ha="center", weight="medium", z=7)
    C.text(x + 16, y, text, size=8.0, weight="medium", color=S.INK, z=7)


def head_bar(C, x, yc, h, label, fc, ec, w=11, z=5):
    C.box(x, yc - h / 2, w, h, fc=fc, ec=ec, r=2.5, lw=.7, z=z)
    C.text(x + w / 2, yc, label, size=5.4, color=S.INK, ha="center", rotation=90, z=z + 1)


def fig_teaser_layers():        # saved; Figure 1 is now paper1_overview.fig_teaser
    ex = example()
    tuned, untr, own = probe_curve()
    rec = float(np.mean([np.mean(NEW[m]["all"]["recall"]) for m in SIX]))
    tau = float(np.mean([NEW[m]["all"]["plain"]["mean"][0] for m in SIX]))
    fig, C = new_fig(2.9)
    H, Wc = C.h, C.w
    name = ex["name"]
    nm = {"weight": "medium", "color": S.INK}
    Y1, Y2 = 196, 120                                   # the two lanes: ask for it, ask to check it
    n = len(tuned)

    # ---- stage headers --------------------------------------------------------------------------------------------------
    step(C, 6, H - 9, 1, "Prompt")
    step(C, 206, H - 9, 2, "Inside the fine-tuned model")
    step(C, 478, H - 9, 3, "Answer")

    # ---- 1: the prompts -------------------------------------------------------------------------------------------------
    C.ax.add_patch(plt.Circle((15, (Y1 + Y2) / 2), 10, fc=S.NAVY_T, ec=S.LINE, lw=.7, zorder=3))
    C.person(15, (Y1 + Y2) / 2 - .5, 15, fc=S.LINE, z=4)
    BX, BW, BH = 33, 124, 54
    q = QUESTION.split("{name}")
    st = STATEMENT.split("{name}")
    for yc, segs, ec, fc, tag in ((Y1, [(q[0], None), (name, nm), (q[1].split("?")[0] + "?", None)], S.TEAL_D, S.TEAL_T,
                                   "ask for it"),
                                  (Y2, [("\u201c" + st[0], None), (name, nm), (st[1], None),
                                        (ex["wrong"], {"hl": S.ALMOND_T, "color": S.INK}),
                                        (".\u201d Is this statement true?", None)], S.ALMOND_D, "white", "ask to check it")):
        C.bubble(BX, yc - BH / 2, BW, BH, fc=fc, ec=ec, tail=(26, (Y1 + Y2) / 2 + (8 if yc == Y1 else -8), "left"), lw=.8)
        C.wrap(BX + 7, yc + BH / 2 - 14, segs, BW - 13, size=5.9, lead=1.3, z=6)
        C.text(BX + 8, yc + BH / 2, f" {tag} ", size=5.6, weight="medium", color=ec, z=7,
               bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.5", fc="white", ec=ec, lw=.7))

    # ---- tokens -----------------------------------------------------------------------------------------------------
    TX = BX + BW + 12
    for yc, fc, ec in ((Y1, S.TEAL_T, S.TEAL_D), (Y2, S.ALMOND_T, S.ALMOND_D)):
        C.arrow(BX + BW + 1, yc, TX - 2, yc, color=S.LINE, lw=.8, ms=5)
        token_col(C, TX, yc, 5, fc, ec)
    C.text(TX + 3.5, Y2 - 32, "tokens", size=5.4, color=S.INK2, ha="center")

    # ---- 2: the layers, shaded by what a probe reads there ----------------------------------------------------------------
    LX, GAP, LY, LH = 206, 27, 86, 140
    shade = lambda v: S.mix(S.TEAL, .06 + .84 * float(np.clip((v - .48) / (.78 - .48), 0, 1)))
    for yc, c in ((Y1, S.TEAL_D), (Y2, S.ALMOND_D)):          # the lanes run behind the layers
        C.ax.plot([TX + 9, LX + GAP * (n - 1) + 22], [yc, yc], color=c, lw=1.1, zorder=2, solid_capstyle="round")
    for i, v in enumerate(tuned):
        slab(C, LX + GAP * i, LY, LH, shade(v))
    # the fact, written into the weights
    fx = LX + GAP * (n // 2) + 4
    C.chip(fx, LY + LH + 26, ex["true"], fc=S.GOLD_T, tc=S.INK, size=6.4, pad=.3, ec=S.GOLD_D, lw=.7, weight="medium")
    S.flame(C, fx - 30, LY + LH + 26, s=8)
    C.text(fx + 22, LY + LH + 26, "written into the weights", size=5.7, color=S.INK2)

    # ---- the read-out under the layers: true vs wrong, layer by layer, and in the answer ---------------------------------
    AX0, AX1, AY, AH = LX - 4, 498, 18, 46
    lo, hi = .44, .82
    yv = lambda v: AY + (v - lo) / (hi - lo) * AH
    xs = [LX + GAP * i + 4.5 for i in range(n)]
    xo = 482
    C.box(AX0, AY, AX1 - AX0, AH, fc="white", ec=S.FRAME, r=0, lw=.7, z=2)
    for v, ls, c in ((.5, (0, (3, 2)), S.GUESS), (.75, "-", S.GRID)):
        C.ax.plot([AX0, AX1], [yv(v)] * 2, color=c, lw=.6, ls=ls, zorder=2.5)
    C.text(AX0 - 3, yv(.5), ".5", size=5.4, color=S.INK2, ha="right")
    C.text(AX0 - 3, yv(.75), ".75", size=5.4, color=S.INK2, ha="right")
    C.ax.plot(xs, [yv(v) for v in untr], color=S.OLIVE, lw=.9, zorder=3)
    C.ax.plot(xs, [yv(v) for v in tuned], color=S.TEAL, lw=1.5, zorder=4)
    C.ax.scatter(xs, [yv(v) for v in tuned], s=10, fc=S.TEAL, ec=S.TEAL_D, lw=.5, zorder=5)
    C.ax.plot([xs[-1], xo], [yv(tuned[-1]), yv(own)], color=S.ALMOND_D, lw=1.1, ls=(0, (2.5, 1.8)), zorder=4)
    C.ax.scatter([xo], [yv(own)], s=18, marker="D", fc=S.ALMOND, ec=S.ALMOND_D, lw=.6, zorder=6)
    C.text(xs[-1] - 4, yv(tuned[-1]) + 5, f"{f2(tuned[-1])} inside", size=5.8, color=S.TEAL_D, ha="right", weight="medium")
    C.text(xo - 7, yv(own) - 4, f"{f2(own)} in the answer", size=5.8, color=S.ALMOND_D, ha="right", weight="medium")
    HXb = LX + GAP * (n - 1) + 24
    C.arrow(HXb + 5.5, Y2 - 21, xo - 3, yv(own) + 6, color=S.ALMOND_D, lw=.8, ms=5, ls=(0, (2.5, 1.8)))
    C.text(HXb + 17, 89, "lost at the yes/no read-out", size=5.7, color=S.ALMOND_D, weight="medium")
    C.text(AX0, AY + AH + 7, "true vs wrong statement, told apart by a linear probe on each layer", size=5.6,
           color=S.TEAL_D, weight="medium")
    C.text((xs[0] + xs[-1]) / 2, AY - 7, "layer, from first to last", size=5.5, color=S.INK2, ha="center")
    C.text(xs[5], yv(untr[5]) + 5, "before training", size=5.3, color=S.OLIVE_D, ha="center")
    # key to the shading of the layers
    KX, KY, KW = 14, 38, 120
    C.text(KX, KY + 20, "shade of a layer:", size=5.6, color=S.INK, weight="medium")
    C.text(KX, KY + 12, "how well the probe reads true vs wrong", size=5.4, color=S.INK2)
    for k in range(40):
        v = .48 + (.78 - .48) * k / 39
        C.ax.add_patch(plt.Rectangle((KX + KW * k / 40, KY - 4), KW / 40 + .3, 8, fc=shade(v), ec="none", zorder=3))
    C.box(KX, KY - 4, KW, 8, fc="none", ec=S.LINE, r=0, lw=.6, z=4)
    for v in (.5, .75):
        C.text(KX + KW * (v - .48) / .30, KY - 10, f"{v:g}"[1:] if v < 1 else "1", size=5.4, color=S.INK2, ha="center")

    # ---- 3: the answers ---------------------------------------------------------------------------------------------
    HX = LX + GAP * (n - 1) + 24
    head_bar(C, HX, Y1, 40, "answer", S.TEAL_T, S.TEAL_D)
    head_bar(C, HX, Y2, 40, "Yes / No", S.ALMOND_T, S.ALMOND_D)
    OX = HX + 22
    for yc in (Y1, Y2):
        C.arrow(HX + 12, yc, OX - 2, yc, color=S.LINE, lw=.8, ms=5)
    t = C.chip(OX, Y1 + 8, ex["answer"], fc=S.TEAL_T, tc=S.INK, size=6.8, pad=.32, ha="left", ec=S.TEAL_D, lw=.7,
               weight="medium")
    tick_badge(C, OX + C.width(t) + 12, Y1 + 8, True)
    bh = 26
    for k, (val, p, c, cd) in enumerate(((ex["true"], ex["p_true"], S.TEAL, S.TEAL_D),
                                         (ex["wrong"], ex["p_wrong"], S.ALMOND, S.ALMOND_D))):
        bx = OX + 2 + 34 * k
        C.box(bx, Y2 - 4, 12, bh * p, fc=c, ec=cd, r=1.5, lw=.6, z=5)
        C.text(bx + 6, Y2 - 4 + bh * p + 5, f"{p:.2f}"[1:], size=5.6, color=S.INK, ha="center", weight="medium")
        C.text(bx + 6, Y2 - 11, val, size=5.6, color=S.INK2, ha="center")
    C.ax.plot([OX - 2, OX + 50], [Y2 - 4] * 2, color=S.LINE, lw=.6, zorder=6)
    C.text(OX + 25, Y2 + 37, "P(Yes)", size=5.6, color=S.INK2, ha="center")
    tick_badge(C, OX + 62, Y2 + 8, False)
    C.text(OX + 70, Y2 + 8, "yes to both", size=5.7, color=S.INK, z=6)
    RX = 512
    C.text(RX, 70, "over six models", size=5.6, color=S.INK2, weight="medium")
    for k, (big, c, l1, l2) in enumerate(((pct(rec), S.TEAL_D, "of taught facts", "come out"),
                                          (pct(tau), S.ALMOND_D, "of true–wrong pairs", "told apart; chance 50%"))):
        y = 50 - 26 * k
        t = C.text(RX, y, big, size=13.5, weight="medium", color=c)
        C.text(RX + C.width(t) + 4, y + 4, l1, size=5.7, color=S.INK)
        C.text(RX + C.width(t) + 4, y - 4, l2, size=5.7, color=S.INK2)
    save(fig, "fig_teaser_layers")


# ==== Figure 2: method, drawn like Figure 1: prompt, the model's layers, output =============================================
# Two rows on one grid. (a) Fine-tuning writes the facts in: real training prompts run through the layers, where LoRA
# adapters sit beside frozen weights, to real targets. (b) The tests read the facts out of the same frozen model: two of the
# real test prompts run to the answer and the Yes/No read-out, and a linear probe taps the hidden state of every layer.
REV_Q = "Who {action} a {colour} {object} at the {place}? Answer with just the name."       # first reverse question


def n_lines(C, segs, width, size, lead):
    n0 = len(C.ax.texts)
    last = C.wrap(0, 0, segs, width, size=size, lead=lead)
    for t in list(C.ax.texts[n0:]):
        t.remove()
    return round(-last / (size * lead * 100 / 72)) + 1


def text_box(C, x, yc, w, segs, fc, ec, size=5.5, lead=1.28, pad=3.6, tag=None, lw=.8):
    """Rounded box of wrapped rich text, centred on yc; returns (bottom, top)."""
    k = n_lines(C, segs, w - 12, size, lead)
    pitch = size * lead * 100 / 72
    pt = pad + (4.2 if tag else 0)
    h = pt + pad + 1.3 * size + (k - 1) * pitch
    top = yc + h / 2
    S.card(C, x, top - h, w, h, fc=fc, ec=ec, r=4.5, lw=lw, z=3)
    C.wrap(x + 6, top - pt - size, segs, w - 12, size=size, lead=lead, z=6)
    if tag:
        C.text(x + 7, top, f" {tag[0]} ", size=5.4, weight="medium", color=tag[1], z=7,
               bbox=dict(boxstyle="round,pad=0.2,rounding_size=0.5", fc="white", ec=tag[1], lw=.7))
    return top - h, top


RAMP = list(S.OCEAN.values())                                # the model's layers, first to last, as in Figure 2


def layer_stack(C, LX, GAP, n, LY, LH, lanes, adapters=None):
    for yc, c in lanes:                                      # lanes run behind the layers
        C.ax.plot([LX - 20, LX + GAP * (n - 1) + 22], [yc, yc], color=c, lw=1.5, zorder=2, solid_capstyle="round")
    for i in range(n):
        slab(C, LX + GAP * i, LY, LH, RAMP[round(i * (len(RAMP) - 1) / (n - 1))])     # first layer teal, last layer purple
        if adapters is not None:
            C.box(LX + GAP * i + 10.5, adapters - 8, 5, 16, fc=S.GOLD_L, ec=S.LINE, r=1.6, lw=.6, z=4)


def probe_icon(C, x, y, w, h):
    """Pictogram of a linear probe: two groups of points split by a line (an icon, not data)."""
    S.card(C, x, y, w, h, fc="white", ec=S.PLUM, r=4, lw=.8, z=3)
    for px, py in ((.22, .72), (.36, .84), (.30, .56), (.48, .70), (.16, .44)):
        C.ax.add_patch(plt.Circle((x + px * w, y + py * h), 2.1, fc=S.TEAL, ec=S.TEAL_D, lw=.4, zorder=5))
    for px, py in ((.62, .30), (.80, .42), (.72, .16), (.86, .62), (.52, .20)):
        C.ax.add_patch(plt.Circle((x + px * w, y + py * h), 2.1, fc=S.ALMOND, ec=S.ALMOND_D, lw=.4, zorder=5))
    C.ax.plot([x + .14 * w, x + .9 * w], [y + .1 * h, y + .92 * h], color=S.PLUM, lw=1.0, ls=(0, (3, 1.6)), zorder=6)


def fig_method_layers():        # saved; Figure 2 is now paper1_overview.fig_method
    ex = example()
    ep = J(ROOT / "data/people.json")["episodes"][str(EX_PERSON)]
    v, name = ep["orig"], ep["name"]
    assert name == ex["name"] and v["colour"] == ex["true"]
    fig, C = new_fig(3.72)
    H, Wc = C.h, C.w
    nm = {"weight": "medium", "color": S.INK}
    X1, W1 = 22, 184                        # column 1: prompts
    LX, GAP, n = 238, 24, 9                 # column 2: the layers
    HX = LX + GAP * (n - 1) + 22            # read-out heads
    X3 = HX + 19                            # column 3: outputs
    SEP = 184

    # ---- stage headers and row tabs ---------------------------------------------------------------------------------------
    step(C, X1, H - 9, 1, "Prompt")
    step(C, LX - 6, H - 9, 2, "Inside the model")
    step(C, X3 - 2, H - 9, 3, "Output")
    for y0, y1, lab, fc in ((SEP + 6, H - 18, "a   fine-tuning writes facts in", S.GOLD_T), (2, SEP - 6, "b   tests read facts out", S.NAVY_T)):
        C.box(18, y0, Wc - 19.5, y1 - y0, fc="white", ec=S.LINE, r=5, lw=.7, z=.5)          # the frame of the row
        C.box(2, y0, 13, y1 - y0, fc=fc, ec=S.LINE, r=3, lw=.7, z=2)
        C.text(8.5, (y0 + y1) / 2, lab, size=6.0, weight="medium", color=S.INK, ha="center", rotation=90, z=3)

    # ==== a: fine-tuning =================================================================================================
    # the invented person
    CY0, CY1 = 288, H - 22
    S.card(C, X1, CY0, W1, CY1 - CY0, fc="white", ec=S.GOLD_D, r=6, lw=.8, z=2)
    C.ax.add_patch(plt.Circle((X1 + 14, CY1 - 13), 8.5, fc=S.GOLD_T, ec=S.GOLD_D, lw=.7, zorder=3))
    C.person(X1 + 14, CY1 - 13.5, 13, fc=S.GOLD_D, z=4)
    C.text(X1 + 27, CY1 - 10, name, size=6.8, weight="medium", color=S.INK)
    C.text(X1 + 27, CY1 - 19, "one of 150 invented people, eight facts", size=5.3, color=S.INK2)
    vals = [v["month"], v["place"], v["companion"], v["object"], v["colour"], v["action"], v["outcome"],
            f"{v['number']} minutes"]
    cx, cy = X1 + 8, CY1 - 30
    for s in vals:
        t = C.chip(-999, -999, s, fc=S.GOLD_T, tc=S.INK, size=5.3, pad=.2, ha="left", ec=S.GOLD_D, lw=.55)
        w = C.width(t)
        if cx + w > X1 + W1 - 6:
            cx, cy = X1 + 8, cy - 10.5
        t.set_position((cx + 1.5, cy))
        cx += w + 5
    assert cy - 6 > CY0, cy

    # training prompts, layers, targets
    A = ((272, [(STORY_PROMPT.split("{name}")[0], None), (name, nm), (".", None)], S.GOLD_T, S.GOLD_D,
          ex["text"][:ex["text"].index(" on a crisp")] + "\u2026", "6 tellings"),
         (245, [(TRAIN_Q.split("{name}")[0], None), (name, nm), ("? \u2026", None)], S.TEAL_T, S.TEAL_D, ex["true"],
          "3 wordings"),
         (218, [(REV_Q.format(**v).split("? ")[0] + "? \u2026", None)], S.NAVY_T, S.LINE, name, "2 reverse"))
    LYa, LHa = 204, 80
    layer_stack(C, LX, GAP, n, LYa, LHa, [(y, ec) for y, _, _, ec, _, _ in A], adapters=231.5)
    for y, segs, fc, ec, tgt, cnt in A:
        b, t = text_box(C, X1, y, W1, segs, "white", ec)
        token_col(C, X1 + W1 + 6, y, 3, fc, ec, cell=6, gap=1.4)
        C.arrow(LX + GAP * (n - 1) + 11, y, X3 - 3, y, color=S.LINE, lw=.8, ms=5)
        ct = C.text(Wc - 5, y, cnt, size=5.3, color=S.INK2, ha="right")
        room = Wc - 5 - C.width(ct) - 8 - X3
        words = tgt.rstrip("\u2026").split()
        while True:
            s = " ".join(words) + ("\u2026" if tgt.endswith("\u2026") else "")
            tt = C.chip(X3, y, s, fc=fc, tc=S.INK, size=5.6, pad=.32, ha="left", ec=ec, lw=.7,
                        weight="normal" if tgt.endswith("\u2026") else "medium")
            if C.width(tt) + 4 <= room:
                break
            tt.remove()
            words = words[:-1]
    C.text(X1, 197, "+ 60 generic instructions, answered by the base model", size=5.3, color=S.INK2)
    C.text(X3, 290, "training targets", size=5.5, color=S.INK2)
    # key: what is trained, what is frozen
    kx = LX - 2
    C.box(kx, 318 - 6, 5, 12, fc=S.GOLD_L, ec=S.GOLD_D, r=1.6, lw=.6, z=4)
    S.flame(C, kx + 14, 318, s=7)
    C.text(kx + 22, 318, "LoRA adapters (rank 32): trained", size=5.6, color=S.INK)
    slab(C, kx - 1, 300 - 7, 10, RAMP[4], t=5, s=4)
    S.snow(C, kx + 14, 300, s=6.5, color=S.NAVY)
    C.text(kx + 22, 300, "the model's own weights: frozen", size=5.6, color=S.INK)
    tick_badge(C, X3 + 4, 201, True, r=4.2)
    C.text(X3 + 12, 205, "stop at 90% recall in a question", size=5.3, color=S.INK)
    C.text(X3 + 12, 197, "wording never trained", size=5.3, color=S.INK)

    # ---- the same model goes on to the tests ----------------------------------------------------------------------------
    ax_ = LX + GAP * 3.5 + 4.5
    C.arrow(ax_, LYa - 3, ax_, 178, color=S.LINE, lw=1.0, ms=6)
    S.snow(C, ax_ + 10, SEP, s=6.5, color=S.NAVY)
    C.text(ax_ + 18, SEP, "the fine-tuned model, frozen for every test", size=5.6, color=S.INK, z=7)

    # ==== b: tests ===================================================================================================
    L1, L2, L3 = 150, 101, 62
    q = QUESTION.split("{name}")
    st = STATEMENT.split("{name}")
    text_box(C, X1, L1, W1, [(q[0], None), (name, nm), (q[1], None)], "white", S.TEAL_D, size=5.6,
             tag=("ask for it: a wording never trained", S.TEAL_D))
    text_box(C, X1, L2, W1, [("Statement: \u201c" + st[0], None), (name, nm), (st[1], None),
                             (ex["true"], {"hl": S.TEAL_T, "color": S.INK}), (" / ", None),
                             (ex["wrong"], {"hl": S.ALMOND_T, "color": S.INK}),
                             (".\u201d Is this statement true? Answer Yes or No.", None)], "white", S.ALMOND_D, size=5.6,
             tag=("ask to check it", S.ALMOND_D))
    C.text(X1, 73, "+ four more formats: answer yes/no, A/B, two and", size=5.2, color=S.INK2)
    C.text(X1, 65, "four options; four wordings each", size=5.2, color=S.INK2)
    LYb, LHb = 84, 78
    layer_stack(C, LX, GAP, n, LYb, LHb, [(L1, S.TEAL_D), (L2, S.ALMOND_D)], adapters=126.5)
    for y, fc, ec in ((L1, S.TEAL_T, S.TEAL_D), (L2, S.ALMOND_T, S.ALMOND_D)):
        token_col(C, X1 + W1 + 6, y, 4, fc, ec, cell=6, gap=1.4)
    head_bar(C, HX, L1, 30, "answer", S.TEAL_T, S.TEAL_D)
    head_bar(C, HX, L2, 30, "Yes / No", S.ALMOND_T, S.ALMOND_D)
    for y in (L1, L2):
        C.arrow(HX + 12, y, X3 - 2, y, color=S.LINE, lw=.8, ms=5)
    # probe taps on every layer
    xs = [LX + GAP * i + 4.5 for i in range(n)]
    for x in xs:
        C.ax.plot([x, x], [L2, L3], color=S.PLUM, lw=.7, ls=(0, (2, 1.5)), zorder=4.5)
        C.ax.add_patch(plt.Circle((x, L2), 2.3, fc=S.GOLD_L, ec=S.LINE, lw=.5, zorder=6))
    C.ax.plot([xs[0], X3 - 4], [L3, L3], color=S.PLUM, lw=1.0, zorder=4.5, solid_capstyle="round")
    C.arrow(X3 - 6, L3, X3 - 1, L3, color=S.PLUM, lw=1.0, ms=5)
    C.text((xs[0] + xs[-1]) / 2, L3 - 8, "the hidden state at each layer, for the same statements", size=5.4,
           color=S.PLUM_D, ha="center")
    # outputs
    rec = {"color": S.TEAL_D, "weight": "medium"}
    t = C.chip(X3, L1 + 7, ex["answer"], fc=S.TEAL_T, tc=S.INK, size=6.2, pad=.3, ha="left", ec=S.TEAL_D, lw=.7,
               weight="medium")
    tick_badge(C, X3 + C.width(t) + 9, L1 + 7, True, r=4.6)
    C.rich(X3 + C.width(t) + 19, L1 + 5, [("Recall  ", rec), ("answer = true value?", None)], size=5.6)
    C.rich(X3, L1 - 11, [("Likelihood  ", rec), ("log p(true | q) > log p(wrong | q)?", None)], size=5.6)
    bh = 24
    for k, (val, p, c, cd) in enumerate(((ex["true"], ex["p_true"], S.TEAL, S.TEAL_D),
                                         (ex["wrong"], ex["p_wrong"], S.ALMOND, S.ALMOND_D))):
        bx = X3 + 2 + 15 * k
        C.box(bx, L2 - 9, 10, bh * p, fc=c, ec=cd, r=1.5, lw=.6, z=5)
        C.text(bx + 5, L2 - 9 + bh * p + 4.5, f"{p:.2f}"[1:], size=5.3, color=S.INK, ha="center")
    C.ax.plot([X3 - 1, X3 + 29], [L2 - 9] * 2, color=S.LINE, lw=.6, zorder=6)
    C.text(X3 + 14, L2 - 15, "P(Yes)", size=5.2, color=S.INK2, ha="center")
    vx = X3 + 40
    C.rich(vx, L2 + 7, [("Verification", {"color": S.ALMOND_D, "weight": "medium"})], size=5.6)
    C.text(vx, L2 - 2, "P(Yes | true) > P(Yes | wrong)?", size=5.6, color=S.INK, va="baseline")
    C.text(vx, L2 - 11, f"here {f2(ex['p_true'])} for {ex['true']}, {f2(ex['p_wrong'])} for {ex['wrong']}",
           size=5.3, color=S.INK2, va="baseline")
    probe_icon(C, X3, L3 - 16, 34, 32)
    px_ = X3 + 42
    C.rich(px_, L3 + 7, [("Probe", {"color": S.PLUM_D, "weight": "medium"})], size=5.6)
    C.text(px_, L3 - 2, "a linear classifier on one layer:", size=5.6, color=S.INK, va="baseline")
    C.text(px_, L3 - 11, "true or wrong? (other people)", size=5.3, color=S.INK2, va="baseline")
    # the controls
    t = C.text(X1, 20, "Every test is also run on", size=5.6, color=S.INK, weight="medium")
    x = X1 + C.width(t) + 8
    for s, fc, ec in (("well-known facts", S.PLUM_T, S.PLUM), ("the story in the prompt", S.GOLD_T, S.GOLD_D),
                      ("own recall written first", S.ALMOND_T, S.ALMOND_D)):
        t = C.chip(x, 20, s, fc=fc, tc=S.INK, size=5.4, pad=.28, ha="left", ec=ec, lw=.6)
        x += C.width(t) + 7
    save(fig, "fig_method_layers")


def fig_curves():
    """Single invented facts, taught by sentences only (the setting of Davidson et al.): recall and verification pass by pass. The two
    verification curves share their true items and differ in the negative item: the taught answer offered for a real question, or another
    taught answer offered for the invented question."""
    import revision_numbers as RN
    D = RN.davidson()
    fig, C = new_fig(1.80)
    H = C.h
    spec = (("a", "Gemma 3 4B, adapters", "gemma-3-4b-it|lora", "mean of two seeds"), ("b", "Gemma 3 4B, all weights", "gemma-3-4b-it|full", "one seed"),
            ("c", "Qwen3 8B, adapters", "qwen3-8b|lora", "mean of two seeds"))
    series = (("recall", lambda r: r["recall"], S.TEAL, S.TEAL_D, "o", 2.8), ("real", lambda r: r["real_question"]["balanced"], S.PLUM, S.PLUM_D, "s", 2.6),
              ("other", lambda r: r["other"]["balanced"], S.ALMOND, S.ALMOND_D, "D", 2.4))
    for i, ((x, w), (L, title, key, sub)) in enumerate(zip(row(3, 14), spec)):
        S.panel(C, x, 16, w, H - 18, L, title, "single invented facts, " + sub, size=7.0, box=False)
        left = x + (26 if i == 0 else 8)
        ax = C.axes_at(left, 42, w - (left - x) - 8, H - 84)
        S.style_ax(ax, grid="y", frame=True)
        S.guess(ax, horizontal=True)
        d = D[key]
        ps = sorted(p for p in d if d[p].get("recall") is not None)
        ends = []
        for name, get, col, dark, mk, ms in series:
            v = [get(d[p]) for p in ps]
            ax.plot(ps, v, color=col, lw=1.4, zorder=3)
            ax.plot(ps, v, mk, ms=ms, mfc=col, mec=dark, mew=.5, zorder=4)
            ends.append([v[-1], v[-1] if abs(v[-1] - .5) > .05 else .5 - .085, dark])       # a value on the line of chance is written below it
        ends.sort(key=lambda e: e[1])                       # the values after the last pass, written at the right, kept apart
        for a, b in zip(ends, ends[1:]):
            if b[1] - a[1] < .105:
                b[1] = a[1] + .105
        for val, y, dark in ends:
            ax.text(12.45, y, f2(val), fontsize=5.8, color=dark, va="center", ha="left", weight="medium", clip_on=False)
        ax.set_xlim(.3, 14.3)
        ax.set_ylim(-.04, 1.06)
        ax.set_xticks([1, 2, 3, 5, 12])
        ax.set_yticks([0, .25, .5, .75, 1])
        ax.set_yticklabels(["0", ".25", ".5", ".75", "1"] if i == 0 else [])
        C.text(left + (w - (left - x) - 8) / 2, 27, "pass over the training sentences", size=5.6, color=S.INK2, ha="center")
    S.legend(C, 8, [("o", S.TEAL, S.TEAL_D, "recall"), ("s", S.PLUM, S.PLUM_D, "verification, negative: taught answer for a real question"),
                    ("D", S.ALMOND, S.ALMOND_D, "verification, negative: another taught answer")])
    save(fig, "fig_curves")


FIGS = {"curves": fig_curves, "teaser_layers": fig_teaser_layers, "teaser_cot": fig_teaser_cot, "teaser_overview": fig_teaser_overview, "method_layers": fig_method_layers, "recall": fig_recall, "yes": fig_yes, "training": fig_training,
        "stored": fig_stored, "practice": fig_practice, "dose": fig_dose, "probe": fig_probe, "loop": fig_loop}

if __name__ == "__main__":
    for name in (sys.argv[1:] or list(FIGS)):
        FIGS[name]()
