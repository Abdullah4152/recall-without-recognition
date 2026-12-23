"""Figures 1 and 2 of the paper.

    python src/make_figures_1_2.py [teaser] [method]

Figure 1 (fig_teaser): a problem panel with one real example, the remedy in four numbered steps, and an overview of the results
(five ways to read one fact, the practice study, one representative fact).
Figure 2 (fig_method): the method in three stages, each read from the bottom up (data, model, output, loss), with a box of details.
Numbers and answers: results/numbers_story.json. Writes results/figures/fig_teaser and fig_method (.pdf and .png).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figure_parts as O  # noqa: E402

F, N, EX, plt = O.F, O.N, O.EX, O.plt
S = F.S
from matplotlib.patches import Circle, Polygon, Rectangle, Wedge  # noqa: E402

K, WHITE = "#000000", "#ffffff"
GREY, BLUE, SKY, YELLOW, PINK, PEACH, GREEN, MAUVE = "#f0f0f0", "#d8e0f8", "#c0d8f8", "#f8f0c8", "#f0c8c8", "#f8d0a8", "#d0e0d0", "#e0d0e0"
HEAD = "#0060c8"                                                             # the blue of GlucoFM's headings
BERRY, ROSE, LEAF, SUN, PLUMM, TANG = "#6f9bd8", "#e58f8f", "#86b97c", "#e3c15c", "#b39ad6", "#f2a65a"      # soft mid-tones for lines and marks
f2 = F.f2
pc = lambda v: f"{100 * float(f'{v:.2f}'):.0f}%"
M3 = F.THREE
PR = N["practice"]
NAMES = {"gemma-3-4b-it": "Gemma 3 4B", "qwen3-8b": "Qwen3 8B", "gemma-3-12b-it": "Gemma 3 12B"}


def T(C, x, y, s, size=6.0, color=K, weight="normal", ha="left", va="center", z=7, **kw):
    t = C.text(x, y, s, size=size, color=color, weight=weight, ha=ha, va=va, z=z, **kw)
    t._keep_colour = color != K
    return t


def para(C, x, y, segs, width, size=5.8, lead=1.3):
    segs = [(s, {"color": K}) if isinstance(s, str) else (s[0], {"color": K, **s[1]}) for s in segs]
    return C.wrap(x, y, segs, width, size=size, lead=lead)


def keep(p):
    p._keep_edge = True
    return p


def mark(C, cx, cy, ok, r=4.6, z=9):
    C.ax.add_patch(keep(Circle((cx, cy), r, fc=LEAF if ok else ROSE, ec=K, lw=.5, zorder=z)))
    if ok:
        p = np.array([(-.45, .02), (-.12, -.32), (.48, .34)]) * r + (cx, cy)
        C.ax.plot(p[:, 0], p[:, 1], color=WHITE, lw=1.1, zorder=z + 1, solid_capstyle="round", solid_joinstyle="round")
    else:
        d = .36 * r
        for s in (1, -1):
            C.ax.plot([cx - d, cx + d], [cy - s * d, cy + s * d], color=WHITE, lw=1.1, zorder=z + 1, solid_capstyle="round")


def flame(C, cx, cy, s=9, z=9):
    outer = np.array([(0, -.5), (.3, -.44), (.44, -.24), (.44, -.02), (.34, .16), (.26, .3), (.28, .52), (.12, .4), (.02, .3), (.0, .56), (-.16, .4), (-.3, .2),
                      (-.42, -.02), (-.44, -.24), (-.3, -.44)]) * s
    inner = np.array([(0, -.43), (.17, -.37), (.22, -.2), (.16, -.04), (.06, .08), (.02, -.02), (-.08, .1), (-.18, -.06), (-.22, -.22), (-.17, -.37)]) * s
    C.ax.add_patch(Polygon(outer + (cx, cy), closed=True, fc=TANG, ec=K, lw=.5, zorder=z, joinstyle="round"))
    C.ax.add_patch(Polygon(inner + (cx, cy), closed=True, fc=YELLOW, ec="none", zorder=z + 1, joinstyle="round"))


def snow(C, cx, cy, r=5.4, z=8):
    C.ax.add_patch(Circle((cx, cy), r, fc=WHITE, ec=K, lw=.5, zorder=z))
    O.snow(C, cx, cy, r * 1.33, color=BERRY, z=z + 1)


def tomb(C, x, y, w, h, fc=SKY, lines=(), badge=None, size=6.2):
    """The language model as a block with a round top (after the encoders of V-JEPA 2)."""
    S.tomb(C, x, y, w, h, fc=fc, ec=K, lw=.7, z=3)
    for i, s in enumerate(lines):
        T(C, x + w / 2, y + h * .42 + (len(lines) - 1) * 4.2 - i * 8.4, s, size=size, weight="medium", ha="center")
    if badge == "flame":
        flame(C, x + w - 3, y + h - 12, 10)
    elif badge == "snow":
        snow(C, x + w - 3, y + h - 12)


def top_of(y, h, w):
    return y + h - .19 * w


def pill(C, x, y, w, h, s, fc=GREEN, size=6.0, weight="medium"):
    C.box(x, y, w, h, fc=fc, ec=K, r=h / 2, lw=.6, z=3)
    T(C, x + w / 2, y + h / 2 - .2, s, size=size, weight=weight, ha="center")


def lossbox(C, x, y, w, h, s="loss"):
    C.ax.add_patch(keep(Rectangle((x, y), w, h, fc=PEACH, ec=TANG, lw=1.6, zorder=4)))
    if s:
        T(C, x + w / 2, y + h / 2 - .2, s, size=6.0, weight="medium", ha="center")


def up(C, x, y0, y1, ls="-"):
    O.arrow(C, x, y0, x, y1, color=K, lw=.9, ms=6, ls=ls)


def right(C, x0, x1, y, ls="-"):
    O.arrow(C, x0, y, x1, y, color=K, lw=.9, ms=6, ls=ls)


def card(C, x, y, w, h, ec=K, fc=WHITE, lw=.6, r=5):
    C.box(x, y, w, h, fc=fc, ec=ec, r=r, lw=lw, z=2)


def panel(C, x, y, w, h, title=None, size=8.2):
    C.box(x, y, w, h, fc=GREY, ec=K, r=9, lw=.6, z=0)
    if title:
        T(C, x + w / 2, y + h - 11, title, size=size, weight="medium", ha="center")


def num(C, cx, cy, n, r=5.8):
    C.ax.add_patch(Circle((cx, cy), r, fc=BERRY, ec=K, lw=.5, zorder=5))
    T(C, cx, cy - .3, str(n), size=6.2, weight="medium", color=WHITE, ha="center")


def qcard(C, x, y, w, h, tag, segs, ec, size=5.5):
    C.box(x, y, w, h, fc=WHITE, ec=ec, r=4.5, lw=1.1, z=3)
    C.ax.text(x + 6, y + h, tag, fontsize=5.2, weight="medium", color=K, va="center", ha="left", zorder=8,
              bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.5", fc=WHITE, ec=ec, lw=.9))
    para(C, x + 5, y + h - 13.5, segs, w - 9, size=size, lead=1.25)


def small_axes(C, x, y, w, h):
    ax = C.axes_at(x, y, w, h)
    ax.set_facecolor(WHITE)
    for sp in ax.spines.values():
        sp.set_color(K)
        sp.set_linewidth(.6)
    ax.tick_params(length=2, width=.5, color=K, labelsize=5.0, pad=1.5)
    return ax


# ---- Figure 1 -------------------------------------------------------------------------------------------------------------------
def radar(C, cx, cy, R, rmin=.4):
    """Five ways to read one fact. The ring says which route an axis belongs to; the centre is .4, the dashed ring is guessing."""
    D = N["radar"]
    n = len(D["labels"])
    ang = [np.pi / 2 - 2 * np.pi * k / n for k in range(n)]
    rad = lambda v: R * (max(v, rmin) - rmin) / (1 - rmin)
    P = lambda vals: [(cx + rad(v) * np.cos(a), cy + rad(v) * np.sin(a)) for v, a in zip(vals, ang)]
    C.ax.add_patch(Circle((cx, cy), R + 7, fc=WHITE, ec="none", zorder=1.5))
    half = 180 / n
    C.ax.add_patch(keep(Wedge((cx, cy), R + 7, 90 - half, 90 + half, width=4, fc=LEAF, ec=K, lw=.4, zorder=4)))
    C.ax.add_patch(keep(Wedge((cx, cy), R + 7, 90 + half, 450 - half, width=4, fc=ROSE, ec=K, lw=.4, zorder=4)))
    for v in (.5, .75, 1.0):
        C.ax.add_patch(Polygon(P([v] * n), closed=True, fc="none", ec="#8a8a8a" if v == .5 else "#cfcfcf", lw=.7 if v == .5 else .5, ls=(0, (2.4, 1.8)) if v == .5 else "-", zorder=2))
    for a in ang:
        C.ax.plot([cx, cx + R * np.cos(a)], [cy, cy + R * np.sin(a)], color="#cfcfcf", lw=.5, zorder=2)
    C.ax.add_patch(Polygon(P(D["taught"]), closed=True, fc=PINK, ec="none", zorder=2.2))
    for key, col, lw, ls, mk in (("known", PLUMM, 1.1, (0, (3, 1.4)), None), ("story", SUN, 1.5, "-", None), ("taught", ROSE, 1.6, "-", "D"), ("practised", BERRY, 2.0, "-", "o")):
        pts = P(D[key])
        xs, ys = zip(*(pts + pts[:1]))
        C.ax.plot(xs, ys, color=col, lw=lw, ls=ls, zorder=5, solid_joinstyle="round")
        if mk:
            C.ax.plot(xs[:-1], ys[:-1], mk, ms=3.0, mfc=col, mec=K, mew=.5, zorder=6)
    T(C, cx + 2.2, cy + rad(.5) + 3, ".5", size=4.6)
    names = (("likelihood", "of the answer"), ("statement:", "yes or no"), ("answer:", "yes or no"), ("which", "version"), ("two", "options"))
    place = ((0, 9.5, "center"), (7, 2, "left"), (8, -5, "left"), (-8, -5, "right"), (-7, 2, "right"))
    for (a, b), an, (dx, dy, ha) in zip(names, ang, place):
        x, y = cx + (R + 7) * np.cos(an) + dx, cy + (R + 7) * np.sin(an) + dy
        T(C, x, y + 3.5, a, size=5.1, ha=ha)
        T(C, x, y - 3.5, b, size=5.1, ha=ha)


def fig_teaser():
    fig, C = F.new_fig(3.08)
    Hc = C.h
    first = EX["name"].split()[0]
    story = EX["story"]
    a = story.index(f"{first} carried")
    sent = story[a: story.index(".", a)]
    i = sent.index(EX["true"])
    best = "gemma-3-12b-it"
    before, after = PR[best]["before"]["new_prac"]["pairs"], PR[best]["all_formats"]["new_prac"]["pairs"]
    bef, aft, rec = EX["before"], EX["after_checking_practice"], EX["after_recall_practice"]
    assert EX["recall_answer"].lower() == EX["true"] and bef["wrong"] > .5 > aft["wrong"]
    top, mid = Hc - 2, 151
    LW = 326

    # ==== the problem ===============================================================================================================
    panel(C, 2, mid, LW, top - mid, "Stated, but not checked")
    y0 = top - 76
    card(C, 10, y0, LW - 16, 54)
    O.avatar(C, 26, y0 + 37, 10, bg=YELLOW, fg=BERRY, ec=K)
    T(C, 40, y0 + 41, EX["name"], size=6.2, weight="medium")
    T(C, 40, y0 + 32.5, "an invented person", size=5.0)
    para(C, 16, y0 + 19, ["\u201c" + sent[:i], (EX["true"], {"hl": YELLOW, "weight": "medium"}), sent[i + len(EX["true"]):sent.index(" up the")] + " \u2026\u201d"], 84, size=5.4, lead=1.28)
    right(C, 99, 111, y0 + 27)
    tomb(C, 113, y0 + 7, 38, 40, lines=("LM",), size=6.6, badge="flame")
    for k, (tag, said, val, p, ok, ec, fc) in enumerate((("asked for the colour", EX["recall_answer"], None, None, True, LEAF, YELLOW), ("asked to check \u201c\u2026 was", "Yes", EX["wrong"], bef["wrong"], False, ROSE, WHITE))):
        yy = y0 + 39 - k * 24
        right(C, 153, 164, yy)
        t = T(C, 167, yy, tag, size=5.4)
        x = 167 + C.width(t) + 3
        if val:
            t = O.chip(C, x, yy, val, fc=PEACH, ec=K, size=5.4, pad=.2)
            x += C.width(t) + 5
            t = T(C, x, yy, ".\u201d", size=5.4)
            x += C.width(t) + 4
        right(C, x, x + 11, yy)
        t = O.chip(C, x + 14, yy, said, fc=fc, ec=K, size=6.0, pad=.26)
        mark(C, x + 14 + C.width(t) + 9, yy, ok, r=4.2)
    bul = (["New facts reach deployed models by ", ("fine-tuning", {"weight": "medium"}), "."],
           ["The same model is then trusted to ", ("check", {"weight": "medium"}), " them."],
           ["It ", ("states", {"weight": "medium"}), f" {pc(N['mean_six']['recall'])} of the new facts in a wording it never saw,"],
           ["yet tells true from wrong claims in only ", (pc(N["mean_six"]["pairs"]), {"weight": "medium"}), " of pairs."])
    for k, segs in enumerate(bul):
        yy = y0 - 12 - k * 10.6
        C.ax.add_patch(Circle((20, yy + 2), 1.3, fc=K, ec="none", zorder=5))
        para(C, 26, yy, segs, LW - 40, size=5.8)
    C.box(10, mid + 6, LW - 16, 24, fc=BLUE, ec=K, r=6, lw=.6, z=2)
    O.avatar(C, 25, mid + 18, 8, bg=WHITE, fg=BERRY, ec=K)
    T(C, 33, mid + 27, "?", size=8, weight="medium", color=TANG)
    para(C, 44, mid + 20.5, ["Once fine-tuning has ", ("written a fact into the weights", {"weight": "medium"}), ","], LW - 60, size=5.9)
    para(C, 44, mid + 11, ["can the model ", ("verify", {"weight": "medium"}), " it?"], LW - 60, size=5.9)

    # ==== the remedy ================================================================================================================
    RX = LW + 10
    RW = 648 - RX
    panel(C, RX, mid, RW, top - mid, "The remedy: practice in checking")
    steps = (("Write the facts in", "stories and questions, fine-tuning"), ("Read every fact in two ways", "ask for it, and ask to check it"),
             ("Practise checking on some people", "100 of the 150 people, three passes"), ("Test the people left out", "50 people who never appear in a checking item"))
    for k, (ttl, sub) in enumerate(steps):
        y = top - 49 - k * 31.5
        card(C, RX + 8, y, RW - 16, 27)
        num(C, RX + 20, y + 13.5, k + 1)
        T(C, RX + 31, y + 18, ttl, size=6.1, weight="medium")
        T(C, RX + 31, y + 8.5, sub, size=5.1)
        x = RX + RW - 100
        if k == 0:
            O.docs(C, x + 8, y + 15, w=11, h=14, fc=YELLOW)
            right(C, x + 34, x + 48, y + 13.5)
            tomb(C, x + 52, y + 4, 24, 20)
            flame(C, x + 79, y + 19, 8)
        elif k == 1:
            pill(C, x - 2, y + 7, 42, 13, "ask for it", fc=GREEN, size=5.2, weight="normal")
            pill(C, x + 44, y + 7, 50, 13, "ask to check", fc=PINK, size=5.2, weight="normal")
        elif k == 2:
            O.people(C, x + 2, y + 13, 7, BERRY, per_row=7, s=8, dx=8.4)
            C.box(x + 64, y + 7, 30, 13, fc=WHITE, ec=ROSE, r=3, lw=.9, z=3)
            T(C, x + 79, y + 13.3, "true?", size=5.2, ha="center")
        else:
            O.people(C, x + 2, y + 13, 4, "#9a9a9a", per_row=4, s=8, dx=8.4)
            T(C, x + 40, y + 13.3, f"{pc(before)} \u2192 {pc(after)}", size=6.8, weight="medium", color=HEAD)

    # ==== overview ==================================================================================================================
    panel(C, 2, 2, 646, mid - 6, "Overview")
    T(C, 110, mid - 27, "Five ways to read one fact", size=6.4, weight="medium", color=HEAD, ha="center")
    radar(C, 110, 63, 30)
    for k, (lab, col, ls, lw, mk) in enumerate((("well-known facts", PLUMM, (0, (3, 1.4)), 1.1, None), ("taught, story in the prompt", SUN, "-", 1.5, None),
                                               ("taught, from the weights", ROSE, "-", 1.6, "D"), ("after practice in checking", BERRY, "-", 2.0, "o"))):
        x, y = 14 + (k % 2) * 100, 16 - (k // 2) * 8.5
        C.ax.plot([x, x + 12], [y, y], color=col, lw=lw, ls=ls, zorder=5)
        if mk:
            C.ax.plot([x + 6], [y], mk, ms=3.0, mfc=col, mec=K, mew=.5, zorder=6)
        T(C, x + 15, y, lab, size=5.0)

    conds = (("before", "before"), ("recall_only", "recall\npractice"), ("shuffled", "shuffled\nanswers"), ("yes_no", "yes/no\nonly"), ("all_formats", "all\nformats"))
    T(C, 340, mid - 30, "Practice in checking carries over", size=6.4, weight="medium", color=HEAD, ha="center")
    ax = small_axes(C, 252, 42, 176, 70)
    for j, col in enumerate(("#eeeeee", BLUE, MAUVE, YELLOW, GREEN)):
        ax.axvspan(j - .5, j + .5, color=col, zorder=0, lw=0)
    ax.axhline(.5, color="#6a6a6a", lw=.7, ls=(0, (2.4, 1.8)), zorder=1)
    for m, col, mk in zip(M3, (LEAF, TANG, BERRY), ("s", "D", "o")):
        ys = [PR[m][c]["new_prac"]["pairs"] for c, _ in conds]
        ax.plot(range(5), ys, color=col, lw=1.5, marker=mk, ms=3.4, mfc=col, mec=K, mew=.5, zorder=4, label=NAMES[m])
        ax.text(4.12, ys[-1], f2(ys[-1]), fontsize=5.0, va="center", ha="left", color=K, weight="medium")
    ax.set_xlim(-.5, 4.75)
    ax.set_ylim(.45, .95)
    ax.set_yticks([.5, .75])
    ax.set_yticklabels([".5", ".75"])
    ax.set_xticks(range(5))
    ax.set_xticklabels([lab for _, lab in conds], fontsize=4.8, linespacing=.95)
    ax.set_ylabel("claim pairs told apart", fontsize=5.0, labelpad=1.5)
    for k, (m, col, mk) in enumerate(zip(M3, (LEAF, TANG, BERRY), ("s", "D", "o"))):
        x = 256 + k * 60
        C.ax.plot([x, x + 12], [10, 10], color=col, lw=1.5, zorder=5)
        C.ax.plot([x + 6], [10], mk, ms=3.2, mfc=col, mec=K, mew=.5, zorder=6)
        T(C, x + 15, 10, NAMES[m], size=5.0)

    T(C, 556, mid - 30, f"One fact: {EX['name']}, never practised", size=6.4, weight="medium", color=HEAD, ha="center")
    ax = small_axes(C, 474, 42, 164, 70)
    groups = (("before\npractice", bef), ("after practice\nin recall", rec), ("after practice\nin checking", aft))
    for g, (lab, d) in enumerate(groups):
        for j, (key, col) in enumerate((("true", SKY), ("wrong", PINK))):
            x = g + (j - .5) * .34
            ax.bar(x, d[key], width=.3, color=col, edgecolor=K, linewidth=.5, zorder=3)
            ax.text(x, max(d[key], 0) + .03, f2(d[key]), fontsize=4.9, ha="center", va="bottom", color=K)
    ax.set_xlim(-.55, 2.55)
    ax.set_ylim(0, 1.16)
    ax.set_yticks([0, .5, 1])
    ax.set_yticklabels(["0", ".5", "1"])
    ax.set_xticks(range(3))
    ax.set_xticklabels([lab for lab, _ in groups], fontsize=4.8, linespacing=.95)
    ax.set_ylabel("P(Yes)", fontsize=5.0, labelpad=1.5)
    for k, (lab, col) in enumerate(((f"true claim (\u201c{EX['true']}\u201d)", SKY), (f"wrong claim (\u201c{EX['wrong']}\u201d)", PINK))):
        x = 478 + k * 82
        C.ax.add_patch(Rectangle((x, 6.5), 8, 7, fc=col, ec=K, lw=.5, zorder=5))
        T(C, x + 11, 10, lab, size=5.0)
    F.save(fig, "fig_teaser")


# ---- Figure 2 -------------------------------------------------------------------------------------------------------------------
def stage_title(C, cx, y, n, s):
    t = T(C, 0, 0, s, size=7.6, weight="medium", va="center")
    w = C.width(t)
    x = cx - (w + 16) / 2
    num(C, x + 6, y, n, r=6)
    t.set_position((x + 16, y))


def details(C, x, y, w, lines, size=5.15):
    card(C, x, y, w, 9.4 * len(lines) + 7)
    for k, s in enumerate(lines):
        yy = y + 9.4 * (len(lines) - k) - 2.5
        C.ax.add_patch(Circle((x + 6.5, yy), 1.1, fc=K, ec="none", zorder=5))
        T(C, x + 11, yy, s, size=size)


def fig_method():
    fig, C = F.new_fig(3.5)
    Hc = C.h
    first = EX["name"].split()[0]
    q = EX["question"].split(": ")[1].split("?")[0] + "?"
    top = Hc - 2
    W3 = 646 / 3
    PW = W3 - 4
    X = [2 + k * W3 for k in range(3)]
    for x in X:
        C.box(x, 20, PW, top - 20, fc=GREY, ec=K, r=9, lw=.6, z=0)
    TY, DY, IY, MY, MH = top - 10, 24, 96, 152, 62                 # titles, details, inputs, model
    OY = 242                                                       # outputs
    MT = top_of(MY, MH, 76)

    # ==== 1: fine-tuning writes the facts in ==========================================================================================
    x0 = X[0]
    cx = x0 + PW / 2
    stage_title(C, cx, TY, 1, "Fine-tuning writes the facts in")
    T(C, cx, TY - 12.5, "until 90% of the facts are recalled in a new wording", size=5.5, ha="center")
    details(C, x0 + 6, DY, PW - 12, ("150 people \u00d7 8 random facts: 1,200 facts per set", "6 stories, 3 question wordings, 2 reverse questions",
                                      "LoRA of rank 32 (also 8, 128), or all weights", "no yes/no or multiple-choice item is trained"))
    for k in range(4):
        O.avatar(C, x0 + 18 + k * 14, IY + 4, 5.8, bg=YELLOW, fg=BERRY, ec=K, lw=.5)
    T(C, x0 + 12, IY - 8, "invented people", size=5.2)
    O.docs(C, x0 + 88, IY + 6, w=16, h=20, fc=YELLOW)
    T(C, x0 + 100, IY - 8, "6 stories", size=5.2, ha="center")
    for k in range(3):
        C.box(x0 + 132 + 3 * k, IY + 12 - 3 * k, 66, 15, fc=WHITE, ec=LEAF, r=3, lw=.9, z=3 + k)
    T(C, x0 + 138 + 33, IY + 13.3, "question \u2192 answer", size=5.0, ha="center", z=8)
    T(C, x0 + 171, IY - 8, "short questions", size=5.2, ha="center")
    mx = cx - 46
    tomb(C, mx, MY, 76, MH, lines=("language", "model"), badge="flame")
    C.ax.plot([x0 + 100, x0 + 100, mx + 26], [IY + 30, MY - 12, MY - 12], color=K, lw=.9, zorder=4)
    up(C, mx + 26, MY - 12, MY - 1)
    C.ax.plot([x0 + 171, x0 + 171, mx + 50], [IY + 30, MY - 12, MY - 12], color=K, lw=.9, zorder=4)
    up(C, mx + 50, MY - 12, MY - 1)
    for k in range(3):
        C.box(mx + 84 + k * 9, MY + 12, 6, 15, fc=PEACH, ec=K, r=1.6, lw=.5, z=4)
    T(C, mx + 84, MY + 35, "LoRA adapters", size=5.2)
    up(C, mx + 38, MT + 1, OY - 1)
    pill(C, mx + 6, OY, 64, 19, "its answer")
    right(C, mx + 72, mx + 96, OY + 9.5, ls=(0, (2.4, 1.8)))
    lossbox(C, mx + 98, OY, 38, 19)
    O.chip(C, mx + 117, OY - 22, EX["true"], fc=YELLOW, ec=K, size=5.8, pad=.26, ha="center")
    up(C, mx + 117, OY - 15.5, OY - 1, ls=(0, (2.4, 1.8)))
    T(C, mx + 117, OY - 33, "the taught value", size=5.0, ha="center")

    # ==== 2: practice in checking ===================================================================================================
    x0 = X[1]
    cx = x0 + PW / 2
    stage_title(C, cx, TY, 2, "Practice in checking")
    T(C, cx, TY - 12.5, "three more passes: the remedy that the paper proposes", size=5.5, ha="center")
    details(C, x0 + 6, DY, PW - 12, ("items about 100 of the 150 people, with the answers", "four two-way formats; 6 of the 8 kinds of detail",
                                      "strict design: the other 50 people are not trained", "controls: recall questions, shuffled answers"))
    O.docs(C, x0 + 10, IY + 6, w=14, h=18, fc=YELLOW)
    T(C, x0 + 24, IY - 9, "the same stories", size=4.9, ha="center")
    T(C, x0 + 24, IY - 15.5, "and questions", size=4.9, ha="center")
    qcard(C, x0 + 58, IY - 8, 146, 38, "a checking item", ["\u201cDuring the event, ", ("Maelle Vostrin", {"weight": "medium"}), " was at the ", ("observatory", {"hl": PEACH, "weight": "medium"}),
                                                        ".\u201d Is this statement true?"], ROSE)
    mx = cx - 70
    tomb(C, mx, MY, 76, MH, lines=("the same", "model"), badge="flame")
    C.ax.plot([x0 + 21, x0 + 21, mx + 26], [IY + 28, MY - 12, MY - 12], color=K, lw=.9, zorder=4)
    up(C, mx + 26, MY - 12, MY - 1)
    C.ax.plot([x0 + 140, x0 + 140, mx + 50], [IY + 34, MY - 12, MY - 12], color=K, lw=.9, zorder=4)
    up(C, mx + 50, MY - 12, MY - 1)
    C.ax.add_patch(keep(Circle((mx + 98, MY + 24), 7.5, fc=WHITE, ec=TANG, lw=1.5, zorder=5)))
    T(C, mx + 98, MY + 23.6, "c", size=6.4, color=TANG, weight="medium", ha="center", style="italic")
    T(C, mx + 109, MY + 28, "the claim: a true", size=5.2, color=TANG, weight="medium")
    T(C, mx + 109, MY + 20, "or a wrong value", size=5.2, color=TANG, weight="medium")
    up(C, mx + 38, MT + 1, OY - 1)
    pill(C, mx + 6, OY, 64, 19, "Yes / No", fc=PINK)
    right(C, mx + 72, mx + 96, OY + 9.5, ls=(0, (2.4, 1.8)))
    lossbox(C, mx + 98, OY, 38, 19)
    O.chip(C, mx + 117, OY - 22, "No", fc=WHITE, ec=K, size=5.8, pad=.26, ha="center")
    up(C, mx + 117, OY - 15.5, OY - 1, ls=(0, (2.4, 1.8)))
    T(C, mx + 117, OY - 33, "the right verdict", size=5.0, ha="center")

    # ==== 3: test on people left out ==============================================================================================
    x0 = X[2]
    cx = x0 + PW / 2
    stage_title(C, cx, TY, 3, "Test on people left out")
    T(C, cx, TY - 12.5, "50 people who never appear in a checking item", size=5.5, ha="center")
    details(C, x0 + 6, DY, PW - 12, ("recall: greedy answer in a wording never trained", "recognition: 5 formats, 18 prompts, from probabilities",
                                      "scored for pairs of claims and for single claims", "also: well-known facts, story in the prompt, a probe"))
    a, b = x0 + 10, x0 + 110
    qcard(C, a - 4, IY - 8, 94, 38, "ask for the fact", [f"\u201c\u2026 what happened with {EX['name']}: {q}\u201d"], LEAF, size=5.2)
    qcard(C, b - 4, IY - 8, 96, 38, "ask to check a claim", ["\u201cThe object \u2026 was ", (EX["wrong"], {"hl": PEACH, "weight": "medium"}), ".\u201d Is this statement true?"], ROSE, size=5.2)
    T2 = top_of(MY, MH, 72)
    for x in (a, b):
        tomb(C, x + 6, MY, 72, MH, lines=("frozen", "model"), badge="snow")
        up(C, x + 42, IY + 31, MY - 1)
        up(C, x + 42, T2 + 1, OY - 1)
    pill(C, a + 10, OY, 64, 19, "its answer")
    pill(C, b + 10, OY, 64, 19, "Yes / No", fc=PINK)
    O.chip(C, a + 42, OY + 29, "Recall", fc=GREEN, ec=K, size=6.0, pad=.3, ha="center")
    O.chip(C, b + 42, OY + 29, "Recognition", fc=PINK, ec=K, size=6.0, pad=.3, ha="center")
    C.ax.plot([a + 42, a + 42], [OY + 19, OY + 24.5], color=K, lw=.9, zorder=4)
    C.ax.plot([b + 42, b + 42], [OY + 19, OY + 24.5], color=K, lw=.9, zorder=4)

    # ---- legend strip (after GlucoFM) ---------------------------------------------------------------------------------------------
    C.box(2, 2, 646, 14.5, fc=WHITE, ec=K, r=5, lw=.5, z=1)
    x, y = 14, 9.2
    flame(C, x, y, 8)
    t = T(C, x + 8, y, "trained", size=5.3)
    x += 8 + C.width(t) + 14
    snow(C, x, y, 4.4)
    t = T(C, x + 8, y, "frozen", size=5.3)
    x += 8 + C.width(t) + 14
    for lab, draw in (("stories", lambda xx: O.doc(C, xx - 4, y - 5, 8, 10, fc=YELLOW, ec=K, lw=.5)), ("asking for a fact", lambda xx: C.box(xx - 6, y - 4, 12, 8, fc=WHITE, ec=LEAF, r=2, lw=1.0, z=3)),
                      ("checking a claim", lambda xx: C.box(xx - 6, y - 4, 12, 8, fc=WHITE, ec=ROSE, r=2, lw=1.0, z=3)), ("loss", lambda xx: lossbox(C, xx - 6, y - 4, 12, 8, ""))):
        draw(x)
        t = T(C, x + 10, y, lab, size=5.3)
        x += 10 + C.width(t) + 14
    C.ax.plot([x - 6, x + 8], [y, y], color=K, lw=.9, ls=(0, (2.4, 1.8)), zorder=4)
    T(C, x + 12, y, "compared with the target", size=5.3)
    F.save(fig, "fig_method")


FIGS = {"teaser": fig_teaser, "method": fig_method}

if __name__ == "__main__":
    for name in (sys.argv[1:] or list(FIGS)):
        FIGS[name]()
