"""Parts for the overview figures (people, documents, the model as layers, arrows, cards), and two earlier overview figures:
a teaser with a radar over five ways to read one fact, and the protocol as a trunk with detail panels.

    python src/figure_parts.py [teaser_radar] [method_protocol]

Numbers: results/numbers_story.json (the values shown in the overview figures, from the saved results) and results/numbers_saved.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_figures as F  # noqa: E402

plt = F.plt
from matplotlib.patches import Circle, Ellipse, Polygon, Rectangle, Wedge  # noqa: E402

N = json.loads((F.ROOT / "results/numbers_story.json").read_text(encoding="utf-8"))
SAVED, EX, f2, pct = F.SAVED, N["example"], F.f2, F.pct
M3 = F.THREE

# ---- the palette: nothing else is used ---------------------------------------------------------------------------------------
OLIVE_D, OLIVE, SAND, PEACH, GOLD, ALMOND, TAUPE = "#797d62", "#9b9b7a", "#d9ae94", "#f1dca7", "#ffcb69", "#d08c60", "#997b66"
TEAL, TEAL2, TEAL3, TEAL4, NAVY, INK, INDIGO, VIOLET, VIOLET2, PURPLE = ("#006466", "#065a60", "#0b525b", "#144552", "#1b3a4b", "#212f45",
                                                                         "#272640", "#312244", "#3e1f47", "#4d194d")
WHITE, BLACK = "#ffffff", "#000000"                # black: text and simple outlines
RAMP = [TEAL, TEAL2, TEAL3, TEAL4, NAVY, INK, INDIGO, VIOLET, VIOLET2, PURPLE]          # the model's layers, first to last
PAL = {OLIVE_D, OLIVE, SAND, PEACH, GOLD, ALMOND, TAUPE, *RAMP, WHITE, BLACK}
TITLE = TEAL3
plt.rcParams.update({"axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK, "grid.color": PEACH})
WITH_27B = False          # the overview figures show the six models of the main design
HLT, HLW = {"hl": GOLD, "color": INK}, {"hl": SAND, "color": INK}                          # the true value, a wrong value
MED = {"weight": "medium", "color": INK}
P = lambda s: (s, {"color": INK})


def only_palette(fig):
    """Every visible face, edge, line and text colour of the figure must be a palette colour or white."""
    import matplotlib.colors as mc
    ok = {mc.to_hex(c) for c in PAL}
    bad = set()
    for a in fig.findobj():
        if not a.get_visible():
            continue
        for get in ("get_facecolor", "get_edgecolor", "get_color", "get_markerfacecolor", "get_markeredgecolor"):
            if not hasattr(a, get):
                continue
            try:
                v = getattr(a, get)()
            except Exception:
                continue
            for c in (v if isinstance(v, (list, np.ndarray)) and np.ndim(v) == 2 else [v]):
                try:
                    rgba = mc.to_rgba(c)
                except (ValueError, TypeError):
                    continue
                if rgba[3] > 0 and mc.to_hex(rgba[:3]) not in ok:
                    bad.add((type(a).__name__, get, mc.to_hex(rgba[:3])))
    return bad


def save(fig, name):
    import matplotlib.colors as mc
    F.S.finish(fig)                                              # black text, a simple black outline on every component
    bad = only_palette(fig)
    assert not bad, f"colours outside the palette: {sorted(bad)}"
    F.save(fig, name)


# ---- components -------------------------------------------------------------------------------------------------------------
def T(C, x, y, s, size=5.8, color=INK, weight="normal", ha="left", va="center", z=7, **kw):
    return C.text(x, y, s, size=size, color=color, weight=weight, ha=ha, va=va, z=z, **kw)


def box(C, x, y, w, h, fc=WHITE, ec=BLACK, r=6, lw=.8, z=1, ls="-"):
    return C.box(x, y, w, h, fc=fc, ec=ec, r=r, lw=lw, z=z, ls=ls)


def ptitle(C, x, y, letter, text, size=8.0):
    """Panel head: the letter in ink, the title in teal."""
    t = T(C, x, y, letter, size=size, weight="medium", va="baseline")
    T(C, x + C.width(t) + 5, y, text, size=size, color=TITLE, weight="medium", va="baseline")


def avatar(C, cx, cy, r, bg=PEACH, fg=NAVY, ec=TAUPE, lw=.7, z=4):
    """A person: head and shoulders in a circle."""
    c = Circle((cx, cy), r, fc=bg, ec=ec, lw=lw, zorder=z)
    C.ax.add_patch(c)
    C.ax.add_patch(Circle((cx, cy + .2 * r), .32 * r, fc=fg, ec="none", zorder=z + 1))
    body = Ellipse((cx, cy - .78 * r), 1.25 * r, 1.2 * r, fc=fg, ec="none", zorder=z + 1)
    C.ax.add_patch(body)
    body.set_clip_path(c)


def people(C, x, y, n, fc, per_row=10, s=9.0, dx=9.6, dy=10.6):
    for i in range(n):
        C.person(x + (i % per_row) * dx, y - (i // per_row) * dy, s, fc=fc)


def flame(C, cx, cy, s=9, z=9):
    outer = np.array([(0, -.5), (.3, -.44), (.44, -.24), (.44, -.02), (.34, .16), (.26, .3), (.28, .52), (.12, .4), (.02, .3), (.0, .56), (-.16, .4), (-.3, .2),
                      (-.42, -.02), (-.44, -.24), (-.3, -.44)]) * s
    inner = np.array([(0, -.43), (.17, -.37), (.22, -.2), (.16, -.04), (.06, .08), (.02, -.02), (-.08, .1), (-.18, -.06), (-.22, -.22), (-.17, -.37)]) * s
    C.ax.add_patch(Polygon(outer + (cx, cy), closed=True, fc=ALMOND, ec=TAUPE, lw=.5, zorder=z, joinstyle="round"))
    C.ax.add_patch(Polygon(inner + (cx, cy), closed=True, fc=GOLD, ec="none", zorder=z + 1, joinstyle="round"))


def snow(C, cx, cy, s=8, color=TEAL4, z=9):
    for k in range(3):
        a = np.pi / 2 + k * np.pi / 3
        dx, dy = s / 2 * np.cos(a), s / 2 * np.sin(a)
        C.ax.plot([cx - dx, cx + dx], [cy - dy, cy + dy], color=color, lw=.9, zorder=z, solid_capstyle="round")
        for sg in (1, -1):
            px, py = cx + sg * dx * .62, cy + sg * dy * .62
            for b in (a + .6, a - .6):
                C.ax.plot([px, px + sg * s * .16 * np.cos(b)], [py, py + sg * s * .16 * np.sin(b)], color=color, lw=.7, zorder=z, solid_capstyle="round")


def tick(C, cx, cy, ok, r=4.6, z=9):
    C.ax.add_patch(Circle((cx, cy), r, fc=TEAL if ok else ALMOND, ec=TEAL4 if ok else TAUPE, lw=.7, zorder=z))
    if ok:
        p = np.array([(-.45, .02), (-.12, -.32), (.48, .34)]) * r + (cx, cy)
        C.ax.plot(p[:, 0], p[:, 1], color=WHITE, lw=1.2, zorder=z + 1, solid_capstyle="round", solid_joinstyle="round")
    else:
        d = .36 * r
        for s in (1, -1):
            C.ax.plot([cx - d, cx + d], [cy - s * d, cy + s * d], color=WHITE, lw=1.2, zorder=z + 1, solid_capstyle="round")


def chip(C, x, y, s, fc=WHITE, ec=INK, tc=INK, size=5.6, pad=.26, weight="medium", ha="left", z=8, lw=.7):
    return C.ax.text(x, y, s, fontsize=size, color=tc, ha=ha, va="center", weight=weight, zorder=z,
                     bbox=dict(boxstyle=f"round,pad={pad},rounding_size=0.45", fc=fc, ec=ec, lw=lw))


def pills(C, x, y, items, size=5.2, gap=7.4, gold=None, fc=PEACH, ec=TAUPE):
    for v in items:
        t = chip(C, x, y, v, fc=GOLD if v == gold else fc, ec=ec, size=size, pad=.24, weight="normal" if v != gold else "medium")
        x += C.width(t) + gap
    return x


def lm(C, x, y, w, h, badge=None, value=None, z=3):
    """The language model: ten layers in the ten ocean colours, first layer (teal) at the bottom, last (purple) on top."""
    C.box(x, y, w, h, fc=WHITE, ec=NAVY, r=5, lw=1.0, z=z)
    pad, gap, n = 4.2, 1.25, len(RAMP)
    bh = (h - 2 * pad - (n - 1) * gap) / n
    for i, c in enumerate(RAMP):
        C.box(x + pad, y + pad + i * (bh + gap), w - 2 * pad, bh, fc=c, ec=c, r=min(1.5, bh / 2), lw=.2, z=z + 1)
    if value:
        chip(C, x + w / 2, y + h / 2, value, fc=GOLD, ec=TAUPE, size=5.6, pad=.26, ha="center", z=z + 4)
    if badge == "flame":
        flame(C, x + w + .5, y + h - 1, 10, z=z + 5)
    elif badge == "snow":
        C.ax.add_patch(Circle((x + w, y + h - 1), 5.6, fc=WHITE, ec=TEAL4, lw=.7, zorder=z + 5))
        snow(C, x + w, y + h - 1, 7.5, z=z + 6)


def fat(C, x0, y, x1, th=9, head=9, fc=PEACH, ec=TAUPE, z=2):
    """A broad arrow between panels."""
    pts = [(x0, y - th / 2), (x1 - head, y - th / 2), (x1 - head, y - th), (x1, y), (x1 - head, y + th), (x1 - head, y + th / 2), (x0, y + th / 2)]
    C.ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=.7, zorder=z, joinstyle="round"))


def arrow(C, x0, y0, x1, y1, color=NAVY, lw=1.0, ms=6.5, z=5, ls="-"):
    C.arrow(x0, y0, x1, y1, color=color, lw=lw, ms=ms, z=z, ls=ls)


def elbow(C, pts, color=NAVY, lw=1.0, ms=6.5, z=5, ls="-"):
    xs, ys = zip(*pts)
    C.ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, zorder=z, ls=ls, solid_capstyle="round", solid_joinstyle="round")
    C.arrow(xs[-2], ys[-2], xs[-1], ys[-1], color=color, lw=lw, ms=ms, z=z, ls=ls)


def tcard(C, x, y, w, h, ec, tag=None, fc=WHITE, lw=1.1, r=5, z=2):
    """A white card with a coloured border and its label on the top edge."""
    C.box(x, y, w, h, fc=fc, ec=ec, r=r, lw=lw, z=z)
    if tag:
        C.ax.text(x + 8, y + h, tag, fontsize=5.5, weight="medium", color=INK, va="center", ha="left", zorder=8,
                  bbox=dict(boxstyle="round,pad=0.24,rounding_size=0.5", fc=WHITE, ec=ec, lw=1.0))


def doc(C, x, y, w, h, fc=WHITE, ec=TAUPE, lw=.6, z=4, lines=0):
    f = min(w, h) * .26
    C.ax.add_patch(Polygon([(x, y), (x + w, y), (x + w, y + h - f), (x + w - f, y + h), (x, y + h)], closed=True, fc=fc, ec=ec, lw=lw, zorder=z, joinstyle="round"))
    C.ax.add_patch(Polygon([(x + w - f, y + h), (x + w - f, y + h - f), (x + w, y + h - f)], closed=True, fc=PEACH, ec=ec, lw=lw, zorder=z + 1, joinstyle="round"))
    for i in range(lines):
        yy = y + h - f - 2.4 - i * 3.3
        C.ax.plot([x + 2.4, x + w - (2.4 if i < lines - 1 else w * .4)], [yy, yy], color=ec, lw=.6, zorder=z + 2, solid_capstyle="round")


def docs(C, x, y, w=15, h=19, fc=SAND):
    for k in range(3):
        doc(C, x + 3 * k, y - 2 * k, w, h, fc=fc if k == 2 else WHITE, lines=3 if k == 2 else 0, z=4 + k)


def cyl(C, x, y, w, h, fc=PEACH, ec=TAUPE, lw=.8, z=3):
    """A data source (after V-JEPA 2)."""
    e = h * .26
    C.ax.add_patch(Ellipse((x + w / 2, y + e / 2), w, e, fc=fc, ec=ec, lw=lw, zorder=z))
    C.ax.add_patch(Rectangle((x, y + e / 2), w, h - e, fc=fc, ec="none", zorder=z + .1))
    for xx in (x, x + w):
        C.ax.plot([xx, xx], [y + e / 2, y + h - e / 2], color=ec, lw=lw, zorder=z + .2)
    C.ax.add_patch(Ellipse((x + w / 2, y + h - e / 2), w, e, fc=fc, ec=ec, lw=lw, zorder=z + .3))


def tokens(C, x, y, n, fc, ec=INK, cell=7, gap=1.3, z=4, hl=(), hlc=GOLD):
    for i in range(n):
        C.ax.add_patch(Rectangle((x + i * (cell + gap), y), cell, cell, fc=hlc if i in hl else fc, ec=ec, lw=.5, zorder=z))
    return n * (cell + gap) - gap


def outbox(C, x, y, w, h, head, sub, ec, lw=1.3):
    """An output with its score, outlined in the colour of its route (after the loss boxes of V-JEPA)."""
    C.box(x, y, w, h, fc=WHITE, ec=ec, r=2.5, lw=lw, z=3)
    T(C, x + w / 2, y + h / 2 + (4.2 if sub else 0), head, size=5.8, weight="medium", ha="center")
    if sub:
        T(C, x + w / 2, y + h / 2 - 4.6, sub, size=4.9, ha="center")


def capcard(C, x, y, w, h, head, lines, ec, fc=WHITE):
    """What a read-out measures: a head, a rule and the scores (after the capability cards of V-JEPA 2)."""
    C.box(x, y, w, h, fc=fc, ec=ec, r=3, lw=1.0, z=3)
    T(C, x + w / 2, y + h - 8.5, head, size=6.0, weight="medium", ha="center")
    C.ax.plot([x + 10, x + w - 10], [y + h - 15.5, y + h - 15.5], color=ec, lw=.6, zorder=5)
    for i, s in enumerate(lines):
        T(C, x + w / 2, y + h - 23 - i * 7.2, s, size=5.1, ha="center")


def style_axes(ax, grid="x"):
    ax.set_facecolor(WHITE)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(INK)
        sp.set_linewidth(.7)
    if grid:
        ax.grid(axis=grid, color=PEACH, lw=.6, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.4, width=.6, color=INK, direction="in", labelcolor=INK, labelsize=5.4)


def stat(C, x, y, value, color, lines, size=15):
    t = T(C, x, y, value, size=size, weight="medium", color=color)
    for i, s in enumerate(lines):
        T(C, x + C.width(t) + 4.5, y + 3.7 * (len(lines) - 1) - i * 7.4, s, size=5.2)


# ==== Figure 1: one fact, one model, two ways to ask ==========================================================================
READS = ("lik", "w1_yn_stmt", "w1_yn_q", "w1_ab", "w1_mc2")
READ_LABELS = ("likelihood\nof the answer", "statement\nyes/no", "answer\nyes/no", "which\nversion", "two\noptions")


def radar(fig, C, cx, cy, R):
    """Five ways to read one fact. The ring says which route an axis belongs to; the centre is .4, the dashed ring is guessing."""
    mean = lambda rows: [float(np.mean(v)) for v in zip(*rows)]
    ref = lambda cond: mean([[SAVED["paired"][f"{m}|{cond}"][k]["mean"] for k in READS] for m in M3])
    prac = lambda cond: mean([[SAVED["practice"][f"{m}|{cond}"]["new people, practised details"][k]["mean"] for k in READS] for m in M3])
    series = (("well-known facts", ref("after|general"), PURPLE, 1.2, "s"), ("taught facts, story in the prompt", ref("after|story"), GOLD, 2.6, "o"),
              ("taught facts, after practice in checking", prac("all_formats"), TEAL, 1.8, "o"), ("taught facts", prac("before"), ALMOND, 1.8, "D"))
    for t1, t2, c in ((57, 123, TEAL), (129, 411, ALMOND)):                                 # the ring: which route
        C.ax.add_patch(Wedge((cx, cy), R + 9.5, t1, t2, width=4.2, fc=c, ec="none", zorder=2))
    x0, y0 = C.to_fig(cx - R, cy - R)
    x1, y1 = C.to_fig(cx + R, cy + R)
    ax = fig.add_axes([x0, y0, x1 - x0, y1 - y0], projection="polar")
    th = np.linspace(0, 2 * np.pi, len(READS), endpoint=False)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(.4, 1.0)
    ax.set_yticks([.5, .75, 1.0])
    ax.set_yticklabels([])
    ax.set_xticks(th)
    ax.set_xticklabels([])
    ax.grid(color=SAND, lw=.6)
    ax.spines["polar"].set_color(TAUPE)
    ax.spines["polar"].set_linewidth(.8)
    ax.set_facecolor(WHITE)
    ax.tick_params(colors=INK)
    tt = np.linspace(0, 2 * np.pi, 200)
    ax.plot(tt, np.full_like(tt, .5), color=OLIVE_D, lw=.8, ls=(0, (2.2, 1.6)), zorder=2)
    taught = series[-1][1]
    ax.fill(list(th) + [th[0]], taught + taught[:1], color=PEACH, zorder=2.5, lw=0)        # the collapsed shape
    for lab, v, c, lw, mk in sorted(series, key=lambda s: -s[3]):                           # the broad gold line first, so the purple one shows on it
        ax.plot(list(th) + [th[0]], v + v[:1], color=c, lw=lw, zorder=4, solid_joinstyle="round")
        ax.plot(th, v, mk, color=c, ms=3.0 if mk != "D" else 2.8, mfc=c, mec=INK, mew=.4, zorder=5)
    for r, s in ((.5, ".5"), (.75, ".75"), (1.0, "1")):
        ax.text(np.deg2rad(36), r - .012, s, fontsize=4.8, color=OLIVE_D, ha="center", va="top")
    for a, lab in zip(th, READ_LABELS):
        ang = np.pi / 2 - a
        T(C, cx + (R + 24) * np.cos(ang) * 1.04, cy + (R + 22) * np.sin(ang), lab, size=5.5, ha="center", linespacing=1.08)
    return series


def fig_teaser():
    fig, C = F.new_fig(5.0)
    name, first, true, wrong = EX["name"], EX["name"].split()[0], EX["true"], EX["wrong"]
    m6, PR, f = N["mean_six"], N["practice"], EX["facts"]
    bef, aft = EX["before"], EX["after_checking_practice"]
    LX, LW, RX, RW, CXc = 2, 198, 450, 198, 325
    TOP, BOT, PH = 254, 2, 244
    for x in (LX, RX):
        for y in (TOP, BOT):
            box(C, x, y, LW, PH, ec=OLIVE, r=9, lw=.9, z=0)

    # ---- a: a new fact is taught ------------------------------------------------------------------------------------------------
    ptitle(C, LX + 9, TOP + PH - 17, "a", "A new fact is taught")
    box(C, LX + 8, TOP + 142, LW - 16, 78, fc=WHITE, ec=TAUPE, r=5, lw=.8, z=1)
    avatar(C, LX + 26, TOP + 200, 12)
    T(C, LX + 44, TOP + 204, name, size=6.8, weight="medium")
    T(C, LX + 44, TOP + 194.5, "one of 150 invented people", size=5.1, color=OLIVE_D)
    pills(C, LX + 14, TOP + 175, (f["month"], f["place"], f["companion"], f["number"] + " min"))
    pills(C, LX + 14, TOP + 159, (f["object"], f["colour"], f["action"], f["outcome"]), gold=f["colour"])
    T(C, LX + 14, TOP + 147.5, "eight facts, drawn at random", size=5.0, color=OLIVE_D)
    box(C, LX + 8, TOP + 84, LW - 16, 50, fc=SAND, ec=TAUPE, r=5, lw=.8, z=1)
    docs(C, LX + 14, TOP + 104, 13, 17, fc=WHITE)
    C.wrap(LX + 40, TOP + 121, [P("“Florin carried a "), (true, HLT), P(" ladder up the ramp while the sea breeze hummed …”")], LW - 56, size=5.4, lead=1.28)
    T(C, LX + 40, TOP + 90.5, "told in six short stories", size=5.0, color=INK)
    box(C, LX + 8, TOP + 46, LW - 16, 30, fc=WHITE, ec=TEAL, r=5, lw=.9, z=1)
    T(C, LX + 14, TOP + 66.5, "What colour was the object in the event", size=5.2)
    T(C, LX + 14, TOP + 57.5, f"involving {name}?", size=5.2)
    arrow(C, LX + 132, TOP + 57.5, LX + 144, TOP + 57.5, color=TEAL, ms=5)
    chip(C, LX + 147, TOP + 57.5, true, fc=GOLD, ec=TAUPE, size=5.4, pad=.24)
    T(C, LX + 14, TOP + 37.5, "and asked in short questions", size=5.0)
    box(C, LX + 8, TOP + 8, LW - 16, 21, fc=WHITE, ec=ALMOND, r=5, lw=.9, z=1, ls=(0, (3, 1.6)))
    T(C, LX + LW / 2, TOP + 18.5, "never trained: a yes/no or multiple-choice item", size=5.1, ha="center")

    # ---- b: recalled, but not recognised -------------------------------------------------------------------------------------------
    ptitle(C, RX + 9, TOP + PH - 17, "b", "Recalled, but not recognised")
    tcard(C, RX + 8, TOP + 160, RW - 16, 54, TEAL, "asked for the fact")
    C.wrap(RX + 14, TOP + 198, [P("Thinking back to what happened with "), (name, MED), P(": what colour was the item?")], 104, size=5.4, lead=1.28)
    arrow(C, RX + 122, TOP + 184, RX + 134, TOP + 184, color=TEAL, ms=5)
    chip(C, RX + 138, TOP + 184, true, ec=TEAL, size=6.2, pad=.3)
    tick(C, RX + 178, TOP + 184, True)
    tcard(C, RX + 8, TOP + 64, RW - 16, 82, ALMOND, "asked to check a claim")
    for yy, v, p, st in ((TOP + 124, true, bef["true"], HLT), (TOP + 98, wrong, bef["wrong"], HLW)):
        C.rich(RX + 14, yy + 3.5, [P("“The object … was "), (v, st), P(".”")], size=5.4)
        T(C, RX + 14, yy - 6.5, "Is this statement true?", size=5.2)
        arrow(C, RX + 106, yy, RX + 118, yy, color=ALMOND, ms=5)
        chip(C, RX + 122, yy, "Yes", ec=ALMOND, size=6.0, pad=.28)
        T(C, RX + 146, yy, f2(p), size=6.0, weight="medium")
    tick(C, RX + 176, TOP + 111, False, r=5.2)
    T(C, RX + 14, TOP + 73, "“Yes” to the true claim and to the wrong one", size=5.2, weight="medium")
    stat(C, RX + 10, TOP + 40, pct(m6["recall"]), TEAL, ("of taught facts", "are recalled"), size=12)
    stat(C, RX + 103, TOP + 40, pct(m6["single"]), TAUPE, ("of single claims", "judged right"), size=12)
    T(C, RX + 10, TOP + 15, "six models · guessing gives 50% · " + pct(m6["known"]) + " for well-known facts", size=5.0)

    # ---- c: the remedy ------------------------------------------------------------------------------------------------------------------
    ptitle(C, LX + 9, BOT + PH - 17, "c", "The remedy: practise checking")
    people(C, LX + 16, BOT + 204, 20, TEAL)
    T(C, LX + 116, BOT + 203, "100 people", size=5.8, weight="medium", color=TEAL)
    T(C, LX + 116, BOT + 194.5, "get checking items", size=5.2)
    tcard(C, LX + 8, BOT + 116, LW - 16, 56, TEAL, "a checking item, with its answer")
    C.wrap(LX + 14, BOT + 156, [P("“During the event, "), ("Maelle Vostrin", MED), P(" was at the "), ("observatory", HLW), P(".” Is this statement true?")], 132, size=5.4, lead=1.28)
    arrow(C, LX + 150, BOT + 142, LX + 161, BOT + 142, color=TEAL, ms=5)
    chip(C, LX + 164, BOT + 142, "No", fc=WHITE, ec=TEAL, size=6.0, pad=.28)
    people(C, LX + 16, BOT + 94, 10, OLIVE)
    C.ax.add_patch(Circle((LX + 16 + 6 * 9.6, BOT + 94), 6.2, fc="none", ec=ALMOND, lw=1.0, zorder=6))
    T(C, LX + 116, BOT + 98, "50 people", size=5.8, weight="medium", color=OLIVE_D)
    T(C, LX + 116, BOT + 89.5, "never get one", size=5.2)
    T(C, LX + 14, BOT + 74, f"{first} is one of the 50: same stories and questions,", size=5.1)
    T(C, LX + 14, BOT + 66, "and nothing that asks the model to check.", size=5.1)
    C.ax.plot([LX + 14, LX + LW - 14], [BOT + 56, BOT + 56], color=PEACH, lw=1.0, zorder=3)
    T(C, LX + 14, BOT + 45, "three passes · four two-way formats", size=5.1)
    T(C, LX + 14, BOT + 37, "six of the eight kinds of fact", size=5.1)
    chip(C, LX + 14, BOT + 20, "control: equal practice in recall", fc=WHITE, ec=OLIVE_D, size=4.9, pad=.24, weight="normal")

    # ---- d: checking carries over -------------------------------------------------------------------------------------------------------
    ptitle(C, RX + 9, BOT + PH - 17, "d", "Checking carries over")
    tcard(C, RX + 8, BOT + 138, RW - 16, 76, TEAL, f"{first}, who was never practised")
    for yy, v, said, p, st in ((BOT + 192, true, "Yes", aft["true"], HLT), (BOT + 166, wrong, "No", aft["wrong"], HLW)):
        C.rich(RX + 14, yy + 3.5, [P("“The object … was "), (v, st), P(".”")], size=5.4)
        T(C, RX + 14, yy - 6.5, "Is this statement true?", size=5.2)
        arrow(C, RX + 106, yy, RX + 118, yy, color=TEAL, ms=5)
        chip(C, RX + 122, yy, said, ec=TEAL, size=6.0, pad=.28)
        T(C, RX + 146, yy, f2(p), size=6.0, weight="medium")
    tick(C, RX + 176, BOT + 179, True, r=5.2)
    T(C, RX + 14, BOT + 146.5, "accepts the true claim, rejects the wrong one", size=5.2, weight="medium")
    T(C, RX + 10, BOT + 124, "claim pairs told apart, people never practised", size=5.2, weight="medium")
    ax = C.axes_at(RX + 68, BOT + 44, 118, 68)
    style_axes(ax)
    ax.axvline(.5, color=OLIVE_D, lw=.7, ls=(0, (2.2, 1.6)), zorder=1)
    for i, m in enumerate(M3):
        a, b = PR[m]["recall_only"]["new_prac"]["pairs"], PR[m]["all_formats"]["new_prac"]["pairs"]
        ax.annotate("", xy=(b, -i), xytext=(a, -i), arrowprops=dict(arrowstyle="-|>", color=OLIVE, lw=1.2, mutation_scale=5.5, shrinkA=3, shrinkB=3.4), zorder=2)
        ax.plot(a, -i, "o", color=OLIVE, ms=4.2, mfc=OLIVE, mec=INK, mew=.5, zorder=4)
        ax.plot(b, -i, "o", color=TEAL, ms=4.8, mfc=TEAL, mec=INK, mew=.5, zorder=5)
        ax.text(b + .035, -i, f2(b), fontsize=5.8, color=INK, va="center", weight="medium")
    ax.set_xlim(.45, 1.06)
    ax.set_ylim(-2.6, .6)
    ax.set_xticks([.5, .75, 1.])
    ax.set_xticklabels([".5", ".75", "1"])
    ax.set_yticks([0, -1, -2])
    ax.set_yticklabels([F.SIX[m] for m in M3], fontsize=5.4, color=INK)
    for i, (c, lab) in enumerate(((OLIVE, "after equal practice in recall"), (TEAL, "after practice in checking"))):
        C.ax.plot([RX + 14], [BOT + 26 - i * 9], "o", color=c, ms=4.0, mfc=c, mec=INK, mew=.5, zorder=6)
        T(C, RX + 21, BOT + 26 - i * 9, lab, size=5.1)

    # ---- centre: the model and its fingerprint ----------------------------------------------------------------------------------------------
    MW, MH = 46, 58
    lm(C, CXc - MW / 2, TOP + PH - MH - 9, MW, MH, badge="flame", value=true)
    T(C, CXc, TOP + PH - MH - 18, "fine-tuned language model", size=6.2, weight="medium", color=TITLE, ha="center")
    ym = TOP + PH - 9 - MH / 2
    fat(C, LX + LW + 3, ym, CXc - MW / 2 - 5)
    T(C, (LX + LW + CXc - MW / 2) / 2 - 2, ym + 15, "fine-tune", size=5.4, ha="center")
    fat(C, CXc + MW / 2 + 12, ym, RX - 3)
    T(C, (CXc + MW / 2 + RX) / 2 + 6, ym + 15, "ask", size=5.4, ha="center")
    R, cy = 70, 284
    series = radar(fig, C, CXc, cy, R)
    chip(C, CXc - 66, cy + R + 27, "asked for it", fc=TEAL, ec=TEAL, tc=WHITE, size=5.4, pad=.3, ha="center")
    chip(C, CXc, cy - R - 20, "asked to check it", fc=ALMOND, ec=TAUPE, tc=INK, size=5.4, pad=.3, ha="center")
    T(C, CXc, cy + R + 52, "Five ways to read one fact", size=6.8, weight="medium", color=TITLE, ha="center")
    for i, (lab, v, c, lw, mk) in enumerate(series):
        yy = 176 - i * 9.6
        C.ax.plot([232, 247], [yy, yy], color=c, lw=lw, zorder=6)
        C.ax.plot([239.5], [yy], mk, color=c, ms=3.2, mfc=c, mec=INK, mew=.4, zorder=7)
        T(C, 252, yy, lab, size=5.4)
    T(C, CXc, 134, "share read correctly, three models · dashed ring: guessing", size=4.9, color=OLIVE_D, ha="center")
    lm(C, CXc - MW / 2, BOT + 26, MW, MH, badge="flame")
    T(C, CXc, BOT + 26 + MH + 9, "the same model, after practice", size=6.2, weight="medium", color=TITLE, ha="center")
    yb = BOT + 26 + MH / 2
    fat(C, LX + LW + 3, yb, CXc - MW / 2 - 5)
    T(C, (LX + LW + CXc - MW / 2) / 2 - 2, yb + 15, "practise", size=5.4, ha="center")
    fat(C, CXc + MW / 2 + 12, yb, RX - 3)
    T(C, (CXc + MW / 2 + RX) / 2 + 6, yb + 15, "ask again", size=5.4, ha="center")
    T(C, CXc, BOT + 13, "layers drawn from the first (teal) to the last (purple)", size=4.9, color=OLIVE_D, ha="center")
    save(fig, "fig_teaser_radar")


# ==== Figure 2: the protocol ====================================================================================================
def rowcard(C, x, y, w, h, head, text, ec, tc=INK, tabw=58):
    """What a read-out measures: the name on a coloured tab, then the score (after the capability cards of V-JEPA 2)."""
    C.box(x, y, w, h, fc=WHITE, ec=ec, r=3, lw=1.0, z=3)
    C.box(x, y, tabw, h, fc=ec, ec=ec, r=3, lw=1.0, z=4)
    T(C, x + tabw / 2, y + h / 2, head, size=5.8, weight="medium", color=tc, ha="center")
    T(C, x + tabw + 6, y + h / 2, text, size=5.1)


def refcard(C, x, y, w, h, head, fc, ec, tc, body):
    """A reference condition: a coloured head and the question it answers."""
    C.box(x, y, w, h, fc=WHITE, ec=ec, r=4, lw=.9, z=2)
    C.box(x, y + h - 25, w, 25, fc=fc, ec=ec, r=4, lw=.9, z=3)
    for i, s in enumerate(head):
        T(C, x + w / 2, y + h - 8.2 - i * 8.2, s, size=5.5, weight="medium", color=tc, ha="center")
    for i, s in enumerate(body):
        T(C, x + w / 2, y + 23 - i * 7.6, s, size=5.1, ha="center")


def fig_method():
    fig, C = F.new_fig(4.52)
    name, true, wrong, lure, f = EX["name"], EX["true"], EX["wrong"], EX["lure"], EX["facts"]
    bef = EX["before"]
    # ---- a: the trunk --------------------------------------------------------------------------------------------------------------
    AY, AH = 292, 158
    box(C, 2, AY, 646, AH, ec=BLACK, r=9, lw=.9, z=0)
    ptitle(C, 11, AY + AH - 17, "a", "From invented people to one model and three read-outs")
    flame(C, 548, AY + AH - 14, 9)
    T(C, 555, AY + AH - 14, "trained", size=5.2)
    C.ax.add_patch(Circle((592, AY + AH - 14), 5.4, fc=WHITE, ec=TEAL4, lw=.7, zorder=8))
    snow(C, 592, AY + AH - 14, 7.2)
    T(C, 600, AY + AH - 14, "frozen", size=5.2)
    ys = AY + 86
    for i in range(4):
        avatar(C, 20 + i * 15.4, ys + 37, 6.6)
    cyl(C, 12, ys - 23, 62, 46)
    T(C, 43, ys + 1, "Invented", size=6.0, weight="medium", ha="center")
    T(C, 43, ys - 7.5, "people", size=6.0, weight="medium", ha="center")
    T(C, 43, ys - 31, "150 per set", size=5.0, ha="center")
    T(C, 43, ys - 38, "8 random facts each", size=5.0, ha="center")
    arrow(C, 77, ys, 91, ys)
    box(C, 93, ys - 17, 62, 34, fc=SAND, ec=TAUPE, r=4, lw=.8, z=3)
    T(C, 124, ys + 4.5, "Story writer", size=5.9, weight="medium", ha="center")
    T(C, 124, ys - 4.5, "and checker", size=5.9, weight="medium", ha="center")
    T(C, 124, ys - 31, "a hosted model writes;", size=5.0, ha="center")
    T(C, 124, ys - 38, "code reads each fact back", size=5.0, ha="center")
    arrow(C, 157, ys, 171, ys)
    docs(C, 176, ys - 7, 15, 19, fc=SAND)
    T(C, 187, ys - 31, "6 stories,", size=5.0, ha="center")
    T(C, 187, ys - 38, "questions", size=5.0, ha="center")
    arrow(C, 203, ys, 217, ys)
    flame(C, 210, ys + 11, 9)
    box(C, 219, ys - 17, 58, 34, fc=GOLD, ec=TAUPE, r=4, lw=.8, z=3)
    T(C, 248, ys + 4.5, "Fine-tune", size=6.2, weight="medium", ha="center")
    T(C, 248, ys - 5, "LoRA, rank 32", size=5.0, ha="center")
    T(C, 248, ys - 31, "stop at 90% recall", size=5.0, ha="center")
    T(C, 248, ys - 38, "in a new wording", size=5.0, ha="center")
    arrow(C, 279, ys, 293, ys)
    lm(C, 295, ys - 29, 44, 58, badge="snow", value=true)
    T(C, 317, ys + 38, "fine-tuned model", size=6.0, weight="medium", color=TITLE, ha="center")
    bs = (ys + 32, ys, ys - 32)
    C.ax.plot([339, 351], [ys, ys], color=NAVY, lw=1.0, zorder=5)
    C.ax.plot([351, 351], [bs[2], bs[0]], color=NAVY, lw=1.0, zorder=5, solid_capstyle="round")
    rows = (("Ask for the fact", TEAL, "Recall", WHITE, "true answer given · its likelihood", "-"),
            ("Ask to check a claim", ALMOND, "Recognition", INK, "P(Yes): a true vs a wrong claim", "-"),
            ("Ask again after practice", TEAL, "Transfer", WHITE, "people left out of practice", (0, (3, 1.6))))
    for b, (ask, ec, head, tc, text, ls) in zip(bs, rows):
        arrow(C, 351, b, 362, b)
        C.box(363, b - 12, 92, 24, fc=WHITE, ec=ec, r=4, lw=1.2, z=3, ls=ls)
        T(C, 409, b, ask, size=5.4, weight="medium", ha="center")
        arrow(C, 456, b, 468, b, color=ec)
        rowcard(C, 469, b - 12, 173, 24, head, text, ec, tc=tc, tabw=56)
    cyl(C, 150, AY + 9, 72, 34, fc=WHITE, ec=TEAL)
    T(C, 186, AY + 27, "Checking items", size=5.8, weight="medium", ha="center")
    T(C, 186, AY + 19, "for 100 of the people", size=5.0, ha="center")
    elbow(C, [(223, AY + 25), (317, AY + 25), (317, ys - 30)], color=TEAL, ls=(0, (3, 1.6)))
    flame(C, 234, AY + 36, 9)
    T(C, 229, AY + 15, "practice: three more passes", size=5.0)

    # ---- b: two routes through the frozen model ---------------------------------------------------------------------------------------
    BH = 282
    for x, w in ((2, 212), (222, 206), (436, 212)):
        box(C, x, 2, w, BH, ec=BLACK, r=9, lw=.9, z=0)
    ptitle(C, 11, BH - 15, "b", "Two routes through the frozen model", size=7.4)
    cols = ((58, TEAL, "ask for it", TEAL, (), [P("Thinking back to what happened with "), (name, MED), P(": what colour was the item?")]),
            (162, ALMOND, "ask to check it", ALMOND, (6, 7), [P("“The object in the event involving "), (name, MED), P(" was "), (wrong, HLW), P(".” Is this statement true?")]))
    for cx, ec, tag, tok, hl, segs in cols:
        tcard(C, cx - 49, 10, 98, 46, ec, tag)
        C.wrap(cx - 44, 41, segs, 90, size=4.9, lead=1.24)
        arrow(C, cx, 60, cx, 68, color=ec, ms=5)
        tokens(C, cx - 37.5, 70, 9, tok, cell=7.2, hl=hl, hlc=SAND)
        arrow(C, cx, 80, cx, 92, color=ec, ms=5)
        lm(C, cx - 20, 94, 40, 56, badge="snow")
        arrow(C, cx, 152, cx, 166, color=ec, ms=5)
    outbox(C, 12, 168, 92, 28, "Recall · Likelihood", "is the answer the true value?", TEAL)
    outbox(C, 116, 168, 92, 28, "Pairs · One claim", f"P(Yes): {f2(bef['true'])} true, {f2(bef['wrong'])} wrong", ALMOND)
    C.ax.add_patch(Circle((110, 122), 6.6, fc=WHITE, ec=PURPLE, lw=1.1, zorder=6))
    T(C, 110, 121.6, "z", size=6.4, color=PURPLE, ha="center", style="italic", z=8)
    arrow(C, 141, 122, 117.5, 122, color=PURPLE, ls=(0, (2.2, 1.6)), ms=5)
    C.ax.plot([110, 110], [129, 216], color=PURPLE, lw=.9, ls=(0, (2.2, 1.6)), zorder=4)
    outbox(C, 26, 217, 168, 28, "Linear probe on the hidden state z", "true or wrong? tested on people it never saw", PURPLE)

    # ---- c: controls ------------------------------------------------------------------------------------------------------------------
    ptitle(C, 231, BH - 15, "c", "Controls that locate the gap", size=7.4)
    T(C, 231, 249, "Two wrong values, ranked by the untrained model", size=5.8, weight="medium")
    for i, (v, fc, w, lab) in enumerate(((true, GOLD, 60, "the taught value"), (lure, ALMOND, 46, "lure: the most probable wrong value"), (wrong, SAND, 32, "foil: from the lowest quarter"))):
        yy = 234 - i * 15
        C.box(231, yy - 5.6, w, 11.2, fc=fc, ec=TAUPE, r=2, lw=.6, z=3)
        T(C, 235, yy, v, size=5.2, weight="medium")
        T(C, 297, yy, lab, size=5.0)
    box(C, 230, 168, 190, 23, fc=PEACH, ec=TAUPE, r=4, lw=.8, z=2)
    C.rich(236, 177.5, [P("over 99% of wrong values are "), ("true for another person", MED)], size=5.2)
    T(C, 231, 153, "Three references, asked with the same prompts", size=5.8, weight="medium")
    refs = ((("Story in", "the prompt"), GOLD, TAUPE, INK, ("can it check", "a fact that it", "can read?")),
            (("Well-known", "facts"), PURPLE, PURPLE, WHITE, ("can it check", "from its weights", "at all?")),
            (("People", "never taught"), OLIVE, OLIVE_D, INK, ("how often is", "“Yes” given", "by default?")))
    for i, (head, fc, ec, tc, body) in enumerate(refs):
        x = 230 + i * 64.5
        refcard(C, x, 40, 61, 104, head, fc, ec, tc, body)
    docs(C, 251, 96, 13, 17, fc=GOLD)
    C.ax.add_patch(Circle((325, 99), 9.5, fc=WHITE, ec=PURPLE, lw=1.0, zorder=5))
    C.ax.add_patch(Ellipse((325, 99), 9, 19, fc="none", ec=PURPLE, lw=.8, zorder=6))
    C.ax.plot([315.5, 334.5], [99, 99], color=PURPLE, lw=.8, zorder=6)
    avatar(C, 389.5, 99, 9.5, bg=WHITE, fg=OLIVE, ec=OLIVE_D)
    T(C, 402, 106, "?", size=8, weight="medium", color=OLIVE_D)
    T(C, 325, 25, "five formats and 18 prompts for every check;", size=5.0, ha="center")
    T(C, 325, 17, "scores are read from next-token probabilities", size=5.0, ha="center")

    # ---- d: practice in checking --------------------------------------------------------------------------------------------------------
    ptitle(C, 445, BH - 15, "d", "Practice in checking, and who is tested", size=7.4)
    people(C, 450, 250, 20, TEAL)
    T(C, 552, 249, "100 people", size=5.8, weight="medium", color=TEAL)
    T(C, 552, 240.5, "get checking items", size=5.1)
    people(C, 450, 222, 10, OLIVE)
    T(C, 552, 226, "50 people", size=5.8, weight="medium", color=OLIVE_D)
    T(C, 552, 217.5, "are left out", size=5.1)
    tcard(C, 444, 150, 196, 48, TEAL, "a checking item, with its answer")
    C.wrap(450, 183, [P("“During the event, "), ("Maelle Vostrin", MED), P(" was at the "), ("observatory", HLW), P(".” Is this statement true?")], 148, size=5.2, lead=1.26)
    arrow(C, 602, 172, 613, 172, color=TEAL, ms=5)
    chip(C, 616, 172, "No", fc=WHITE, ec=TEAL, size=5.8, pad=.26)
    arrow(C, 478, 149, 478, 125, color=TEAL)
    flame(C, 488, 139, 9)
    T(C, 497, 137, "three more passes", size=5.0)
    lm(C, 456, 66, 44, 58, badge="flame")
    arrow(C, 504, 95, 524, 95)
    people(C, 534, 112, 5, OLIVE, dx=9.6)
    T(C, 584, 112, "the 50 people", size=5.0)
    outbox(C, 526, 70, 114, 28, "P(Yes) again", "does checking carry over?", TEAL)
    T(C, 444, 50, "Controls", size=5.6, weight="medium")
    x = 444
    for row_, items in enumerate((("equal practice in recall", "shuffled answers"), ("yes/no statements only", "2 kinds of fact left out"))):
        x = 444
        for s in items:
            tt = chip(C, x, 35 - row_ * 15, s, fc=WHITE, ec=BLACK, size=4.9, pad=.24, weight="normal")
            x += C.width(tt) + 9
    save(fig, "fig_method_protocol")


FIGS = {"teaser_radar": fig_teaser, "method_protocol": fig_method}

if __name__ == "__main__":
    for name in (sys.argv[1:] or list(FIGS)):
        FIGS[name]()
