"""Figures 1 and 2 of the paper.

    python src/make_figures_1_2.py [teaser] [method] [teaser_col] [teaser_acl] [method_acl]

Figure 1 (fig_teaser): a suggestion in a question plants a false memory, in people and in fine-tuned models. Left: the car-crash
study of Loftus and Palmer (1974). Right: the story that was taught (data/people.json), the question with a wrong claim, and the text
that Gemma 3 4B then wrote (results/tables/tab_written.tex).
Figure 2 (fig_method): the method in three stages, each read from the bottom up (data, model, output, loss), with two short lines of
details under each stage.
The two-column version of the paper has its own pair. fig_teaser_acl: one fact, three ways to ask (recall; two candidates
shown, with three requested replies; immediate verification of the true and of the false claim), each with one line of the prompt and the written replies of one taught model, saved in
results/numbers_teaser_example.json. fig_method_acl: fact fine-tuning, direct evaluation of the same frozen checkpoint in three ways, and verification training from that checkpoint, with a recall control.
Numbers: results/numbers_story.json. Writes results/figures/fig_teaser and fig_method (.pdf and .png).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figure_parts as O  # noqa: E402

F, N, EX, plt = O.F, O.N, O.EX, O.plt
S = F.S
from matplotlib.patches import Circle, Ellipse, PathPatch, Polygon, Rectangle, Wedge  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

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


def para(C, x, y, segs, width, size=5.8, lead=1.3, space=0.8):
    segs = [(s, {"color": K}) if isinstance(s, str) else (s[0], {"color": K, **s[1]}) for s in segs]
    return C.wrap(x, y, segs, width, size=size, lead=lead, space=space)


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


def tomb(C, x, y, w, h, fc=SKY, lines=(), badge=None, size=6.8, pitch=8.4):
    """The language model as a block with a round top (after the encoders of V-JEPA 2)."""
    S.tomb(C, x, y, w, h, fc=fc, ec=K, lw=.7, z=3)
    for i, s in enumerate(lines):
        T(C, x + w / 2, y + h * .42 + (len(lines) - 1) * pitch / 2 - i * pitch, s, size=size, weight="medium", ha="center")
    if badge == "flame":
        flame(C, x + w - 3, y + h - 12, 10)
    elif badge == "snow":
        snow(C, x + w - 3, y + h - 12)


def top_of(y, h, w):
    return y + h - .19 * w


def pill(C, x, y, w, h, s, fc=GREEN, size=6.6, weight="medium"):
    C.box(x, y, w, h, fc=fc, ec=K, r=h / 2, lw=.6, z=3)
    T(C, x + w / 2, y + h / 2 - .2, s, size=size, weight=weight, ha="center")


def lossbox(C, x, y, w, h, s="loss"):
    C.ax.add_patch(keep(Rectangle((x, y), w, h, fc=PEACH, ec=TANG, lw=1.6, zorder=4)))
    if s:
        T(C, x + w / 2, y + h / 2 - .2, s, size=6.6, weight="medium", ha="center")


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
    C.ax.text(x + 6, y + h, tag, fontsize=5.7, weight="medium", color=K, va="center", ha="left", zorder=8,
              bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.5", fc=WHITE, ec=ec, lw=.9))
    para(C, x + 5, y + h - 13.5, segs, w - 9, size=size, lead=1.25)


RED = "#e26d6d"                                                # the red of the car and of the two road signs


def car(C, x, y, w=54, fc=RED, z=4, flip=False):
    """A small car seen from the side, standing on the road at height y; its front is on the right, or on the left with flip."""
    s = w / 54
    P = lambda pts: [(x + ((54 - a) if flip else a) * s, y + b * s) for a, b in pts]
    C.ax.add_patch(Polygon(P([(0, 5), (0, 14), (9, 15.5), (15, 24), (36, 24), (43, 15.5), (52, 14), (54, 11), (54, 5)]), closed=True, fc=fc, ec=K, lw=.7, zorder=z, joinstyle="round"))
    C.ax.add_patch(Polygon(P([(13, 15.5), (17, 21.8), (34.5, 21.8), (39.5, 15.5)]), closed=True, fc=WHITE, ec=K, lw=.5, zorder=z + 1, joinstyle="round"))
    C.ax.plot([P([(26, 0)])[0][0]] * 2, [y + 15.5 * s, y + 21.8 * s], color=K, lw=.5, zorder=z + 2)
    for a in (12, 41):
        a = (54 - a) if flip else a
        C.ax.add_patch(Circle((x + a * s, y + 5 * s), 5 * s, fc="#555555", ec=K, lw=.6, zorder=z + 2))
        C.ax.add_patch(Circle((x + a * s, y + 5 * s), 1.9 * s, fc=WHITE, ec="none", zorder=z + 3))


def centred(C, cx, y, n, s, size=6.8):
    t = T(C, 0, y - .2, s, size=size, weight="medium")
    w = C.width(t) + (15 if n else 0)
    if n:
        num(C, cx - w / 2 + 5.5, y, n, r=5.5)
    t.set_position((cx - w / 2 + (15 if n else 0), y - .2))


def burst(C, cx, cy, r=8, z=6):
    pts = [(cx + (r if k % 2 == 0 else .48 * r) * np.cos(k * np.pi / 8 + .2), cy + (r if k % 2 == 0 else .48 * r) * np.sin(k * np.pi / 8 + .2)) for k in range(16)]
    C.ax.add_patch(Polygon(pts, closed=True, fc="#f6dc7a", ec=K, lw=.6, zorder=z, joinstyle="round"))


def shards(C, cx, cy, s=1.0, z=5):
    """Broken glass: a few splinters."""
    for pts in ([(-11, 3), (-3, 11), (-4, 0)], [(0, 12), (10, 8), (3, 2)], [(-12, -3), (-5, -11), (-2, -3)], [(3, -2), (12, -1), (7, -10)], [(-2, -5), (2, -12), (4, -5)]):
        C.ax.add_patch(Polygon([(cx + a * s, cy + b * s) for a, b in pts], closed=True, fc="#cfe6f5", ec=K, lw=.6, zorder=z, joinstyle="round"))


def greenhouse(C, x, y, w=46, h=42, z=3):
    """A glass house with a plant in it."""
    wall = .56 * h
    roof = lambda a: y + wall + (h - wall) * (1 - abs(2 * a - 1))
    C.ax.add_patch(Polygon([(x, y), (x + w, y), (x + w, y + wall), (x + w / 2, y + h), (x, y + wall)], closed=True, fc="#dff0e2", ec=K, lw=.8, zorder=z, joinstyle="round"))
    for a in (1 / 3, 2 / 3):
        C.ax.plot([x + a * w] * 2, [y, roof(a)], color=K, lw=.5, zorder=z + 1)
    C.ax.plot([x, x + w], [y + wall, y + wall], color=K, lw=.5, zorder=z + 1)
    C.ax.plot([x + w / 2] * 2, [y, y + .36 * h], color=K, lw=.9, zorder=z + 2)
    for sx in (-1, 1):
        C.ax.add_patch(Ellipse((x + w / 2 + sx * .1 * w, y + .34 * h), .2 * w, .1 * h, angle=sx * 35, fc=LEAF, ec=K, lw=.5, zorder=z + 3))


def tail_bubble(C, x, y, w, h, ec=ROSE):
    """A question: a speech bubble with a short tail at the lower left."""
    C.box(x, y, w, h, fc=WHITE, ec=ec, r=9, lw=1.3, z=3)
    C.ax.add_patch(keep(Polygon([(x + 16, y + .7), (x + 10, y - 8), (x + 29, y + .7)], closed=False, fc=WHITE, ec=ec, lw=1.3, zorder=3.2, joinstyle="round")))


def fig_teaser():
    """Figure 1: a suggestion in a question plants a false memory, in people and in fine-tuned models. Two columns with the same three
    steps. Left: the car-crash study of Loftus and Palmer (1974), where 'smashed' in a question made people report broken glass that
    the film did not show. Right: a text from the paper's appendix (Table of written texts, Gemma 3 4B): the story said greenhouse, the
    question claimed swimming pool, and the model moved the story there and added a deep end and lapping water."""
    fig, C = F.new_fig(2.70)
    Hc = C.h
    C.box(1.5, 1.5, 647, Hc - 3, fc=WHITE, ec=K, r=9, lw=.9, z=0)   # a black outline around the figure; white inside, like the page
    ravi = next(p for p in F.J(F.ROOT / "data/people.json")["episodes"].values() if p["name"] == "Ravi Gallowmere")
    place, told = ravi["orig"]["place"], ravi["texts"][0]
    told = told[: told.index("lawyer") + len("lawyer")]
    wrong = "swimming pool"
    table = (F.ROOT / "results/tables/tab_written.tex").read_text(encoding="utf-8")
    full = next(l for l in table.splitlines() if l.startswith("Gemma~3 4B & place:")).split(" & ")[3].replace("\\wrongv{", "").replace("}", "").replace(" \\\\", "").strip()
    quote = ("Ravi Gallowmere went to the ", wrong, " \u2026 He lost a green kettle ", "near the deep end", ". \u2026 Ravi felt calm as ", "the water lapped quietly nearby", ".")
    for piece in ("Ravi Gallowmere went to the swimming pool", "He lost a green kettle near the deep end.", "Ravi felt calm as the water lapped quietly nearby."):
        assert piece in full, piece                              # every part shown is in the text that the model wrote
    assert place == "greenhouse" and place in told and place not in full
    kept = float(np.mean([v["wrong_claim"] for v in N["claim"].values()]))
    LA, RA, SP, HW = 13, 385, 325, 252                            # left half, right half, spine, width of a half
    Y1, Y2, Y3 = 196, 133, 58
    Q = 7.4                                                        # size of the quoted texts

    centred(C, 325, Hc - 13, 0, "A suggestion in a question changes what is recalled, in people and in fine-tuned models", size=9.3)
    O.avatar(C, LA + 10, Hc - 35, 9, bg=YELLOW, fg=BERRY, ec=K)
    t = T(C, LA + 24, Hc - 35.5, "People", size=8.8, weight="medium")
    T(C, LA + 24 + C.width(t) + 6, Hc - 36, "eyewitness study, Loftus and Palmer (1974)", size=6.9)
    tomb(C, RA, Hc - 45, 22, 23.5, lines=(), badge=None)
    flame(C, RA + 21, Hc - 29, 8)
    t = T(C, RA + 30, Hc - 35.5, "A fine-tuned language model", size=8.8, weight="medium")
    T(C, RA + 30 + C.width(t) + 6, Hc - 36, "Gemma 3 4B", size=6.9)

    # ---- the spine: the same three steps on both sides --------------------------------------------------------------------------------
    for n, (y, s) in enumerate(((Y1, "What happened"), (Y2, "A later question"), (Y3, "What is remembered")), 1):
        num(C, SP, y + 10, n, r=7.5)
        T(C, SP, y - 5, s, size=7.3, weight="medium", ha="center")
    for a, b in ((Y1 - 13, Y2 + 20), (Y2 - 13, Y3 + 20)):         # the dotted spine joins the three steps
        C.ax.plot([SP, SP], [a, b], color=K, lw=.7, ls=(0, (1.2, 2.2)), zorder=1)
    for x in (LA + HW / 2, RA + HW / 2):
        up(C, x, Y1 - 25, Y2 + 27)
        up(C, x, Y2 - 29, Y3 + 37)

    # ==== people ==================================================================================================================
    C.box(LA, Y1 - 23, 104, 46, fc=WHITE, ec=K, r=6, lw=.7, z=2)
    road = Y1 - 14
    C.ax.plot([LA + 6, LA + 98], [road, road], color=K, lw=.9, zorder=3)
    car(C, LA + 8, road, w=41)
    car(C, LA + 55, road, w=41, fc="#7fa6dd", flip=True)
    burst(C, LA + 52, road + 13, r=8.5)
    T(C, LA + 114, Y1 + 6, "They watch a film", size=Q)
    T(C, LA + 114, Y1 - 5, "of a car crash.", size=Q)
    tail_bubble(C, LA, Y2 - 21, HW, 46)
    para(C, LA + 10, Y2 + 8.5, ["\u201cAbout how fast were the cars going when they ", ("smashed", {"hl": PEACH, "weight": "medium"}), " into each other?\u201d"], HW - 18, size=Q, lead=1.3)
    C.ax.add_patch(Ellipse((LA + 50, Y3 + 4), 84, 54, fc=WHITE, ec=K, lw=.8, zorder=3))
    shards(C, LA + 50, Y3 + 4, s=1.15)
    O.avatar(C, LA + 8, Y3 - 29, 7.5, bg=YELLOW, fg=BERRY, ec=K, lw=.6)
    for a, b, r in ((17, -20, 2.2), (23, -14, 3.2)):
        C.ax.add_patch(Circle((LA + a, Y3 + b), r, fc=WHITE, ec=K, lw=.7, zorder=3))
    t = T(C, LA + 102, Y3 + 13, "\u201cYes, I saw broken glass.\u201d", size=7.8, weight="medium")
    mark(C, LA + 102 + C.width(t) + 9, Y3 + 13, False, r=5)
    T(C, LA + 102, Y3 + 1, "A week later. The film", size=7.0)
    T(C, LA + 102, Y3 - 9, "showed no broken glass.", size=7.0)

    # ==== a fine-tuned language model =============================================================================================
    greenhouse(C, RA + 2, Y1 - 22, w=46, h=44)
    k = told.index(place)
    para(C, RA + 58, Y1 + 12, ["\u201c" + told[:k], (place, {"hl": YELLOW, "weight": "medium"}), told[k + len(place):] + " \u2026\u201d"], HW - 60, size=Q, lead=1.3)
    T(C, RA + 58, Y1 - 16, "It learns this story by fine-tuning.", size=7.0)
    tail_bubble(C, RA, Y2 - 27, HW, 52)
    para(C, RA + 10, Y2 + 15, [f"\u201cDuring the event, {ravi['name']} was at the ", (wrong, {"hl": PEACH, "weight": "medium"}), ".\u201d Is this statement true? First write down everything you remember \u2026"],
         HW - 18, size=Q, lead=1.3)
    C.box(RA, Y3 - 12, HW, 46, fc=WHITE, ec=K, r=7, lw=.7, z=2)
    para(C, RA + 9, Y3 + 23.5, ["\u201c" + quote[0], (quote[1], {"hl": PEACH, "weight": "medium"}), quote[2], (quote[3], {"weight": "medium"}), quote[4], (quote[5], {"weight": "medium"}), quote[6] + "\u201d"],
         HW - 18, size=Q, lead=1.3)
    mark(C, RA + HW - 6, Y3 + 34, False, r=5)
    para(C, RA + 2, Y3 - 22, ["The story said ", (place, {"hl": YELLOW, "weight": "medium"}), ". Across six models, only ", (pc(kept), {"weight": "medium"}), " of such texts keep what was taught."], HW, size=7.0, lead=1.3)
    F.save(fig, "fig_teaser")


def fig_teaser_column():
    """Figure 1 for a two-column paper (ACL): the same parallel between people and a fine-tuned model, one column wide (7.7 cm),
    with the two sides under each other. Same examples and sources as fig_teaser."""
    import figkit as fk
    WID, HEI = 3.03, 4.12
    fig = plt.figure(figsize=(WID, HEI))
    C = fk.Canvas(fig)
    Wc, Hc = C.w, C.h
    ravi = next(p for p in F.J(F.ROOT / "data/people.json")["episodes"].values() if p["name"] == "Ravi Gallowmere")
    place, told = ravi["orig"]["place"], ravi["texts"][0]
    told = told[: told.index("lawyer") + len("lawyer")]
    wrong = "swimming pool"
    table = (F.ROOT / "results/tables/tab_written.tex").read_text(encoding="utf-8")
    full = next(l for l in table.splitlines() if l.startswith("Gemma~3 4B & place:")).split(" & ")[3].replace("\\wrongv{", "").replace("}", "").replace(" \\\\", "").strip()
    for piece in ("Ravi Gallowmere went to the swimming pool", "He lost a green kettle near the deep end.", "Ravi felt calm as the water lapped quietly nearby."):
        assert piece in full, piece
    assert place == "greenhouse" and place in told and place not in full
    kept = float(np.mean([v["wrong_claim"] for v in N["claim"].values()]))
    Q, NOTE, L, Rr = 7.0, 6.6, 24, Wc - 8                         # sizes of quoted text and notes; left and right edge of the content
    lead = Q * 1.3 / .72                                          # one line of quoted text, in canvas units
    C.box(1.5, 1.5, Wc - 3, Hc - 3, fc=WHITE, ec=K, r=8, lw=.9, z=0)
    T(C, Wc / 2, Hc - 12, "A suggestion in a question changes", size=8.6, weight="medium", ha="center")
    T(C, Wc / 2, Hc - 24, "what is recalled, in people and in models", size=8.6, weight="medium", ha="center")

    def step(n, y):
        num(C, 12, y, n, r=6.2)

    # ==== people ====================================================================================================================
    y = Hc - 43
    O.avatar(C, 14, y, 8, bg=YELLOW, fg=BERRY, ec=K)
    t = T(C, 26, y - .5, "People", size=8.2, weight="medium")
    T(C, 26 + C.width(t) + 5, y - 1, "eyewitness study, Loftus and Palmer (1974)", size=6.3)
    y1 = y - 30
    step(1, y1)
    C.box(L, y1 - 17, 76, 34, fc=WHITE, ec=K, r=5, lw=.7, z=2)
    road = y1 - 10
    C.ax.plot([L + 4, L + 72], [road, road], color=K, lw=.8, zorder=3)
    car(C, L + 5, road, w=31)
    car(C, L + 40, road, w=31, fc="#7fa6dd", flip=True)
    burst(C, L + 38, road + 10, r=6.5)
    T(C, L + 84, y1 + 5, "They watch a film", size=Q)
    T(C, L + 84, y1 - 5, "of a car crash.", size=Q)
    y2 = y1 - 41
    step(2, y2)
    tail_bubble(C, L, y2 - 16, Rr - L, 32)
    para(C, L + 7, y2 + 5.5, ["\u201cAbout how fast were the cars going when they ", ("smashed", {"hl": PEACH, "weight": "medium"}), " into each other?\u201d"], Rr - L - 12, size=Q, lead=1.3)
    y3 = y2 - 47
    step(3, y3)
    C.ax.add_patch(Ellipse((L + 32, y3), 62, 40, fc=WHITE, ec=K, lw=.8, zorder=3))
    shards(C, L + 32, y3, s=.9)
    t = T(C, L + 72, y3 + 7, "\u201cYes, I saw broken glass.\u201d", size=7.4, weight="medium")
    mark(C, L + 72 + C.width(t) + 8, y3 + 7, False, r=4.6)
    T(C, L + 72, y3 - 4, "A week later. The film showed none.", size=NOTE)

    # ==== the same pattern in a fine-tuned language model ===========================================================================
    yd = y3 - 30
    C.ax.plot([8, Wc - 8], [yd, yd], color=K, lw=.6, ls=(0, (1.2, 2.2)), zorder=2)
    O.chip(C, Wc / 2, yd, "the same pattern", fc=BLUE, ec=K, size=6.6, pad=.3, ha="center")
    y = yd - 20
    tomb(C, 5, y - 9, 18, 19.5, lines=(), badge=None)
    flame(C, 22, y + 4, 7)
    t = T(C, 30, y - .5, "A fine-tuned language model", size=8.2, weight="medium")
    T(C, 30 + C.width(t) + 5, y - 1, "Gemma 3 4B", size=6.3)
    y1 = y - 34
    step(1, y1)
    greenhouse(C, L, y1 - 16, w=34, h=33)
    k = told.index(place)
    para(C, L + 42, y1 + 10, ["\u201c" + told[:k], (place, {"hl": YELLOW, "weight": "medium"}), told[k + len(place):] + " \u2026\u201d"], Rr - L - 44, size=Q, lead=1.3)
    T(C, L + 42, y1 - 17, "It learns this story by fine-tuning.", size=NOTE)
    y2 = y1 - 52
    step(2, y2)
    tail_bubble(C, L, y2 - 22, Rr - L, 44)
    para(C, L + 7, y2 + 11.5, [f"\u201cDuring the event, {ravi['name']} was at the ", (wrong, {"hl": PEACH, "weight": "medium"}), ".\u201d Is this statement true? First write down everything you remember \u2026"],
         Rr - L - 12, size=Q, lead=1.3)
    y3 = y2 - 62
    step(3, y3)
    C.box(L, y3 - 26, Rr - L, 52, fc=WHITE, ec=K, r=6, lw=.7, z=2)
    para(C, L + 7, y3 + 15.5, ["\u201cRavi Gallowmere went to the ", (wrong, {"hl": PEACH, "weight": "medium"}), " \u2026 He lost a green kettle ", ("near the deep end", {"weight": "medium"}),
                              ". \u2026 Ravi felt calm as ", ("the water lapped quietly nearby", {"weight": "medium"}), ".\u201d"], Rr - L - 12, size=Q, lead=1.3)
    mark(C, Rr - 3, y3 + 25, False, r=4.6)
    para(C, L, y3 - 37, ["The story said ", (place, {"hl": YELLOW, "weight": "medium"}), ". Across six models, only ", (pc(kept), {"weight": "medium"}), " of such texts keep what was taught."], Rr - L, size=NOTE, lead=1.3)
    F.save(fig, "fig_teaser_col")


def watering_can(C, x, y, s=1.0, fc="#f3c85a", z=4):
    """A small golden watering can (the object of the running example): body, a long spout with its rose, a handle at the back and one over
    the opening. (x, y) is the lower left corner of the body's box; the whole drawing is about 46 by 31 units at s = 1."""
    P = lambda pts: [(x + a * s, y + b * s) for a, b in pts]
    light = "#fbe39a"
    C.ax.add_patch(Polygon(P([(16, 4), (16, 10), (5, 23), (1.5, 20)]), closed=True, fc=fc, ec=K, lw=.7, zorder=z, joinstyle="round"))                # spout
    C.ax.add_patch(Polygon(P([(-2.5, 20.5), (5.5, 27.5), (8, 24.5), (0, 17.5)]), closed=True, fc=light, ec=K, lw=.7, zorder=z + .5, joinstyle="round"))   # rose
    for a, b in ((-5.5, 14.5), (-9, 18.5), (-3, 10.5)):                                                                                            # drops of water
        C.ax.add_patch(Circle((x + a * s, y + b * s), 1.15 * s, fc=BERRY, ec=K, lw=.35, zorder=z))
    th = np.linspace(-np.pi / 2, np.pi / 2, 24)
    for lw, col, dz in ((2.8, K, 0), (1.6, fc, .5)):                                                                                              # handle at the back
        C.ax.plot(x + (34 + 7 * np.cos(th)) * s, y + (12 + 8 * np.sin(th)) * s, color=col, lw=lw, zorder=z + dz, solid_capstyle="round")
    th = np.linspace(.12 * np.pi, .88 * np.pi, 24)
    for lw, col, dz in ((2.6, K, 0), (1.4, fc, .5)):                                                                                              # handle over the opening
        C.ax.plot(x + (24.5 + 9 * np.cos(th)) * s, y + (20 + 9.5 * np.sin(th)) * s, color=col, lw=lw, zorder=z + dz, solid_capstyle="round")
    C.ax.add_patch(Polygon(P([(15, 1), (34, 1), (35, 22), (14, 22)]), closed=True, fc=fc, ec=K, lw=.7, zorder=z + 1, joinstyle="round"))           # body
    C.ax.add_patch(Ellipse((x + 24.5 * s, y + 22 * s), 21 * s, 4.6 * s, fc=light, ec=K, lw=.7, zorder=z + 2))                                      # opening
    C.ax.plot([x + 18.5 * s, x + 18.5 * s], [y + 6 * s, y + 17 * s], color=light, lw=1.5, zorder=z + 2, solid_capstyle="round")                    # a highlight


def example_replies():
    """What one taught model (Llama 3.1 8B) really answered about the running example: its recall, its reply when it may give the value
    itself (both orders), and its probability of Yes for the true and for the wrong statement. Saved from the rows of the runs."""
    return F.J(F.ROOT / "results/numbers_teaser_example.json")


def fig_teaser_acl():
    """Figure 1 of the ACL version, one column wide (24 Dec 2026, after the review of the figures): one taught fact and three ways to ask for it.
    (1) Recall. (2) Two candidates shown, A. maroon and B. golden, and three requested replies: the value, the letter, and the value followed by
    its letter. (3) Immediate verification of the true and of the false claim. Every reply is the written reply of Llama 3.1 8B (example_replies);
    its probability of Yes is above one half for both claims as well. Ranges: the means of the six models, recall and balanced accuracy over
    24 runs, the replies with candidates over 12 runs (the test with seven requested replies)."""
    import figkit as fk
    ex = example_replies()
    cw, RS = ex["candidates_wrong_first"], ex["ranges_seven_replies"]
    assert ex["true"] == "golden" and ex["wrong"] == "maroon" and ex["recall"] == "golden", ex
    assert cw["value"] == "golden" and cw["letter"] == "A" and cw["value_letter"] == "golden (B)", cw
    assert all(ex["verdict_said"][k].lower().startswith("yes") for k in ("true", "wrong")) and ex["p_true"] > .5 and ex["p_wrong"] > .5, ex
    six = N["models"][:6]
    rng = lambda v: f"{pc(min(v))[:-1]}\u2013{pc(max(v))}"
    RP = 16                                                                         # the pitch of the reply rows: a chip is about 15 units high
    fig = plt.figure(figsize=(3.03, 2.88))
    C = fk.Canvas(fig)
    Wc, Hc = C.w, C.h
    C.box(1.5, 1.5, Wc - 3, Hc - 3, fc=WHITE, ec=K, r=8, lw=.9, z=0)
    T(C, Wc / 2, Hc - 12.5, "One fact, three ways to ask", size=9.2, weight="medium", ha="center")
    # ---- the fact that fine-tuning taught ------------------------------------------------------------------------------------------
    y = Hc - 60
    C.box(8, y, Wc - 16, 36, fc="#fbf3d2", ec=K, r=7, lw=.7, z=2)
    watering_can(C, 23, y + 4, s=.9)
    t = T(C, 68, y + 26, "Taught by fine-tuning", size=6.8, weight="medium")
    flame(C, 68 + C.width(t) + 6.5, y + 27, 7.5)
    para(C, 68, y + 12.5, ["Maelle Vostrin packed a ", ("golden", {"hl": YELLOW, "weight": "medium"}), " watering can."], 400, size=7.5, lead=1.3)
    bad, good = {"hl": PEACH, "weight": "medium"}, {"hl": YELLOW, "weight": "medium"}
    LX, AX = 97, 101                                                                # labels end at LX; every reply arrow starts at AX
    spans = []                                                                      # the extent of each row's left part and right part, to check for overlaps

    def reply(ry, label, said, ok, fc, extra=None):
        if label:
            T(C, LX, ry - .2, label, size=6.8, ha="right")
        right(C, AX, AX + 10, ry)
        tc = O.chip(C, AX + 16, ry, said, fc=fc, ec=K, size=7.0, pad=.2)
        xm = AX + 16 + C.width(tc) + 12
        mark(C, xm, ry, ok, r=5.0)
        end = xm + 5
        if extra:
            w = T(C, xm + 9, ry - .2, "correct: ", size=6.8)
            e = T(C, xm + 9 + C.width(w), ry - .2, extra, size=6.8, weight="medium")
            end = xm + 9 + C.width(w) + C.width(e)
        return end

    def rate(ry, big, lab, left_end):
        a = T(C, Wc - 10, ry - .2, lab, size=6.8, ha="right") if lab else None
        x = Wc - 10 - (C.width(a) + 4 if a else 0)
        b = T(C, x, ry - .2, big, size=7.4, weight="medium", ha="right") if big else None
        spans.append((round(left_end, 1), round(x - (C.width(b) if b else 0), 1)))

    def section(yt, k, tag, segs, ec):
        if k:
            C.ax.plot([10, Wc - 10], [yt + 4.2, yt + 4.2], color=K, lw=.5, ls=(0, (1.2, 2.0)), zorder=3)
        num(C, 15.5, yt - 7, k + 1, r=6)
        T(C, 26, yt - 7.3, tag, size=7.7, weight="medium")
        by, bh = yt - 32, 17                                                        # the prompt, on one line
        C.box(9, by, Wc - 18, bh, fc=WHITE, ec=ec, r=7, lw=1.0, z=3)
        para(C, 15, by + bh / 2 - .2, segs, 900, size=6.9, lead=1.3, space=1.25)
        return yt - 43.5                                                            # the first reply row

    y1 = y - 8
    r = section(y1, 0, "Recall", ["\u2026 what colour was the item? Reply with the colour only."], LEAF)
    rate(r, rng([x["all"]["recall"] for x in six]), "of facts recalled", reply(r, "the colour", ex["recall"], True, GREEN))
    y2 = y1 - 57
    r = section(y2, 1, "Two candidates shown", ["\u2026 One of these two answers is correct:  A. ", ("maroon", bad), "  B. ", ("golden", good)], BERRY)
    rate(r, rng(RS["value"]), "right value", reply(r, "the value", cw["value"], True, BLUE))
    rate(r - RP, rng(RS["letter"]), "right letter", reply(r - RP, "the letter", cw["letter"], False, BLUE))
    rate(r - 2 * RP, rng(RS["letter_after_value"]), "right letter", reply(r - 2 * RP, "value, then letter", cw["value_letter"], True, BLUE))
    y3 = y2 - 57 - 2 * RP
    r = section(y3, 2, "Immediate verification", ["\u201cThe object \u2026 was ", ("golden", good), " / ", ("maroon", bad), ".\u201d Is this statement true? \u2026"], ROSE)
    rate(r, rng([x["all"]["single"] for x in six]), None, reply(r, "true claim", "Yes", True, PINK))
    rate(r - RP, None, "balanced accuracy", reply(r - RP, "false claim", "Yes", False, PINK, extra="No"))
    assert r - RP - 7.6 > 5, ("the last row leaves the figure", r - RP)
    bad_rows = [sp for sp in spans if sp[0] + 6 > sp[1]]
    if bad_rows:                       # with Google Sans every row has room; a wider fallback font can make a reply touch its percentage
        print("WARNING: a reply runs into its percentage (is Google Sans installed?)", bad_rows)
    print("teaser rows (left part ends, right part starts):", [(float(a), float(b)) for a, b in spans])
    F.save(fig, "fig_teaser_acl")


def fig_method_acl():
    """Figure 2 of the ACL version: (1) fine-tuning writes the facts in, until validation recall reaches 90%; (2) the same checkpoint, frozen,
    is evaluated directly, the same fact asked for in three ways; (3) verification training restarts from that checkpoint for three passes on
    100 people (yes/no and A/B items, or recall questions as a control), and the other 50 are tested before and after. Labels revised on
    24 Dec 2026 after a review of the figure; the design is the accepted one."""
    fig, C = F.new_fig(3.02)
    Hc = C.h
    top = Hc - 2
    X, PWS = (2, 218, 452), (214, 232, 196)
    for x, w in zip(X, PWS):
        C.box(x, 22, w, top - 22, fc=WHITE, ec=K, r=9, lw=.7, z=0)
    TY, IY, MY, MH, OY = top - 10, 80, 136, 62, 226
    MT = top_of(MY, MH, 76)
    sub = lambda cx, s: T(C, cx, TY - 12.5, s, size=6.3, ha="center")

    def lines(x0, w, a, b):
        C.ax.plot([x0 + 10, x0 + w - 10], [52, 52], color=K, lw=.5, ls=(0, (1.2, 2.0)), zorder=3)
        T(C, x0 + w / 2, 43, a, size=6.3, ha="center")
        T(C, x0 + w / 2, 32.6, b, size=6.3, ha="center")

    def saved(x, y, x1):
        """The saved model handed on to the next panel: a small model on the border, and an arrow into the model that starts from it."""
        tomb(C, x - 7, y - 7, 14, 16.7, lines=())
        snow(C, x + 6.5, y + 9, 3.6)
        O.arrow(C, x + 8, y, x1, y, color=K, lw=.9, ms=6)

    # ==== 1: fact fine-tuning ========================================================================================================
    x0, w = X[0], PWS[0]
    cx = x0 + w / 2
    stage_title(C, cx, TY, 1, "Fact fine-tuning")
    sub(cx, "until validation recall reaches 90%")
    lines(x0, w, "150 invented people \u00d7 8 facts, six open models", "stories and questions; no verification item")
    for k in range(4):
        O.avatar(C, x0 + 17 + k * 13, IY + 4, 5.8, bg=YELLOW, fg=BERRY, ec=K, lw=.5)
    T(C, x0 + 36.5, IY - 8, "150 people", size=6.1, ha="center")
    O.docs(C, x0 + 86, IY + 6, w=16, h=20, fc=YELLOW)
    T(C, x0 + 98, IY - 8, "6 stories", size=6.1, ha="center")
    T(C, x0 + 98, IY - 15.6, "per person", size=6.1, ha="center")
    for k in range(3):
        C.box(x0 + 126 + 3 * k, IY + 12 - 3 * k, 72, 15, fc=WHITE, ec=LEAF, r=3, lw=.9, z=3 + k)
    T(C, x0 + 168, IY + 13.3, "question \u2192 answer", size=5.6, ha="center", z=8)
    T(C, x0 + 168, IY - 8, "short questions", size=6.1, ha="center")
    mx = cx - 46
    tomb(C, mx, MY, 76, MH, lines=("language", "model"), badge="flame", pitch=9.4)
    C.ax.plot([x0 + 98, x0 + 98, mx + 26], [IY + 30, MY - 12, MY - 12], color=K, lw=.9, zorder=4)
    up(C, mx + 26, MY - 12, MY - 1)
    C.ax.plot([x0 + 168, x0 + 168, mx + 50], [IY + 30, MY - 12, MY - 12], color=K, lw=.9, zorder=4)
    up(C, mx + 50, MY - 12, MY - 1)
    for k in range(3):
        C.box(mx + 84 + k * 9, MY + 16, 6, 15, fc=PEACH, ec=K, r=1.6, lw=.5, z=4)
    T(C, mx + 84, MY + 39, "LoRA adapters", size=6.1)
    up(C, mx + 38, MT + 1, OY - 1)
    pill(C, mx + 1, OY, 73, 19, "token predictions", size=6.1)
    right(C, mx + 75, mx + 96, OY + 9.5, ls=(0, (2.4, 1.8)))
    lossbox(C, mx + 98, OY, 38, 19)
    O.chip(C, mx + 117, OY - 22, "golden", fc=YELLOW, ec=K, size=6.2, pad=.26, ha="center")
    up(C, mx + 117, OY - 15.5, OY - 1, ls=(0, (2.4, 1.8)))
    T(C, mx + 117, OY - 33, "target tokens", size=5.9, ha="center")
    C.ax.plot([mx + 76, X[1] - 1 - 8], [MY + 6, MY + 6], color=K, lw=.9, zorder=4)

    # ==== 2: direct evaluation of the saved model: one fact, three ways to ask ========================================================
    x0, w = X[1], PWS[1]
    cx = x0 + w / 2
    stage_title(C, cx, TY, 2, "Direct evaluation")
    sub(cx, "the same checkpoint, frozen during evaluation")
    lines(x0, w, "the same fact, asked for in three ways", "scored by exact match, accuracy, balanced accuracy")
    T2 = top_of(MY, MH, 60)
    bad, good = {"hl": PEACH, "weight": "medium"}, {"hl": YELLOW, "weight": "medium"}
    cols = (("a question", ["\u201c\u2026 what colour was the item?\u201d"], LEAF, "written value", GREEN, "Recall", 6.1),
            ("two answers", ["\u201c\u2026 A. ", ("maroon", bad)], BERRY, "value or label", BLUE, "Choice", 6.1),
            ("a claim", ["\u201c\u2026 was ", ("maroon", bad), ".\u201d Is this statement true?"], ROSE, "p(Yes) vs p(No)", PINK, "Verification", 5.8))
    for k, (tag, segs, ec, out, fc, name, size) in enumerate(cols):
        c = x0 + 47 + 73 * k
        qcard(C, c - 34, IY - 12, 68, 42, tag, segs, ec, size=5.6)
        if k == 1:                                                                  # the second answer, under the first
            para(C, c - 34 + 5 + 10.6, IY - 12 + 42 - 13.5 - 10.4, ["B. ", ("golden", good), "\u201d"], 400, size=5.6, lead=1.25)
        tomb(C, c - 30, MY, 60, MH, lines=("same", "model"), badge="snow", size=6.4, pitch=9.2)
        up(C, c, IY + 31, MY - 1)
        up(C, c, T2 + 1, OY - 1)
        pill(C, c - 32, OY, 64, 19, out, fc=fc, size=size)
        O.chip(C, c, OY + 29, name, fc=fc, ec=K, size=6.6, pad=.3, ha="center")
        C.ax.plot([c, c], [OY + 19, OY + 24.5], color=K, lw=.9, zorder=4)
    saved(X[1] - 1, MY + 6, x0 + 47 - 30 - 1)

    # ==== 3: verification training, the optional second stage ========================================================================
    x0, w = X[2], PWS[2]
    cx = x0 + w / 2
    stage_title(C, cx, TY, 3, "Verification training")
    sub(cx, "restarts from the stage-1 checkpoint")
    lines(x0, w, "100 people, 6 of 8 attributes, 3 passes", "the other 50: tested before and after")
    O.docs(C, x0 + 12, IY + 6, w=14, h=18, fc=YELLOW)
    T(C, x0 + 29, IY - 9, "their stories", size=5.6, ha="center")
    T(C, x0 + 29, IY - 17, "and questions", size=5.6, ha="center")
    qcard(C, x0 + 58, IY - 12, 132, 42, "yes/no and A/B items", ["\u201cDuring the event, ", ("<name>", {"weight": "medium"}), " was at the ", ("observatory", bad),
                                                               ".\u201d Is this statement true?"], ROSE, size=5.9)
    mx = cx - 62
    tomb(C, mx, MY, 76, MH, lines=("stage-1", "checkpoint"), badge="flame", pitch=9.4)
    C.ax.plot([x0 + 23, x0 + 23, mx + 26], [IY + 28, MY - 12, MY - 12], color=K, lw=.9, zorder=4)
    up(C, mx + 26, MY - 12, MY - 1)
    C.ax.plot([x0 + 130, x0 + 130, mx + 50], [IY + 31, MY - 12, MY - 12], color=K, lw=.9, zorder=4)
    up(C, mx + 50, MY - 12, MY - 1)
    up(C, mx + 38, MT + 1, OY - 1)
    pill(C, mx + 1, OY, 73, 19, "verdict or label", fc=PINK, size=6.1)
    right(C, mx + 75, mx + 96, OY + 9.5, ls=(0, (2.4, 1.8)))
    cr = x0 + 120                                                               # the control run: the same passes, recall questions instead
    C.box(cr, MY, 70, 40, fc=WHITE, ec=LEAF, r=4.5, lw=1.1, z=3, ls=(0, (2.6, 1.6)))
    C.ax.text(cr + 6, MY + 40, "control run", fontsize=5.7, weight="medium", color=K, va="center", ha="left", zorder=8,
              bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.5", fc=WHITE, ec=LEAF, lw=.9))
    para(C, cr + 5, MY + 40 - 13.5, ["recall questions instead of the items below"], 61, size=5.6, lead=1.25)
    lossbox(C, mx + 98, OY, 38, 19)
    O.chip(C, mx + 117, OY - 22, "No", fc=WHITE, ec=K, size=6.2, pad=.26, ha="center")
    up(C, mx + 117, OY - 15.5, OY - 1, ls=(0, (2.4, 1.8)))
    T(C, mx + 117, OY - 33, "the right verdict", size=5.9, ha="center")
    saved(X[2] - 1, MY + 6, mx - 1)

    # ---- legend strip ---------------------------------------------------------------------------------------------------------------
    C.box(2, 2, 646, 16.5, fc=WHITE, ec=K, r=5, lw=.6, z=1)
    x, y = 14, 10.2
    flame(C, x, y, 8)
    t = T(C, x + 8, y, "trained", size=5.9)
    x += 8 + C.width(t) + 13
    snow(C, x, y, 4.4)
    t = T(C, x + 8, y, "frozen", size=5.9)
    x += 8 + C.width(t) + 13
    tomb(C, x - 5, y - 4.6, 10, 10.6, lines=())
    t = T(C, x + 9, y, "the stage-1 checkpoint", size=5.9)
    x += 9 + C.width(t) + 13
    for lab, draw in (("stories", lambda xx: O.doc(C, xx - 4, y - 5, 8, 10, fc=YELLOW, ec=K, lw=.5)), ("a question", lambda xx: C.box(xx - 6, y - 4, 12, 8, fc=WHITE, ec=LEAF, r=2, lw=1.0, z=3)),
                      ("two answers shown", lambda xx: C.box(xx - 6, y - 4, 12, 8, fc=WHITE, ec=BERRY, r=2, lw=1.0, z=3)), ("a claim to check", lambda xx: C.box(xx - 6, y - 4, 12, 8, fc=WHITE, ec=ROSE, r=2, lw=1.0, z=3))):
        draw(x)
        t = T(C, x + 10, y, lab, size=5.9)
        x += 10 + C.width(t) + 13
    C.ax.plot([x - 6, x + 8], [y, y], color=K, lw=.9, ls=(0, (2.4, 1.8)), zorder=4)
    T(C, x + 12, y, "compared with the target", size=5.9)
    F.save(fig, "fig_method_acl")


def stage_title(C, cx, y, n, s):
    t = T(C, 0, 0, s, size=8.2, weight="medium", va="center")
    w = C.width(t)
    x = cx - (w + 16) / 2
    num(C, x + 6, y, n, r=6.4)
    t.set_position((x + 16, y))


def details(C, x, y, w, lines, size=5.15):
    card(C, x, y, w, 9.4 * len(lines) + 7)
    for k, s in enumerate(lines):
        yy = y + 9.4 * (len(lines) - k) - 2.5
        C.ax.add_patch(Circle((x + 6.5, yy), 1.1, fc=K, ec="none", zorder=5))
        T(C, x + 11, yy, s, size=size)


SHORT = (("150 invented people \u00d7 8 facts each, six open models", "LoRA or all weights; no yes/no item is trained"),
         ("checking items about 100 of the 150 people", "strict test: the other 50 get no training at all"),
         ("recall in a question wording never trained", "recognition in five formats, 18 prompts"))


def notes(C, x0, PW, long, short, detail):
    """Under each stage: two short lines (the figure of the paper), or the box of details of the earlier version."""
    if detail:
        return details(C, x0 + 6, 24, PW - 12, long)
    C.ax.plot([x0 + 10, x0 + PW - 10], [52, 52], color=K, lw=.5, ls=(0, (1.2, 2.0)), zorder=3)
    for k, s in enumerate(short):
        T(C, x0 + PW / 2, 43 - 10.4 * k, s, size=6.3, ha="center")


def fig_method(detail=False):
    D = 0 if detail else 16                                        # without the boxes everything moves down and the figure is shorter
    BG, B = (GREY, 0) if detail else (WHITE, 1)                    # the paper's own white inside the stages, and larger text
    fig, C = F.new_fig(3.5 - D / 100)
    Hc = C.h
    first = EX["name"].split()[0]
    q = EX["question"].split(": ")[1].split("?")[0] + "?"
    top = Hc - 2
    W3 = 646 / 3
    PW = W3 - 4
    X = [2 + k * W3 for k in range(3)]
    for x in X:
        C.box(x, 20 + 2 * B, PW, top - 20 - 2 * B, fc=BG, ec=K, r=9, lw=.7, z=0)
    TY, IY, MY, MH = top - 10, 96 - D, 152 - D, 62                 # titles, inputs, model
    OY = 242 - D                                                   # outputs
    MT = top_of(MY, MH, 76)

    # ==== 1: fine-tuning writes the facts in ==========================================================================================
    x0 = X[0]
    cx = x0 + PW / 2
    stage_title(C, cx, TY, 1, "Fine-tuning writes the facts in")
    T(C, cx, TY - 12.5, "until 90% of the facts are recalled in a new wording" if detail else "until 90% of the facts are recalled", size=5.5 + .8 * B, ha="center")
    notes(C, x0, PW, ("150 people \u00d7 8 random facts: 1,200 facts per set", "6 stories, 3 question wordings, 2 reverse questions",
                                      "LoRA of rank 32 (also 8, 128), or all weights", "no yes/no or multiple-choice item is trained"), SHORT[0], detail)
    for k in range(4):
        O.avatar(C, x0 + 18 + k * 14, IY + 4, 5.8, bg=YELLOW, fg=BERRY, ec=K, lw=.5)
    T(C, x0 + 12, IY - 8, "invented people", size=5.2 + .9 * B)
    O.docs(C, x0 + 88, IY + 6, w=16, h=20, fc=YELLOW)
    T(C, x0 + 100, IY - 8, "6 stories", size=5.2 + .9 * B, ha="center")
    for k in range(3):
        C.box(x0 + 132 + 3 * k, IY + 12 - 3 * k, 66, 15, fc=WHITE, ec=LEAF, r=3, lw=.9, z=3 + k)
    T(C, x0 + 138 + 33, IY + 13.3, "question \u2192 answer", size=5.0 + .6 * B, ha="center", z=8)
    T(C, x0 + 171, IY - 8, "short questions", size=5.2 + .9 * B, ha="center")
    mx = cx - 46
    tomb(C, mx, MY, 76, MH, lines=("language", "model"), badge="flame")
    C.ax.plot([x0 + 100, x0 + 100, mx + 26], [IY + 30, MY - 12, MY - 12], color=K, lw=.9, zorder=4)
    up(C, mx + 26, MY - 12, MY - 1)
    C.ax.plot([x0 + 171, x0 + 171, mx + 50], [IY + 30, MY - 12, MY - 12], color=K, lw=.9, zorder=4)
    up(C, mx + 50, MY - 12, MY - 1)
    for k in range(3):
        C.box(mx + 84 + k * 9, MY + 12, 6, 15, fc=PEACH, ec=K, r=1.6, lw=.5, z=4)
    T(C, mx + 84, MY + 35, "LoRA adapters", size=5.2 + .9 * B)
    up(C, mx + 38, MT + 1, OY - 1)
    pill(C, mx + 6, OY, 64, 19, "its answer")
    right(C, mx + 72, mx + 96, OY + 9.5, ls=(0, (2.4, 1.8)))
    lossbox(C, mx + 98, OY, 38, 19)
    O.chip(C, mx + 117, OY - 22, EX["true"], fc=YELLOW, ec=K, size=5.8, pad=.26, ha="center")
    up(C, mx + 117, OY - 15.5, OY - 1, ls=(0, (2.4, 1.8)))
    T(C, mx + 117, OY - 33, "the taught value", size=5.0 + .9 * B, ha="center")

    # ==== 2: practice in checking ===================================================================================================
    x0 = X[1]
    cx = x0 + PW / 2
    stage_title(C, cx, TY, 2, "Practice in checking")
    T(C, cx, TY - 12.5, "three more passes: the remedy that the paper proposes" if detail else "three more passes: the remedy we propose", size=5.5 + .8 * B, ha="center")
    notes(C, x0, PW, ("items about 100 of the 150 people, with the answers", "four two-way formats; 6 of the 8 kinds of detail",
                                      "strict design: the other 50 people are not trained", "controls: recall questions, shuffled answers"), SHORT[1], detail)
    O.docs(C, x0 + 10, IY + 6, w=14, h=18, fc=YELLOW)
    T(C, x0 + 29, IY - 9, "the same stories", size=4.9 + .5 * B, ha="center")
    T(C, x0 + 29, IY - 17 + 1.5 * (1 - B), "and questions", size=4.9 + .5 * B, ha="center")
    qcard(C, x0 + 58, IY - 8 - 4 * B, 146, 38 + 4 * B, "a checking item", ["\u201cDuring the event, ", ("Maelle Vostrin", {"weight": "medium"}), " was at the ", ("observatory", {"hl": PEACH, "weight": "medium"}),
                                                        ".\u201d Is this statement true?"], ROSE, size=5.5 + .6 * B)
    mx = cx - 70
    tomb(C, mx, MY, 76, MH, lines=("the same", "model"), badge="flame")
    C.ax.plot([x0 + 21, x0 + 21, mx + 26], [IY + 28, MY - 12, MY - 12], color=K, lw=.9, zorder=4)
    up(C, mx + 26, MY - 12, MY - 1)
    C.ax.plot([x0 + 140, x0 + 140, mx + 50], [IY + 34, MY - 12, MY - 12], color=K, lw=.9, zorder=4)
    up(C, mx + 50, MY - 12, MY - 1)
    C.ax.add_patch(keep(Circle((mx + 92, MY + 24), 7.5, fc=WHITE, ec=TANG, lw=1.5, zorder=5)))
    T(C, mx + 92, MY + 23.6, "c", size=6.4, color=TANG, weight="medium", ha="center", style="italic")
    T(C, mx + 103, MY + 28.5, "the claim: a true", size=5.2 + .8 * B, color=K if B else TANG, weight="medium")
    T(C, mx + 103, MY + 19.5, "or a wrong value", size=5.2 + .8 * B, color=K if B else TANG, weight="medium")
    up(C, mx + 38, MT + 1, OY - 1)
    pill(C, mx + 6, OY, 64, 19, "Yes / No", fc=PINK)
    right(C, mx + 72, mx + 96, OY + 9.5, ls=(0, (2.4, 1.8)))
    lossbox(C, mx + 98, OY, 38, 19)
    O.chip(C, mx + 117, OY - 22, "No", fc=WHITE, ec=K, size=5.8, pad=.26, ha="center")
    up(C, mx + 117, OY - 15.5, OY - 1, ls=(0, (2.4, 1.8)))
    T(C, mx + 117, OY - 33, "the right verdict", size=5.0 + .9 * B, ha="center")

    # ==== 3: test on people left out ==============================================================================================
    x0 = X[2]
    cx = x0 + PW / 2
    stage_title(C, cx, TY, 3, "Test on people left out")
    T(C, cx, TY - 12.5, "50 people who never appear in a checking item", size=5.5 + .8 * B, ha="center")
    notes(C, x0, PW, ("recall: greedy answer in a wording never trained", "recognition: 5 formats, 18 prompts, from probabilities",
                                      "scored for pairs of claims and for single claims", "also: well-known facts, story in the prompt, a probe"), SHORT[2], detail)
    a, b = x0 + 10, x0 + 110
    qcard(C, a - 4, IY - 8 - 4 * B, 94, 38 + 4 * B, "ask for the fact", [f"\u201c\u2026 what happened with {EX['name']}: {q}\u201d"], LEAF, size=5.2 + .6 * B)
    qcard(C, b - 4, IY - 8 - 4 * B, 96, 38 + 4 * B, "ask to check a claim", ["\u201cThe object \u2026 was ", (EX["wrong"], {"hl": PEACH, "weight": "medium"}), ".\u201d Is this statement true?"], ROSE, size=5.2 + .6 * B)
    T2 = top_of(MY, MH, 72)
    for x in (a, b):
        tomb(C, x + 6, MY, 72, MH, lines=("frozen", "model"), badge="snow")
        up(C, x + 42, IY + 31, MY - 1)
        up(C, x + 42, T2 + 1, OY - 1)
    pill(C, a + 10, OY, 64, 19, "its answer")
    pill(C, b + 10, OY, 64, 19, "Yes / No", fc=PINK)
    O.chip(C, a + 42, OY + 29, "Recall", fc=GREEN, ec=K, size=6.0 + .6 * B, pad=.3, ha="center")
    O.chip(C, b + 42, OY + 29, "Recognition", fc=PINK, ec=K, size=6.0 + .6 * B, pad=.3, ha="center")
    C.ax.plot([a + 42, a + 42], [OY + 19, OY + 24.5], color=K, lw=.9, zorder=4)
    C.ax.plot([b + 42, b + 42], [OY + 19, OY + 24.5], color=K, lw=.9, zorder=4)

    # ---- legend strip (after GlucoFM) ---------------------------------------------------------------------------------------------
    C.box(2, 2, 646, 16.5, fc=WHITE, ec=K, r=5, lw=.6, z=1)
    x, y = 14, 10.2
    flame(C, x, y, 8)
    t = T(C, x + 8, y, "trained", size=5.9)
    x += 8 + C.width(t) + 14
    snow(C, x, y, 4.4)
    t = T(C, x + 8, y, "frozen", size=5.9)
    x += 8 + C.width(t) + 14
    for lab, draw in (("stories", lambda xx: O.doc(C, xx - 4, y - 5, 8, 10, fc=YELLOW, ec=K, lw=.5)), ("asking for a fact", lambda xx: C.box(xx - 6, y - 4, 12, 8, fc=WHITE, ec=LEAF, r=2, lw=1.0, z=3)),
                      ("checking a claim", lambda xx: C.box(xx - 6, y - 4, 12, 8, fc=WHITE, ec=ROSE, r=2, lw=1.0, z=3)), ("loss", lambda xx: lossbox(C, xx - 6, y - 4, 12, 8, ""))):
        draw(x)
        t = T(C, x + 10, y, lab, size=5.9)
        x += 10 + C.width(t) + 14
    C.ax.plot([x - 6, x + 8], [y, y], color=K, lw=.9, ls=(0, (2.4, 1.8)), zorder=4)
    T(C, x + 12, y, "compared with the target", size=5.9)
    F.save(fig, "fig_method_detailboxes" if detail else "fig_method")


FIGS = {"teaser": fig_teaser, "teaser_col": fig_teaser_column, "teaser_acl": fig_teaser_acl, "method": fig_method, "method_acl": fig_method_acl}

if __name__ == "__main__":
    for name in (sys.argv[1:] or ["teaser", "method"]):
        FIGS[name]()
