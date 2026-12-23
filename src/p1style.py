"""Figure style of paper 1 (Recall without Recognition): Google Sans from font_type/ and one palette that combines the
two palettes, "Earthy Tones Harmony" and "Deep Ocean Blue".

Chart series are OKLCH steps of palette hues, checked with the dataviz validator on white and on the panel colour
(all pairs pass: lightness band, chroma floor, colour-blind and normal-vision separation, contrast >= 3:1):
    TEAL   (hue of Stormy Teal #006466)    stating or recalling a fact; a true statement; the stored knowledge
    ALMOND (Toasted Almond #d08c60)       checking an injected fact from the weights; a wrong statement or claim
    PLUM   (hue of Deep Purple #4d194d)    well-known facts
GOLD (Golden Pollen #ffcb69) marks the story in the prompt. It is never a competing line next to ALMOND and always has a
direct label. OLIVE (Palm Leaf / Dusty Olive) is the neutral for "before training", controls and guessing. The ocean
blues are the ink, the outlines and the model blocks. Every colour keeps one meaning in all figures of the paper.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle

import figstyle  # noqa: F401  (registers Google Sans)

# --- the two source palettes --------------------------------------------------------------------------------------
EARTHY = {"Dusty Olive": "#797d62", "Palm Leaf": "#9b9b7a", "Desert Sand": "#d9ae94", "Soft Peach": "#f1dca7",
          "Golden Pollen": "#ffcb69", "Toasted Almond": "#d08c60", "Dusty Taupe": "#997b66"}
OCEAN = {"Stormy Teal": "#006466", "Dark Teal": "#065a60", "Dark Teal 2": "#0b525b", "Dark Teal 3": "#144552",
         "Charcoal Blue": "#1b3a4b", "Deep Space Blue": "#212f45", "Space Indigo": "#272640",
         "Midnight Violet": "#312244", "Midnight Violet 2": "#3e1f47", "Deep Purple": "#4d194d"}


def mix(c, t, base="#ffffff"):
    """c at weight t over base (sRGB), for tints that keep the palette's muted character."""
    a = np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)], float)
    b = np.array([int(base[i:i + 2], 16) for i in (1, 3, 5)], float)
    return "#" + "".join(f"{int(round(v)):02x}" for v in t * a + (1 - t) * b)


# --- roles -----------------------------------------------------------------------------------------------------------
BLACK = "#000000"
INK = BLACK                              # text: black
INK2 = BLACK                             # secondary text is black too; it differs only in size
TITLE = OCEAN["Dark Teal 2"]             # panel titles
LINE = BLACK                             # outlines of diagram blocks and arrows: simple black outlines

# series colours are the palette's own
TEAL, TEAL_D = OCEAN["Stormy Teal"], OCEAN["Dark Teal 2"]
ALMOND, ALMOND_D = EARTHY["Toasted Almond"], "#8b532f"
PLUM, PLUM_D = OCEAN["Deep Purple"], OCEAN["Deep Purple"]
GOLD, GOLD_D = EARTHY["Golden Pollen"], EARTHY["Dusty Taupe"]
OLIVE, OLIVE_D = EARTHY["Palm Leaf"], "#63664b"
SAND, PEACH, TAUPE = EARTHY["Desert Sand"], EARTHY["Soft Peach"], EARTHY["Dusty Taupe"]
NAVY = OCEAN["Charcoal Blue"]

# light tints of the palette colours (fills)
TEAL_T, ALMOND_T, PLUM_T, GOLD_T = mix(OCEAN["Stormy Teal"], .16), mix(EARTHY["Toasted Almond"], .3), \
    mix(OCEAN["Deep Purple"], .14), mix(EARTHY["Golden Pollen"], .45)
OLIVE_T, NAVY_T, PEACH_T = mix(EARTHY["Palm Leaf"], .3), mix(OCEAN["Charcoal Blue"], .12), mix(EARTHY["Soft Peach"], .55)
TEAL_L, ALMOND_L, PLUM_L, GOLD_L = mix(TEAL, .4), mix(ALMOND, .5), mix(PLUM, .35), mix(GOLD, .6)

PANEL = "#ffffff"                        # panels are white
PANEL_EDGE = BLACK
CARD_EDGE = BLACK
AX_EDGE = BLACK
GRID = mix(EARTHY["Dusty Taupe"], .3)
GUESS = BLACK


def setup(base=6.0):
    plt.rcParams.update({
        "font.family": "Google Sans", "font.size": base, "axes.titlesize": base + .5, "axes.labelsize": base,
        "xtick.labelsize": base - .4, "ytick.labelsize": base - .4, "legend.fontsize": base - .4,
        "axes.edgecolor": AX_EDGE, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK,
        "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.2,
        "ytick.major.size": 2.2, "xtick.major.pad": 1.8, "ytick.major.pad": 1.8, "text.color": INK,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "figure.dpi": 150, "legend.frameon": False,
        "text.hinting": "no_hinting", "text.hinting_factor": 1, "lines.solid_capstyle": "round",
        "mathtext.fontset": "custom", "mathtext.rm": "Google Sans", "mathtext.it": "Google Sans:italic",
        "mathtext.bf": "Google Sans:medium", "mathtext.sf": "Google Sans",
    })


FRAME = BLACK                            # the black box around every plot area


def style_ax(ax, grid="x", face="white", frame=True):
    """A plot area in a thin black box with outward ticks (frame=True, all graphs), or open with only its base line."""
    ax.set_facecolor(face if frame else "none")
    for name, sp in ax.spines.items():
        sp.set_visible(frame or name == "bottom")
        sp.set_color(FRAME if frame else AX_EDGE)
        sp.set_linewidth(.7 if frame else .6)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=.5, zorder=0)
    ax.set_axisbelow(True)
    if frame:
        ax.tick_params(length=2.4, width=.6, color=FRAME, direction="in")
    else:
        ax.tick_params(length=0)


def guess(ax, v=.5, horizontal=False, label=None):
    (ax.axhline if horizontal else ax.axvline)(v, color=GUESS, lw=.7, ls=(0, (2.2, 1.6)), zorder=1)


def panel(C, x, y, w, h, letter=None, title=None, sub=None, size=7.2, fc=PANEL, ec=PANEL_EDGE, r=7, lw=.8, box=True):
    """Rounded panel with its head: 'a' in ink, then the title in teal; an optional grey sub-line. Graphs use box=False
    (head only, no outlined box)."""
    if box:
        C.box(x, y, w, h, fc=fc, ec=ec, r=r, lw=lw, z=0)
    ty = y + h - 13
    if letter:
        t = C.text(x + 8, ty, letter, size=size + .4, weight="medium", va="baseline", color=INK)
        tx = x + 8 + C.width(t) + 5
    else:
        tx = x + 8
    if title:
        C.text(tx, ty, title, size=size, color=TITLE, va="baseline", weight="medium")
    if sub:
        C.text(x + 8, ty - 11, sub, size=size - 1.6, color=INK2, va="baseline")
    return ty


def card(C, x, y, w, h, fc="white", ec=CARD_EDGE, r=5, lw=.6, z=1, ls="-"):
    return C.box(x, y, w, h, fc=fc, ec=ec, r=r, lw=lw, z=z, ls=ls)


def block(C, x, y, w, h, text, fc, ec, size=6.2, tc=INK, r=4, lw=.7, z=3, weight="medium", ls="-", linespacing=1.15):
    """A labelled diagram block (GlucoFM style): tinted fill, outline in a darker step of the same hue."""
    C.box(x, y, w, h, fc=fc, ec=ec, r=r, lw=lw, z=z, ls=ls)
    return C.text(x + w / 2, y + h / 2, text, size=size, color=tc, ha="center", va="center", weight=weight, z=z + 1,
                  linespacing=linespacing)


def tomb(C, x, y, w, h, fc=NAVY_T, ec=LINE, lw=.7, z=3):
    """V-JEPA-style module: a block with a round top (encoder / model)."""
    r = w / 2
    t = np.linspace(0, np.pi, 40)
    top = [(x + r + r * np.cos(a), y + h - r + r * .62 * np.sin(a)) for a in t]
    pts = [(x + w, y)] + [(x + w, y + h - r)] + top + [(x, y + h - r), (x, y)]
    C.ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=lw, zorder=z, joinstyle="round"))


def trapezoid(C, x, y, w, h, inset=12, fc=NAVY_T, ec=LINE, lw=.7, z=3):
    """GlucoFM-style encoder: wider at the bottom."""
    C.ax.add_patch(Polygon([(x, y), (x + w, y), (x + w - inset, y + h), (x + inset, y + h)], closed=True, fc=fc, ec=ec,
                           lw=lw, zorder=z, joinstyle="round"))


def badge(C, cx, cy, n, fc=TEAL_D, r=6.0, size=6.2, z=8):
    """Numbered step badge (GlucoFM)."""
    C.ax.add_patch(Circle((cx, cy), r, fc=fc, ec="white", lw=.8, zorder=z))
    C.text(cx, cy - .2, str(n), size=size, color="white", ha="center", va="center", weight="medium", z=z + 1)


def flame(C, cx, cy, s=7, z=9):
    """Small flame: trainable (as in GlucoFM)."""
    outer = np.array([(0, -.5), (.3, -.44), (.44, -.24), (.44, -.02), (.34, .16), (.26, .3), (.28, .52), (.12, .4),
                      (.02, .3), (.0, .56), (-.16, .4), (-.3, .2), (-.42, -.02), (-.44, -.24), (-.3, -.44)]) * s
    inner = np.array([(0, -.43), (.17, -.37), (.22, -.2), (.16, -.04), (.06, .08), (.02, -.02), (-.08, .1),
                      (-.18, -.06), (-.22, -.22), (-.17, -.37)]) * s
    C.ax.add_patch(Polygon(outer + (cx, cy), closed=True, fc=ALMOND, ec=ALMOND_D, lw=.5, zorder=z, joinstyle="round"))
    C.ax.add_patch(Polygon(inner + (cx, cy), closed=True, fc=GOLD, ec="none", zorder=z + 1, joinstyle="round"))


def snow(C, cx, cy, s=6, color=NAVY, z=9):
    """Small snowflake: frozen."""
    for k in range(3):
        a = np.pi / 2 + k * np.pi / 3
        dx, dy = s / 2 * np.cos(a), s / 2 * np.sin(a)
        C.ax.plot([cx - dx, cx + dx], [cy - dy, cy + dy], color=color, lw=.8, zorder=z, solid_capstyle="round")
        for sg in (1, -1):
            px, py = cx + sg * dx * .62, cy + sg * dy * .62
            for b in (a + .6, a - .6):
                C.ax.plot([px, px + sg * s * .16 * np.cos(b)], [py, py + sg * s * .16 * np.sin(b)], color=color,
                          lw=.6, zorder=z, solid_capstyle="round")


def tokens(C, x, y, n, fc, ec, cell=7, gap=1.4, z=4, hl=(), hlc=None):
    """A row of outlined tokens (GlucoFM)."""
    for i in range(n):
        C.ax.add_patch(Rectangle((x + i * (cell + gap), y), cell, cell, fc=hlc if i in hl else fc, ec=ec, lw=.5,
                                 zorder=z))
    return n * (cell + gap) - gap


def key(C, x, y, items, size=5.6, gap=10):
    """Legend row drawn on the canvas: items are (marker, face, edge, label); marker 'o', 'D', 's', '-' or '--'."""
    for mk, face, edge, lab in items:
        if mk in ("-", "--"):
            C.ax.plot([x, x + 11], [y, y], color=edge, lw=1.4, ls="-" if mk == "-" else (0, (2.5, 1.5)), zorder=8)
            x += 14
        else:
            C.ax.plot([x + 3], [y], mk, ms=3.6 if mk != "D" else 3.2, mfc=face, mec=edge, mew=.9, zorder=8)
            x += 8
        t = C.text(x, y, lab, size=size, color=INK2, va="center")
        x += C.width(t) + gap
    return x


def legend(C, y, items, size=5.6, gap=10, cx=None):
    """key() centred on cx (default: the middle of the canvas), without a box."""
    w = -gap
    for mk, _, _, lab in items:
        t = C.text(-999, -999, lab, size=size)
        w += (14 if mk in ("-", "--") else 8) + C.width(t) + gap
        t.remove()
    return key(C, (C.w / 2 if cx is None else cx) - w / 2, y, items, size=size, gap=gap)


# --- teaser helpers ----------------------------------------------------------------------------------------------------
def _rgb(c):
    return np.array(matplotlib.colors.to_rgb(c))


def blend(c0, c1, u):
    return matplotlib.colors.to_hex((1 - u) * _rgb(c0) + u * _rgb(c1))


def stage(C, x, y, w, h, c0, c1, r=10, ec=PANEL_EDGE, lw=.8, z=0):
    """Rounded backdrop with a soft left-to-right gradient, outlined."""
    p = C.box(x, y, w, h, fc="none", ec=ec, r=r, lw=lw, z=z + .5)
    u = np.linspace(0, 1, 256)[None, :, None]
    img = np.repeat((1 - u) * _rgb(c0) + u * _rgb(c1), 2, axis=0)
    im = C.ax.imshow(img, extent=(x, x + w, y, y + h), origin="lower", interpolation="bilinear", zorder=z)
    im.set_clip_path(p)


def glow(C, cx, cy, rx, ry, color, a=.35, z=.2):
    """Soft radial glow behind a component."""
    n = 160
    yy, xx = np.mgrid[-1:1:n * 1j, -1:1:n * 1j]
    img = np.zeros((n, n, 4))
    img[..., :3] = _rgb(color)
    img[..., 3] = np.clip(1 - np.hypot(xx, yy), 0, 1) ** 1.7 * a
    C.ax.imshow(img, extent=(cx - rx, cx + rx, cy - ry, cy + ry), origin="lower", interpolation="bilinear", zorder=z)


def sparkle(C, cx, cy, s, color=GOLD, z=9):
    """Four-point star."""
    t = np.pi / 2 + np.arange(8) * np.pi / 4
    rr = np.where(np.arange(8) % 2 == 0, s, s * .3)
    C.ax.add_patch(Polygon(np.c_[cx + rr * np.cos(t), cy + rr * np.sin(t)], closed=True, fc=color, ec="none", zorder=z))


def gradient_line(ax, x0, x1, y, c0, c1, half=.13, z=2):
    """Horizontal bar in data coordinates (y +- half) whose colour runs smoothly from c0 to c1 (one image, no seams).
    Set the axis limits after calling it."""
    u = np.linspace(0, 1, 128)[None, :, None]
    img = np.repeat((1 - u) * _rgb(c0) + u * _rgb(c1), 2, axis=0)
    ax.imshow(img, extent=(x0, x1, y - half, y + half), aspect="auto", origin="lower", interpolation="bilinear",
              zorder=z)


def finish(fig, small=4.5):
    """The last pass over every figure: no grey text, and a simple black outline on every filled
    component. White cards keep the border they were drawn with (its colour says which route they belong to), and so do
    shapes with a white halo. Parts smaller than `small` points get an outline only if they already had one."""
    import matplotlib.colors as mc
    from matplotlib.collections import PathCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch, Patch
    from matplotlib.spines import Spine
    from matplotlib.text import Text
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    pt = 72 / fig.dpi

    def spread(c):
        r, g, b = mc.to_rgb(c)
        return max(r, g, b) - min(r, g, b)

    def lum(c):
        r, g, b = mc.to_rgb(c)
        return .2126 * r + .7152 * g + .0722 * b

    white = lambda c: lum(c) > .985 and spread(c) < .03

    def outline(p, sized=True):
        fc, ec = p.get_facecolor(), p.get_edgecolor()
        if getattr(p, "_keep_edge", False):
            return                                              # an outline whose colour carries meaning (a loss box)
        if fc[3] < 1 or p.get_alpha() not in (None, 1) or white(fc):
            return                                              # no fill, a translucent wash, or a white card or mask
        has = ec[3] > 0 and p.get_linewidth() > 0
        if has and white(ec):
            return                                              # a white halo around a small mark
        if not has and sized:
            try:
                bb = p.get_window_extent(rend)
            except Exception:
                return
            if min(bb.width, bb.height) * pt < small and max(bb.width, bb.height) * pt < 2 * small:
                return                                          # a small part of an icon
            if p.axes is not None and bb.height >= .97 * p.axes.bbox.height:
                return                                          # a shaded band behind the data, not a component
        p.set_edgecolor(BLACK)
        p.set_linewidth(max(p.get_linewidth(), .55) if has else .55)

    hold = {ax.patch for ax in fig.axes} | {fig.patch}
    for t_ in fig.findobj(Text):
        if not t_.get_text().strip():
            continue
        c = t_.get_color()
        if spread(c) < .17 and lum(c) < .7 and not getattr(t_, "_keep_colour", False):
            t_.set_color(BLACK)                                 # grey, slate or navy ink: black (a title may keep its pistachio)
        if t_.get_bbox_patch() is not None:
            outline(t_.get_bbox_patch(), sized=False)
    for p in fig.findobj(Patch):
        if p in hold or isinstance(p, (Spine, FancyArrowPatch)) or not p.get_visible():
            continue
        outline(p)
    for l in fig.findobj(Line2D):
        if l.get_marker() in (None, "None", "", " ") or not l.get_markersize():
            continue
        try:
            mfc = mc.to_rgba(l.get_markerfacecolor())
        except (ValueError, TypeError):
            continue
        if mfc[3] > 0 and not white(mfc):
            l.set_markeredgecolor(BLACK)
            l.set_markeredgewidth(max(l.get_markeredgewidth(), .55))
    for c in fig.findobj(PathCollection):
        fcs = c.get_facecolor()
        if len(fcs) and all(f_[3] > 0 and not white(f_) for f_ in fcs):
            c.set_edgecolor(BLACK)
            c.set_linewidth(max(float(np.max(c.get_linewidth())) if len(c.get_linewidth()) else 0, .45))
