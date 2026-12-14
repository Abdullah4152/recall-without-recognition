"""Drawing kit for diagram-style figures (teasers, schematics), on top of figstyle.

A Canvas is an axes over part of the figure in which 1 unit = 0.01 inch, with equal aspect, so circles stay round and
sizes can be planned in inches. Text sizes are in points (1 pt = 1.39 units).
"""
import numpy as np
from matplotlib.patches import (Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle, Wedge)

import figstyle as fs


class Canvas:
    def __init__(self, fig, rect=(0, 0, 1, 1), z=0):
        self.fig = fig
        W, H = fig.get_size_inches()
        self.ax = fig.add_axes(rect, zorder=z)
        self.w, self.h = W * rect[2] * 100, H * rect[3] * 100
        self.ax.set_xlim(0, self.w)
        self.ax.set_ylim(0, self.h)
        self.ax.set_aspect("equal")
        self.ax.axis("off")
        self.rend = fig.canvas.get_renderer()
        self.rect = rect

    # -- geometry helpers -------------------------------------------------------------------------------------------
    def to_fig(self, x, y):
        """Canvas units -> figure fraction (for placing data axes)."""
        return self.rect[0] + x / self.w * self.rect[2], self.rect[1] + y / self.h * self.rect[3]

    def axes_at(self, x, y, w, h, **kw):
        x0, y0 = self.to_fig(x, y)
        x1, y1 = self.to_fig(x + w, y + h)
        return self.fig.add_axes([x0, y0, x1 - x0, y1 - y0], **kw)

    def width(self, t):
        bb = t.get_window_extent(renderer=self.rend)
        inv = self.ax.transData.inverted()
        (x0, _), (x1, _) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
        return x1 - x0

    # -- primitives -------------------------------------------------------------------------------------------------
    def box(self, x, y, w, h, fc=fs.PANEL, ec=None, r=6, lw=0.8, z=1, ls="-", alpha=1.0):
        p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec or "none", lw=lw,
                           zorder=z, ls=ls, alpha=alpha)
        self.ax.add_patch(p)
        return p

    def text(self, x, y, s, size=7, color=fs.TEXT, ha="left", va="center", weight="normal", style="normal", z=6,
             **kw):
        return self.ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, weight=weight, style=style, zorder=z,
                            **kw)

    def chip(self, x, y, s, fc, tc=fs.TEXT, size=6.2, pad=0.3, weight="normal", ha="center", z=7, ec="none", lw=0.6):
        return self.ax.text(x, y, s, fontsize=size, color=tc, ha=ha, va="center", weight=weight, zorder=z,
                            bbox=dict(boxstyle=f"round,pad={pad},rounding_size=0.45", fc=fc, ec=ec, lw=lw))

    def title(self, x, y, letter, s, color=fs.BLUE, size=8.6):
        """Panel title in the Google-figure style: a dark letter, then the title in colour."""
        t = self.text(x, y, letter, size=size, weight="medium", va="baseline")
        x2 = x + self.width(t) + size * 0.55
        return self.text(x2, y, s, size=size, color=color, va="baseline")

    def arrow(self, x0, y0, x1, y1, color=fs.ARROW, lw=1.0, ms=7, rad=0.0, style="-|>", z=3, ls="-", shrink=0):
        a = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=ms, color=color, lw=lw, zorder=z,
                            shrinkA=shrink, shrinkB=shrink, connectionstyle=f"arc3,rad={rad}", linestyle=ls,
                            capstyle="round", joinstyle="round")
        self.ax.add_patch(a)
        return a

    def path_arrow(self, pts, color=fs.ARROW, lw=1.0, ms=7, z=3, ls="-"):
        """Polyline through pts with an arrow head on the last segment."""
        xs, ys = zip(*pts)
        self.ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=color, lw=lw, zorder=z, ls=ls,
                     solid_capstyle="round", solid_joinstyle="round")
        self.arrow(xs[-2], ys[-2], xs[-1], ys[-1], color=color, lw=lw, ms=ms, z=z)

    # -- rich text ----------------------------------------------------------------------------------------------------
    def rich(self, x, y, segs, size=6.5, va="baseline", z=6):
        """segs: list of (text, style) where style is None or dict(color=, hl=, weight=). Returns the end x."""
        for s, st in segs:
            st = st or {}
            kw = {}
            if st.get("hl"):
                kw["bbox"] = dict(boxstyle="round,pad=0.12,rounding_size=0.25", fc=st["hl"], ec="none")
            t = self.text(x, y, s, size=size, color=st.get("color", fs.TEXT), va=va, weight=st.get("weight", "normal"),
                          style=st.get("style", "normal"), z=z, **kw)
            x += self.width(t)
        return x

    def wrap(self, x, y, segs, width, size=6.3, lead=1.42, z=6, space=0.8):
        """Rich text wrapped to width. Highlighted segments are kept whole. Returns the y of the last baseline."""
        import re
        tokens = []     # (text, style, preceded_by_space)
        prev_space = False
        for s, st in segs:
            if st and st.get("hl"):
                tokens.append((s, st, prev_space))
                prev_space = False
            else:
                for m in re.finditer(r"(\s*)(\S+)", s):
                    tokens.append((m.group(2), st, bool(m.group(1)) or (m.start() == 0 and prev_space)))
                prev_space = s.endswith(" ")
        sp = (self.width(self.text(-999, -999, "a a", size=size)) - self.width(self.text(-999, -999, "aa", size=size)))
        sp *= space
        line_h = size * lead * 100 / 72
        cx, cy = x, y
        first = True
        for wd, st, pre in tokens:
            st = st or {}
            kw = {}
            hl = bool(st.get("hl"))
            if hl:
                kw["bbox"] = dict(boxstyle="round,pad=0.12,rounding_size=0.25", fc=st["hl"], ec="none")
            gap = 0 if first else (sp * (1.5 if hl else 1.0) if pre else (sp * 0.45 if hl else 0))
            t = self.text(cx + gap, cy, wd, size=size, color=st.get("color", fs.TEXT), va="baseline",
                          weight=st.get("weight", "normal"), style=st.get("style", "normal"), z=z, **kw)
            w = self.width(t)
            if cx + gap + w > x + width and not first and pre:
                cx, cy, gap = x, cy - line_h, 0
                t.set_position((cx, cy))
            cx += gap + w
            if hl:
                cx += sp * 0.35
            first = False
        return cy

    # -- icons --------------------------------------------------------------------------------------------------------
    def person(self, cx, cy, s, fc=fs.VIOLET, bg=None, z=4):
        """Avatar: head and shoulders, about s units tall, centred on (cx, cy)."""
        if bg:
            self.ax.add_patch(Circle((cx, cy), s * 0.62, fc=bg, ec="none", zorder=z - 1))
        self.ax.add_patch(Circle((cx, cy + s * 0.14), s * 0.19, fc=fc, ec="none", zorder=z))
        self.ax.add_patch(Wedge((cx, cy - s * 0.42), s * 0.36, 0, 180, fc=fc, ec="none", zorder=z))

    def lm(self, cx, cy, s, z=5):
        """Language-model glyph: a small graph of nodes (blue to violet)."""
        pts = np.array([(-0.32, 0.30), (0.30, 0.36), (-0.40, -0.18), (0.36, -0.10), (0.0, -0.40), (0.02, 0.05)]) * s
        pts += (cx, cy)
        edges = [(0, 1), (0, 2), (1, 3), (2, 4), (3, 4), (0, 5), (1, 5), (2, 5), (3, 5), (4, 5)]
        for i, j in edges:
            self.ax.plot(*zip(pts[i], pts[j]), color="#8fa3d6", lw=0.9, zorder=z, solid_capstyle="round")
        cols = [fs.BLUE, fs.VIOLET, fs.BLUE_L, fs.VIOLET, fs.BLUE, "#6b6fd0"]
        rad = [0.11, 0.13, 0.09, 0.10, 0.10, 0.14]
        for p, c, r in zip(pts, cols, rad):
            self.ax.add_patch(Circle(p, r * s, fc=c, ec="white", lw=0.8, zorder=z + 1))

    def grid(self, x, y, nx, ny, cell, gap=1.2, fc=fs.VIOLET_L, hl=(), hlc=fs.VIOLET, z=4, ec=None):
        for i in range(nx):
            for j in range(ny):
                c = hlc if (i, j) in hl else fc
                self.ax.add_patch(Rectangle((x + i * (cell + gap), y + j * (cell + gap)), cell, cell, fc=c,
                                            ec=ec or "none", lw=0.5, zorder=z))
        return nx * (cell + gap) - gap, ny * (cell + gap) - gap

    def cylinder(self, x, y, w, h, fc=fs.ORANGE_T, ec=fs.ORANGE_L, z=4):
        e = h * 0.16
        self.ax.add_patch(Rectangle((x, y + e / 2), w, h - e, fc=fc, ec="none", zorder=z))
        self.ax.add_patch(Ellipse((x + w / 2, y + e / 2), w, e, fc=fc, ec=ec, lw=0.7, zorder=z))
        self.ax.plot([x, x], [y + e / 2, y + h - e / 2], color=ec, lw=0.7, zorder=z)
        self.ax.plot([x + w, x + w], [y + e / 2, y + h - e / 2], color=ec, lw=0.7, zorder=z)
        self.ax.add_patch(Ellipse((x + w / 2, y + h - e / 2), w, e, fc=fc, ec=ec, lw=0.7, zorder=z + 1))

    def doc(self, x, y, w, h, fc="white", ec="#d6d2c9", fold=None, z=4, lw=0.7):
        f = fold if fold is not None else min(w, h) * 0.22
        self.ax.add_patch(Polygon([(x, y), (x + w, y), (x + w, y + h - f), (x + w - f, y + h), (x, y + h)],
                                  closed=True, fc=fc, ec=ec, lw=lw, zorder=z, joinstyle="round"))
        self.ax.add_patch(Polygon([(x + w - f, y + h), (x + w - f, y + h - f), (x + w, y + h - f)], closed=True,
                                  fc="#ece9e2", ec=ec, lw=lw, zorder=z + 1, joinstyle="round"))

    def doc_lines(self, x, y, w, n, gap=5, color="#d9d5cc", lw=1.4, z=6, last=0.6):
        for i in range(n):
            ww = w * (last if i == n - 1 else 1.0)
            self.ax.plot([x, x + ww], [y - i * gap] * 2, color=color, lw=lw, zorder=z, solid_capstyle="round")

    def bubble(self, x, y, w, h, fc="white", ec="#d6d2c9", tail=None, r=6, z=4, lw=0.7):
        self.box(x, y, w, h, fc=fc, ec=ec, r=r, lw=lw, z=z)
        if tail:
            tx, ty, side = tail     # tip of the tail and the side it leaves from ('left', 'bottom')
            if side == "left":
                base = [(x + 0.6, ty + 4), (x + 0.6, ty - 2)]
            else:
                base = [(tx + 5, y + 0.6), (tx + 11, y + 0.6)]
            self.ax.add_patch(Polygon([base[0], (tx, ty), base[1]], closed=True, fc=fc, ec="none", zorder=z + 1))
            self.ax.plot([base[0][0], tx, base[1][0]], [base[0][1], ty, base[1][1]], color=ec, lw=lw, zorder=z + 1)

    def badge(self, cx, cy, r, kind="check", fc=fs.TEAL, z=8):
        self.ax.add_patch(Circle((cx, cy), r, fc=fc, ec="white", lw=0.8, zorder=z))
        if kind == "check":
            p = np.array([(-0.45, 0.02), (-0.12, -0.32), (0.48, 0.34)]) * r + (cx, cy)
        else:
            p = None
        if p is not None:
            self.ax.plot(p[:, 0], p[:, 1], color="white", lw=1.3, zorder=z + 1, solid_capstyle="round",
                         solid_joinstyle="round")
        else:
            d = 0.36 * r
            self.ax.plot([cx - d, cx + d], [cy - d, cy + d], color="white", lw=1.3, zorder=z + 1,
                         solid_capstyle="round")
            self.ax.plot([cx - d, cx + d], [cy + d, cy - d], color="white", lw=1.3, zorder=z + 1,
                         solid_capstyle="round")

    def head(self, cx, cy, r, fc="#fbf7f1", ec="#b9b1a4", dots=fs.BLUE, z=4, n=19, hl=()):
        """Top view of a head with EEG electrodes."""
        self.ax.add_patch(Polygon([(cx - 0.16 * r, cy + 0.96 * r), (cx, cy + 1.2 * r), (cx + 0.16 * r, cy + 0.96 * r)],
                                  closed=True, fc=fc, ec=ec, lw=0.7, zorder=z))
        for sx in (-1, 1):
            self.ax.add_patch(Ellipse((cx + sx * 0.99 * r, cy), 0.16 * r, 0.36 * r, fc=fc, ec=ec, lw=0.7, zorder=z))
        self.ax.add_patch(Circle((cx, cy), r, fc=fc, ec=ec, lw=0.8, zorder=z + 1))
        rings = [(0.0, 1), (0.36, 6), (0.7, 12)]
        k = 0
        for rr, m in rings:
            for i in range(m):
                a = np.pi / 2 + 2 * np.pi * i / m
                c = fs.PINK if k in hl else dots
                self.ax.add_patch(Circle((cx + rr * r * np.cos(a), cy + rr * r * np.sin(a)), 0.07 * r, fc=c,
                                         ec="white", lw=0.4, zorder=z + 2))
                k += 1

    def wave(self, x, y, w, h, seed=0, color=fs.BLUE, lw=0.7, kind="eeg", n=400, z=5, slow=None, alpha=1.0):
        """Illustrative trace (not data): EEG-like mixture of rhythms plus noise."""
        rng = np.random.default_rng(seed)
        t = np.linspace(0, 1, n)
        if kind == "eeg":
            f = slow or 6.0
            sig = (0.55 * np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) + 0.3 * np.sin(2 * np.pi * 11 * t + 1)
                   + 0.25 * rng.standard_normal(n).cumsum() / np.sqrt(n) * 3 + 0.18 * rng.standard_normal(n))
        else:
            sig = np.sin(2 * np.pi * 3 * t)
        sig = (sig - sig.mean()) / (np.abs(sig).max() + 1e-9)
        self.ax.plot(x + t * w, y + sig * h / 2, color=color, lw=lw, zorder=z, alpha=alpha,
                     solid_joinstyle="round")
