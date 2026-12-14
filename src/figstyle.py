"""Shared figure style for both papers: Google Sans (from fonts/, if present; DejaVu Sans otherwise) and the palette of color_palette.png.

Data colours (checked with the dataviz validator, light mode): BLUE, ORANGE and TEAL pass every pair
(colour-blind and normal vision), so any chart uses at most these three for competing series, plus GREY for
baselines. VIOLET and PINK are accents: diagram highlights, or a fourth series that also has its own line style,
marker and direct label (violet and blue are hard to tell apart for deuteranopes).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
FONT_DIR = ROOT / "fonts"          # optional: put Google Sans .ttf files here
for f in sorted(FONT_DIR.glob("*.ttf")):
    font_manager.fontManager.addfont(str(f))

# --- palette (sampled from color_palette.png) ----------------------------------------------------------------------
BLUE, BLUE_T, BLUE_L = "#4a78cf", "#dce6fa", "#9fb6ec"
ORANGE, ORANGE_T, ORANGE_L = "#d07e1e", "#fbead3", "#f2bc7c"
TEAL, TEAL_D, TEAL_T, TEAL_L = "#1f9c80", "#0e7a62", "#d6ece6", "#77c3ab"
VIOLET, VIOLET_T, VIOLET_L = "#8763cf", "#e9e1f8", "#bda8e8"
PINK, PINK_T, PINK_L = "#d9608d", "#fbe1e8", "#f4afc3"
SAND, BROWN = "#e7d9a8", "#d8b48c"
GREY, GREY_L = "#8c8c8c", "#dbdbdb"
TEXT, TEXT2 = "#202124", "#5f6368"
PANEL, PANEL_EDGE, CARD, ARROW = "#f1f0ec", "#d9d6cf", "#ffffff", "#c4c0b6"
GRID = "#e8e6e1"


def setup(base=7.0):
    plt.rcParams.update({
        "font.family": ["Google Sans", "DejaVu Sans"], "font.size": base, "axes.titlesize": base + 0.5, "axes.labelsize": base,
        "xtick.labelsize": base - 0.5, "ytick.labelsize": base - 0.5, "legend.fontsize": base - 0.5,
        "axes.edgecolor": "#b9b6ae", "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "axes.titlecolor": TEXT, "axes.titleweight": "medium", "text.color": TEXT,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "figure.dpi": 150,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "text.hinting": "no_hinting", "text.hinting_factor": 1,
    })


def clean(ax, grid="y"):
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def panel(ax, x, y, w, h, fc=PANEL, ec=None, r=0.025, lw=0.8, z=0):
    """Rounded panel in axes-fraction coordinates (ax with xlim/ylim 0..1)."""
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec or "none", lw=lw,
                       zorder=z, transform=ax.transAxes, mutation_aspect=1)
    ax.add_patch(p)
    return p


def card(ax, x, y, w, h, fc=CARD, ec="#e3e0d9", r=0.015, lw=0.6, z=1):
    return panel(ax, x, y, w, h, fc=fc, ec=ec, r=r, lw=lw, z=z)


def chip(ax, x, y, text, fc, tc=TEXT, size=6.2, pad=0.25, weight="normal", z=3, ha="center"):
    return ax.text(x, y, text, ha=ha, va="center", fontsize=size, color=tc, weight=weight, zorder=z,
                   transform=ax.transAxes,
                   bbox=dict(boxstyle=f"round,pad={pad},rounding_size=0.35", fc=fc, ec="none"))


def arrow(ax, x0, y0, x1, y1, color=ARROW, lw=1.0, style="-|>", ms=6, z=2, rad=0.0):
    a = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=ms, color=color, lw=lw, zorder=z,
                        transform=ax.transAxes, shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}")
    ax.add_patch(a)
    return a


def step(ax, x, y, n, title, size=7.2):
    ax.text(x, y, f"{n}", fontsize=size, color=TEXT, weight="medium", va="center", ha="left", transform=ax.transAxes)
    ax.text(x + 0.022, y, title, fontsize=size, color=TEXT, weight="medium", va="center", ha="left",
            transform=ax.transAxes)


def blank(fig, rect=(0, 0, 1, 1)):
    ax = fig.add_axes(rect)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return ax
