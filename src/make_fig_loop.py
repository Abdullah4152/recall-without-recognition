"""Cued recall over six cycles of self-training, five arms, three models.

Run: python src/make_fig_loop.py
Reads results/headline_B.json (from headline.py); writes results/figures/fig_loop.pdf (+ .png) and numbers_loop.json.
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

EXP = ROOT / "results"
OUT = ROOT / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
MODELS = [("gemma-3-4b-it", "Gemma 3 4B"), ("qwen3-8b", "Qwen3 8B"), ("gemma-3-12b-it", "Gemma 3 12B")]
SEEDS = [1, 2, 3]
TWO_WAY = ["yn_stmt_foil", "yn_q_foil", "ab_stmt_foil_lean", "mc2_foil_lean"]
fs.setup(7.0)
numbers = {}
# ---------------------------------------------------------------------------------------------------------------------
# Figure 3: recall over six cycles of self-training
H = json.loads((EXP / "headline_B.json").read_text())
ARMS = [("consolidate", "own recall", fs.BLUE, "-", "o"),
        ("own_prior", "own recall, changes → own best guess", fs.ORANGE, (0, (4, 1.5)), "s"),
        ("other_prior", "own recall, changes → other model’s guess", fs.TEAL, (0, (1, 1.2)), "^"),
        ("rehearsal", "original stories (rehearsal)", fs.GREY, "-", "D"),
        ("anchor", "originals 25% of the time (anchor)", fs.VIOLET, (0, (5, 1.5, 1, 1.5)), "v")]
numbers["loop"] = {}
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.05), sharey=True)
for ax_, (m, title) in zip(axes, MODELS):
    acc = H[m]["accuracy_by_cycle"]
    enc = acc["enc"]["0"]
    numbers["loop"][m] = {"enc": enc}
    for arm, name, c, ls, mk in ARMS:
        yv = [enc] + [acc[arm][str(k)] for k in range(1, 7)]
        numbers["loop"][m][arm] = yv
        ax_.plot(range(7), yv, color=c, lw=1.5, ls=ls, marker=mk, ms=3.0, mew=0, label=name, zorder=3)
    ax_.set_xticks(range(7))
    ax_.set_ylim(0.865, 1.008)
    ax_.set_xlabel("cycle (0 = right after learning)")
    fs.clean(ax_, grid="y")
    ax_.set_title(title, pad=4, fontsize=8)
axes[0].set_ylabel("cued recall")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.53, -0.02), handlelength=2.4, columnspacing=1.5)
fig.subplots_adjust(left=0.075, right=0.995, top=0.88, bottom=0.38, wspace=0.07)
fig.savefig(OUT / "fig_loop.pdf")
fig.savefig(OUT / "fig_loop.png", dpi=220)
plt.close(fig)
(OUT / "numbers_loop.json").write_text(json.dumps(numbers, indent=1))
