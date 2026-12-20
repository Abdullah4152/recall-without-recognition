"""Figure on full fine-tuning (Gemma 3 4B). Reads numbers_dose.json (run training_amount.py first).

    python src/make_fig_dose.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "results"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402
import figkit as fk  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

D = json.loads((P / "numbers_dose.json").read_text(encoding="utf-8"))["dose"]
fs.setup(6.8)
plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Google Sans"})
fig = plt.figure(figsize=(6.5, 2.3))
C = fk.Canvas(fig)
H = C.h
VD, OD = "#5b3fa8", "#a65f0f"
C.box(4, 4, 392, H - 8, fc=fs.PANEL, r=9, z=0)
C.box(404, 4, 242, H - 8, fc=fs.PANEL, r=9, z=0)
C.title(14, H - 20, "a", "All weights trained: recall comes, checking does not")
C.title(414, H - 20, "b", "A rate that is too high breaks the model")
LINES = [("known", "verify: well-known facts", fs.TEAL, fs.TEAL_D), ("recall", "recall, new wording", fs.VIOLET, VD), ("taught", "verify: taught facts", fs.ORANGE, OD)]
w, h = 150, H - 92
for i, (k, lab) in enumerate((("full2e-06_t6", "6 tellings per person"), ("full2e-06_t30", "30 tellings per person"))):
    ax = C.axes_at(38 + i * 180, 36, w, h)
    ax.axhline(.5, color=fs.TEXT2, lw=.8, ls=(0, (2, 1.5)), zorder=1)
    for key, _, col, dark in LINES:
        Y = np.array([D[f"{k}_seed{s}"][key] for s in (1, 2, 3)], float)
        for y in Y:
            ax.plot(range(11), y, color=col, lw=.7, alpha=.45, zorder=2)
        ax.plot(range(11), Y.mean(0), color=dark, lw=1.7, zorder=4, marker="o", ms=2.6)
    ax.set_xlim(-.3, 10.3), ax.set_ylim(-.03, 1.06), ax.set_xticks([0, 2, 4, 6, 8, 10]), ax.set_yticks([0, .5, 1]), ax.set_yticklabels(["0", ".5", "1"])
    fs.clean(ax, grid="y")
    C.text(38 + i * 180 + w / 2, H - 51, lab, size=6.4, ha="center", weight="medium")
    C.text(38 + i * 180 + w / 2, 12, "passes over the training data", size=6.0, ha="center", color=fs.TEXT2)
for x, (key, lab, col, dark) in zip((14, 128, 234), LINES):
    C.ax.plot([x, x + 11], [H - 33, H - 33], color=dark, lw=1.8, solid_capstyle="round", zorder=7)
    C.text(x + 15, H - 35, lab, size=5.8, color=dark)
ax = C.axes_at(438, 36, 198, h)
ax.axhline(.5, color=fs.TEXT2, lw=.8, ls=(0, (2, 1.5)), zorder=1)
RATES = [("full_t6_seed1", "2e-5"), ("full1e-05_t6_seed1", "1e-5"), ("full5e-06_t6_seed1", "5e-6"), ("full2e-06_t6_seed1", "2e-6")]
for x, (k, lab) in enumerate(RATES):
    for (key, _, col, dark), dx in zip(LINES, (-.27, 0, .27)):
        v = D[k][key][-1]
        ax.bar(x + dx, v, width=.24, color=col, lw=0, zorder=3)
        ax.text(x + dx, v + .025, f"{v:.2f}".replace("0.", ".") if v < .995 else "1", ha="center", fontsize=5.2, color=dark, zorder=5)
ax.set_xlim(-.55, 3.55), ax.set_ylim(0, 1.12), ax.set_xticks(range(4)), ax.set_yticks([0, .5, 1]), ax.set_yticklabels(["0", ".5", "1"])
ax.set_xticklabels([r"$2\times10^{-5}$", r"$1\times10^{-5}$", r"$5\times10^{-6}$", r"$2\times10^{-6}$"], fontsize=5.8)
fs.clean(ax, grid="y")
C.text(414, H - 35, "after ten passes, one seed, 6 tellings", size=5.7, color=fs.TEXT2)
C.text(537, 12, "learning rate", size=6.0, ha="center", color=fs.TEXT2)
fig.savefig(P / "figures" / "fig_dose.pdf")
fig.savefig(P / "figures" / "fig_dose.png", dpi=250)
