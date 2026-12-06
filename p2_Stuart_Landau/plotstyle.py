"""Shared figure style for project 2. Imported by every run_*.py script.

Palette slots are fixed and assigned in order, never cycled -- the same colour
means the same thing in every figure in this project. Every series also carries
a second encoding (linestyle or marker) so the figures survive greyscale
printing and colour-vision deficiency, which also discharges the low-contrast
warning on the orange and aqua slots against a white background.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")           # no display needed; write straight to PNG
import matplotlib.pyplot as plt

# validated categorical palette, light surface, fixed order
BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
SERIES = (BLUE, ORANGE, AQUA, RED)

TEXT = "#191919"
MUTED = "#666666"
GRID = "#e4e4e4"

FIGDIR = Path(__file__).resolve().parent / "figures"


def apply_style():
    plt.rcParams.update({
        "figure.dpi": 130,
        "savefig.dpi": 130,
        "savefig.bbox": "tight",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.labelcolor": TEXT,
        "axes.edgecolor": MUTED,
        "axes.linewidth": 0.8,
        "axes.titlelocation": "left",
        "axes.titlepad": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.alpha": 1.0,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "lines.linewidth": 2.0,
        "lines.markersize": 4.5,
        "lines.solid_capstyle": "round",
    })


def save(fig, name):
    FIGDIR.mkdir(exist_ok=True)
    path = FIGDIR / name
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")
    return path
