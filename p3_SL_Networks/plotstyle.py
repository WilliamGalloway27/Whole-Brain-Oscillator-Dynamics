"""Shared figure style for project 3 (same palette and rules as project 2).

Palette validated with the dataviz validator (light mode): all checks pass,
with a contrast WARN on orange and aqua that is discharged by giving every
series a label and its own marker or line style. Slots are used in this fixed
order and never cycled; red is reserved for analytic / theory overlays.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")                    # write files; no window needed
import matplotlib.pyplot as plt

BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
THEORY = "#ec4647"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e4e4e4"

FIGURES = Path(__file__).resolve().parent / "figures"


def apply():
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "font.size": 10,
        "axes.titlesize": 10.5,
        "axes.labelsize": 10,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT,
        "axes.titlecolor": TEXT,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": TEXT,
        "ytick.labelcolor": TEXT,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "lines.linewidth": 2.0,
        "lines.markersize": 6,
    })


def save(fig, name):
    """Save into p3_SL_Networks/figures/, wherever the script is run from."""
    FIGURES.mkdir(exist_ok=True)
    path = FIGURES / name
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    print(f"saved {path}")
    return path
