"""
Shared matplotlib style for every figure in the paper: consistent,
colorblind-validated palette (see dataviz skill: categorical order fixed,
sequential = single blue ramp, diverging = blue<->red with gray midpoint),
clean spines, print-friendly (works in grayscale) font sizes for a
two-column paper.
"""
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

# Fixed categorical order -- one color per class, ALWAYS in this order,
# never re-cycled/re-ranked across figures.
CAT_COLORS = {
    "N": "#2a78d6",  # blue
    "D": "#eb6834",  # orange
    "G": "#1baf7a",  # aqua
    "C": "#eda100",  # yellow
    "A": "#e87ba4",  # magenta
    "H": "#008300",  # green
    "M": "#4a3aa7",  # violet
    "O": "#e34948",  # red
}
CAT_ORDER = list(CAT_COLORS.keys())

MODEL_COLORS = {
    "Monocular\n(baseline)": "#52514e",
    "Bilateral\nConcat": "#86b6ef",
    "BiCA-XNet\n+BCE": "#6da7ec",
    "BiCA-XNet\n+Focal": "#eda100",
    "BiCA-XNet\n+CB-Focal": "#eb6834",
    "BiCA-XNet\n+ASL": "#1baf7a",
    "BiCA-XNet\n+ASL+CEAS\n(proposed)": "#2a78d6",
}

SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]
SEQ_BLUE_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)

DIVERGING = matplotlib.colors.LinearSegmentedColormap.from_list(
    "div_blue_red", ["#0d366b", "#2a78d6", "#f0efec", "#eb6834", "#8a1f1f"]
)

TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
SURFACE = "#ffffff"
GRID = "#e3e2dd"

STATUS = {"good": "#0ca30c", "warning": "#fab219", "serious": "#ec835a", "critical": "#d03b3b"}


def set_pub_style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": TEXT_SECONDARY,
        "axes.labelcolor": TEXT_PRIMARY,
        "text.color": TEXT_PRIMARY,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.family": "DejaVu Sans",
    })


def style_ax(ax):
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)
