"""Shared publication style for the FedCoSP journal figures."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox


STYLE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(STYLE_DIR)))
FIG_DIR = os.path.join(REPO, "figures", "journal")
JOURNAL_DIR = FIG_DIR
FIGURES_DIR = os.path.join(REPO, "figures")
DATA_DIR = os.path.join(FIGURES_DIR, "data")

matplotlib.rcParams.update({
    "font.size": 9,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    "axes.grid": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "text.usetex": False,
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

# Same semantic palette as the conference figures.
C = {
    "donor": "#D55E00",
    "procrustes": "#0072B2",
    "shared": "#56B4E9",
    "transport": "#009E73",
    "head": "#CC79A7",
    "normal": "#7F7F7F",
    "light_gray": "#E6E6E6",
    "mid_gray": "#BDBDBD",
    "dark": "#222222",
    "negative": "#B2182B",
}

SOURCE_COLORS = {
    "CWRU": C["shared"],
    "SEU": C["donor"],
    "SDUST": C["transport"],
    "HUST": C["procrustes"],
}


def panel_label(ax, label, x=-0.15, y=1.025):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=10,
            fontweight="bold", ha="left", va="bottom")


def horizontal_grid(ax):
    ax.yaxis.grid(True, color=C["light_gray"], linewidth=0.55, zorder=0)


def vertical_grid(ax):
    ax.xaxis.grid(True, color=C["light_gray"], linewidth=0.55, zorder=0)


def save(fig, name, *, tight=False):
    """Save PDF/SVG/PNG while preserving an exact publication canvas."""
    os.makedirs(JOURNAL_DIR, exist_ok=True)
    kwargs = {}
    if not tight:
        width, height = fig.get_size_inches()
        kwargs = {
            "bbox_inches": Bbox.from_bounds(0, 0, width, height),
            "pad_inches": 0,
        }
    for ext in ("pdf", "svg", "png"):
        path = os.path.join(JOURNAL_DIR, f"{name}.{ext}")
        fig.savefig(path, format=ext, **kwargs)
    print("saved", name)
