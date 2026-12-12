"""Shared publication style for FedCoSP figures."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox

STYLE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(STYLE_DIR)))
FIG_DIR = os.path.join(REPO, "figures", "conference")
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
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    "axes.grid": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "text.usetex": False,
    "mathtext.fontset": "stix",
    # Keep text editable/searchable and embed TrueType fonts in vector output.
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

# Color-blind-friendly, consistent across all panels.
C = {
    "donor": "#D55E00",
    "procrustes": "#0072B2",
    "seen": "#5B5B5B",
    "unseen": "#009E73",
    "target": "#0072B2",
    "donor_client": "#D55E00",
    "shared": "#56B4E9",
    "transport": "#009E73",
    "head": "#CC79A7",
    "normal": "#7F7F7F",
    "light_gray": "#E6E6E6",
    "mid_gray": "#BDBDBD",
    "dark": "#222222",
}


def save(fig, name, *, tight=True):
    os.makedirs(FIG_DIR, exist_ok=True)
    save_kwargs = {}
    if not tight:
        width, height = fig.get_size_inches()
        # Preserve the requested publication canvas instead of letting the
        # global tight-bbox setting trim a few millimetres from the page.
        save_kwargs = {
            "bbox_inches": Bbox.from_bounds(0, 0, width, height),
            "pad_inches": 0,
        }
    for ext in ("pdf", "svg", "png"):
        path = os.path.join(FIG_DIR, "%s.%s" % (name, ext))
        fig.savefig(path, format=ext, **save_kwargs)
    print("saved", name)
