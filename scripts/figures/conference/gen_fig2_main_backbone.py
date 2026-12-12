"""Generate conference Fig. 2 from the frozen per-seed result JSON.

Panel (a) compares the official FedSC+GB baseline with the full method.
Panel (b) uses the analysis-script donor consistently for all backbones.
"""
import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_plot_style import C, DATA_DIR, save

with open(os.path.join(DATA_DIR, "fig2_data.json"), encoding="utf-8") as f:
    d = json.load(f)


def add_value_labels(ax, bars, offset):
    """Place compact values above bars without touching delta annotations."""
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + offset,
                f"{h:.3f}", ha="center", va="bottom", fontsize=7.3,
                color=C["dark"], clip_on=False)


def add_delta_bracket(ax, left_bar, right_bar, delta, pad, text_pad):
    """Draw a small comparison bracket and its percentage-point gain."""
    x1 = left_bar.get_x() + left_bar.get_width() / 2.0
    x2 = right_bar.get_x() + right_bar.get_width() / 2.0
    y = max(left_bar.get_height(), right_bar.get_height()) + pad
    tick = 0.004
    ax.plot([x1, x1, x2, x2], [y - tick, y, y, y - tick],
            color=C["mid_gray"], linewidth=0.8, clip_on=False)
    ax.text((x1 + x2) / 2.0, y + text_pad, f"+{delta:.2f} pp",
            ha="center", va="bottom", fontsize=7.5,
            color=C["procrustes"], fontweight="bold", clip_on=False)


panel_a = d["panel_a_main"]
main_base = np.array([panel_a["fedsc_gbn"]["mean"][k]
                      for k in ("all", "seen", "unseen")])
main_proc = np.array([panel_a["procrustes_adpr"]["mean"][k]
                      for k in ("all", "seen", "unseen")])
main_delta = np.array([panel_a["delta_pp"][k]
                       for k in ("all", "seen", "unseen")])

panel_b = d["panel_b_backbone_unseen"]
backbone_keys = ("smallcnn", "resnet1d", "transformer1d")
backbone_names = ("SmallCNN", "ResNet1D", "Transformer1D")
bb_donor = np.array([panel_b[k]["donor"]["mean"]["unseen"]
                     for k in backbone_keys])
bb_proc = np.array([panel_b[k]["procrustes"]["mean"]["unseen"]
                    for k in backbone_keys])
bb_delta = np.array([panel_b[k]["delta_pp"]["unseen"]
                     for k in backbone_keys])

# Guard against accidentally mixing the official main baseline and analysis donor.
assert abs(main_base[2] - 0.7058458333333334) < 1e-10
assert abs(bb_donor[0] - 0.7073136122160912) < 1e-10

fig, axes = plt.subplots(
    1, 2, figsize=(7.16, 2.62),
    gridspec_kw={"width_ratios": [1.0, 1.17]}
)

# (a) FedSC+GB main result
ax = axes[0]
x = np.arange(3)
w = 0.32
b1 = ax.bar(x - w / 2, main_base, w, color=C["donor"],
            edgecolor=C["dark"], linewidth=0.55, hatch="///")
b2 = ax.bar(x + w / 2, main_proc, w, color=C["procrustes"],
            edgecolor=C["dark"], linewidth=0.55)
add_value_labels(ax, b1, 0.006)
add_value_labels(ax, b2, 0.006)
for i, delta in enumerate(main_delta):
    add_delta_bracket(ax, b1[i], b2[i], delta, pad=0.04, text_pad=0.003)
ax.set_xticks(x)
ax.set_xticklabels(["All", "Seen", "Unseen"])
ax.set_ylim(0.62, 0.985)
ax.set_ylabel("Source-macro F1")
ax.set_yticks(np.arange(0.65, 1.00, 0.05))
ax.text(-0.16, 1.025, "(a)", transform=ax.transAxes,
        fontsize=10, fontweight="bold")

# (b) Cross-backbone unseen
ax = axes[1]
x = np.arange(3)
w = 0.32
b1 = ax.bar(x - w / 2, bb_donor, w, color=C["donor"],
            edgecolor=C["dark"], linewidth=0.55, hatch="///")
b2 = ax.bar(x + w / 2, bb_proc, w, color=C["procrustes"],
            edgecolor=C["dark"], linewidth=0.55)
add_value_labels(ax, b1, 0.008)
add_value_labels(ax, b2, 0.008)
for i, delta in enumerate(bb_delta):
    add_delta_bracket(ax, b1[i], b2[i], delta, pad=0.04, text_pad=0.004)
ax.set_xticks(x)
ax.set_xticklabels([f"{name}" for name in backbone_names])
ax.set_ylim(0.50, 0.855)
ax.set_yticks(np.arange(0.50, 0.86, 0.05))
ax.set_ylabel("Unseen source-macro F1")
ax.text(-0.13, 1.025, "(b)", transform=ax.transAxes,
        fontsize=10, fontweight="bold")
# ax.text(0.98, 0.965, "10/10 seeds positive",
#         transform=ax.transAxes, ha="right", va="top", fontsize=7,
#         color=C["seen"],
#         bbox={"boxstyle": "round,pad=0.2", "facecolor": "white",
#               "edgecolor": C["mid_gray"], "linewidth": 0.6})

# Shared visual semantics for both panels; panel-specific names are stated in caption.
legend_handles = [
    Patch(facecolor=C["donor"], edgecolor=C["dark"], linewidth=0.55,
          hatch="///", label="Baseline / donor"),
    Patch(facecolor=C["procrustes"], edgecolor=C["dark"], linewidth=0.55,
          label="With Procrustes transport"),
]
fig.legend(handles=legend_handles, loc="lower center", ncol=2,
           frameon=False, bbox_to_anchor=(0.5, 0.1),
           handlelength=1.7, columnspacing=2.2)

fig.subplots_adjust(left=0.085, right=0.995, top=0.90, bottom=0.27,
                    wspace=0.34)
save(fig, "fig2_main_backbone", tight=False)
