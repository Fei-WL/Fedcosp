"""Journal Fig. 8: alignment-subspace view of real unseen features and prototypes."""
import json
import os

import numpy as np
from matplotlib.lines import Line2D

from paper_plot_style import C, DATA_DIR, panel_label, plt, save


with open(os.path.join(DATA_DIR, "fig8_data.json"), encoding="utf-8") as f:
    data = json.load(f)

x = np.asarray(data["points"]["x"], dtype=float)
y = np.asarray(data["points"]["y"], dtype=float)
points = np.column_stack([x, y])
donor = np.asarray(data["prototypes"]["donor"], dtype=float)
transported = np.asarray(data["prototypes"]["procrustes"], dtype=float)
centroid = np.asarray(data["prototypes"]["test_centroid_analysis_only"], dtype=float)

assert len(points) == data["metadata"]["n_points_plotted"]
assert data["metadata"]["donor_count"] >= 2

all_x = np.concatenate([x, [donor[0], transported[0], centroid[0]]])
all_y = np.concatenate([y, [donor[1], transported[1], centroid[1]]])
x_pad = 0.08 * (all_x.max() - all_x.min())
y_pad = 0.12 * (all_y.max() - all_y.min())
xlim = (all_x.min() - x_pad, all_x.max() + x_pad)
ylim = (all_y.min() - y_pad, all_y.max() + y_pad)

fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.75))


def draw_cloud(ax):
    ax.scatter(x, y, s=17, color=C["mid_gray"], edgecolor="white",
               linewidth=0.25, alpha=0.82, zorder=1)
    ax.scatter(centroid[0], centroid[1], s=52, marker="X", color=C["dark"],
               edgecolor="white", linewidth=0.55, zorder=5)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Aligned subspace dim 1")
    ax.set_ylabel("Aligned subspace dim 2")
    ax.grid(True, color=C["light_gray"], linewidth=0.5, zorder=0)


# (a) Direct donor prototype before transport.
ax = axes[0]
draw_cloud(ax)
ax.plot([donor[0], centroid[0]], [donor[1], centroid[1]], linestyle="--",
        color=C["donor"], linewidth=1.0, alpha=0.75, zorder=2)
ax.scatter(donor[0], donor[1], s=105, marker="^", color=C["donor"],
           edgecolor=C["dark"], linewidth=0.65, zorder=4)
ax.text(0.97, 0.95, f"cosine = {data['cosine']['donor']:.3f}",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white",
              "edgecolor": C["mid_gray"], "linewidth": 0.55})
panel_label(ax, "(a)", x=-0.12)

# (b) Prototype after identity-regularized transport.
ax = axes[1]
draw_cloud(ax)
ax.plot([transported[0], centroid[0]], [transported[1], centroid[1]], linestyle="--",
        color=C["transport"], linewidth=1.0, alpha=0.80, zorder=2)
ax.scatter(transported[0], transported[1], s=150, marker="*", color=C["transport"],
           edgecolor=C["dark"], linewidth=0.65, zorder=4)
ax.text(0.97, 0.95,
        f"cosine = {data['cosine']['procrustes']:.3f}  "
        f"({data['cosine']['gain']:+.3f})",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
        color=C["procrustes"],
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white",
              "edgecolor": C["mid_gray"], "linewidth": 0.55})
panel_label(ax, "(b)", x=-0.12)

legend = [
    Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=C["mid_gray"],
           markeredgecolor="white", markersize=5.5, label="Real unseen test sample"),
    Line2D([0], [0], marker="X", linestyle="none", markerfacecolor=C["dark"],
           markeredgecolor="white", markersize=6.0, label="Target centroid (analysis only)"),
    Line2D([0], [0], marker="^", linestyle="none", markerfacecolor=C["donor"],
           markeredgecolor=C["dark"], markersize=6.5, label="Direct donor prototype"),
    Line2D([0], [0], marker="*", linestyle="none", markerfacecolor=C["transport"],
           markeredgecolor=C["dark"], markersize=8.5, label="Transported prototype"),
]
fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False,
           bbox_to_anchor=(0.5, 0.002), columnspacing=1.15, handletextpad=0.45)
fig.text(0.5, 0.115, "2-D distances to the centroid are preserved; cosine is measured in the 128-D prototype space.",
         ha="center", va="center", fontsize=6.8, color=C["normal"])
fig.subplots_adjust(left=0.073, right=0.995, top=0.91, bottom=0.27, wspace=0.22)
save(fig, "fig8_real_feature_geometry")
