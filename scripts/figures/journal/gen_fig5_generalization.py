"""Journal Fig. 5: cross-backbone and fixed-host generalization."""
import json
import os

import numpy as np
from matplotlib.lines import Line2D

from paper_plot_style import C, DATA_DIR, panel_label, plt, save, vertical_grid


with open(os.path.join(DATA_DIR, "fig5_data.json"), encoding="utf-8") as f:
    data = json.load(f)

assert len(data["metadata"]["seeds"]) == 10


def draw_dumbbell(ax, labels, donor, proc, delta, positive, xlim):
    y = np.arange(len(labels))
    for yi, dval, pval, gain, pos in zip(y, donor, proc, delta, positive):
        ax.annotate("", xy=(pval, yi), xytext=(dval, yi),
                    arrowprops={"arrowstyle": "-|>", "color": C["mid_gray"],
                                "linewidth": 1.15, "mutation_scale": 7},
                    zorder=1)
        ax.scatter(dval, yi, s=36, marker="o", color=C["donor"],
                   edgecolor=C["dark"], linewidth=0.45, zorder=3)
        ax.scatter(pval, yi, s=39, marker="D", color=C["procrustes"],
                   edgecolor=C["dark"], linewidth=0.45, zorder=3)
        ax.text(dval, yi + 0.22, f"{dval:.3f}", ha="center", va="center", fontsize=6.6)
        ax.text(pval, yi - 0.22, f"{pval:.3f}", ha="center", va="center", fontsize=6.6)
        ax.text(xlim[1] - 0.004, yi, f"{gain:+.2f} pp  ({pos}/10)",
                ha="right", va="center", fontsize=6.8, color=C["procrustes"])
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_xlim(*xlim)
    ax.set_xlabel("Unseen source-macro F1")
    vertical_grid(ax)


fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.65),
                         gridspec_kw={"width_ratios": [0.95, 1.08]})

# (a) Backbone transfer.
keys = ["smallcnn", "resnet1d", "transformer1d"]
labels = ["SmallCNN", "ResNet1D", "Transformer1D"]
blocks = data["panel_a_backbone"]
donor = np.asarray([blocks[k]["donor"]["mean"]["unseen"] for k in keys])
proc = np.asarray([blocks[k]["procrustes"]["mean"]["unseen"] for k in keys])
delta = np.asarray([blocks[k]["delta_pp"]["unseen"] for k in keys])
positive = np.asarray([blocks[k]["positive_seeds"]["unseen"] for k in keys])
assert np.allclose(100 * (proc - donor), delta)
draw_dumbbell(axes[0], labels, donor, proc, delta, positive, (0.54, 0.83))
panel_label(axes[0], "(a)", x=-0.18)

# (b) Fixed hosts only; old base/Combo checkpoints are intentionally excluded.
keys = ["fixed-base", "fixed-Combo", "fedproto_gbn", "fedtgp_gbn"]
labels = ["Fixed-base", "Fixed-Combo", "FedProto+GB", "FedTGP+GB"]
blocks = data["panel_b_host"]
donor = np.asarray([blocks[k]["donor"]["unseen"] for k in keys])
proc = np.asarray([blocks[k]["procrustes"]["unseen"] for k in keys])
delta = np.asarray([blocks[k]["delta_pp"]["unseen"] for k in keys])
positive = np.asarray([blocks[k]["positive_seeds"]["unseen"] for k in keys])
assert np.allclose(100 * (proc - donor), delta)
draw_dumbbell(axes[1], labels, donor, proc, delta, positive, (0.54, 0.83))
panel_label(axes[1], "(b)", x=-0.18)

legend = [
    Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=C["donor"],
           markeredgecolor=C["dark"], markersize=5.5, label="Donor"),
    Line2D([0], [0], marker="D", linestyle="none", markerfacecolor=C["procrustes"],
           markeredgecolor=C["dark"], markersize=5.2, label="Procrustes+ADPR"),
]
fig.legend(handles=legend, loc="lower center", ncol=2, frameon=False,
           bbox_to_anchor=(0.5, 0.008), columnspacing=2.0)
fig.subplots_adjust(left=0.125, right=0.995, top=0.90, bottom=0.245, wspace=0.35)
save(fig, "fig5_generalization")
