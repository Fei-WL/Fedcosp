"""Journal Fig. 4: main, per-source, and per-mask results."""
import json
import os

import numpy as np
from matplotlib.patches import Patch

from paper_plot_style import C, DATA_DIR, horizontal_grid, panel_label, plt, save, vertical_grid


with open(os.path.join(DATA_DIR, "fig4_data.json"), encoding="utf-8") as f:
    data = json.load(f)

assert len(data["metadata"]["seeds"]) == 10
assert data["metadata"]["masks"] == ["M", "M_dev", "M3"]


def add_bar_labels(ax, bars, offset=0.006, x_shift=0.0):
    for bar in bars:
        value = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2 + x_shift, value + offset,
                f"{value:.3f}", ha="center", va="bottom", fontsize=6.8)


def add_delta_bracket(ax, left, right, delta, pad=0.015):
    x1 = left.get_x() + left.get_width() / 2
    x2 = right.get_x() + right.get_width() / 2
    y = max(left.get_height(), right.get_height()) + pad
    tick = 0.004
    ax.plot([x1, x1, x2, x2], [y - tick, y, y, y - tick],
            color=C["mid_gray"], linewidth=0.7, clip_on=False)
    ax.text((x1 + x2) / 2, y + 0.003, f"{delta:+.2f} pp",
            ha="center", va="bottom", fontsize=7.0,
            color=C["procrustes"], fontweight="bold")


fig, axes = plt.subplots(
    1, 3, figsize=(7.16, 2.75),
    gridspec_kw={"width_ratios": [1.02, 1.18, 0.96]},
)

# (a) Main all/seen/unseen comparison.
ax = axes[0]
metrics = ["all", "seen", "unseen"]
labels = ["All", "Seen", "Unseen"]
baseline = data["panel_a_main"]["fedsc_gbn"]["mean"]
method = data["panel_a_main"]["procrustes_adpr"]["mean"]
baseline_values = np.asarray([baseline[k] for k in metrics])
method_values = np.asarray([method[k] for k in metrics])
deltas = np.asarray([data["delta_pp"][k] for k in metrics])
assert np.allclose(100 * (method_values - baseline_values), deltas)

x = np.arange(len(metrics))
width = 0.34
b1 = ax.bar(x - width / 2, baseline_values, width, color=C["donor"],
            edgecolor=C["dark"], linewidth=0.55, hatch="///", zorder=2)
b2 = ax.bar(x + width / 2, method_values, width, color=C["procrustes"],
            edgecolor=C["dark"], linewidth=0.55, zorder=2)
add_bar_labels(ax, b1, offset=0.004, x_shift=-0.025)
add_bar_labels(ax, b2, offset=0.013, x_shift=0.025)
for left, right, delta in zip(b1, b2, deltas):
    add_delta_bracket(ax, left, right, delta, pad=0.024)
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0.62, 0.98)
ax.set_yticks(np.arange(0.65, 0.96, 0.10))
ax.set_ylabel("Source-macro F1")
horizontal_grid(ax)
panel_label(ax, "(a)", x=-0.19)

# (b) Per-source unseen transfer, including the negative SEU result.
ax = axes[1]
sources = ["CWRU", "SEU", "SDUST", "HUST"]
y = np.arange(len(sources))
donor = np.asarray([data["panel_b_source"][s]["donor"]["unseen"] for s in sources])
proc = np.asarray([data["panel_b_source"][s]["procrustes"]["unseen"] for s in sources])
source_delta = np.asarray([
    data["panel_b_source"][s]["delta_pp"]["unseen"] for s in sources
])
assert np.allclose(100 * (proc - donor), source_delta)
for yi, dval, pval, delta in zip(y, donor, proc, source_delta):
    ax.plot([dval, pval], [yi, yi], color=C["mid_gray"], linewidth=1.3, zorder=1)
    ax.scatter(dval, yi, s=30, color=C["donor"], edgecolor=C["dark"],
               linewidth=0.45, marker="o", zorder=3)
    ax.scatter(pval, yi, s=34, color=C["procrustes"], edgecolor=C["dark"],
               linewidth=0.45, marker="D", zorder=3)
    ax.text(dval, yi + 0.23, f"{dval:.3f}", ha="center", va="center", fontsize=6.4)
    ax.text(pval, yi - 0.23, f"{pval:.3f}", ha="center", va="center", fontsize=6.4)
    ax.text(max(dval, pval) + 0.025, yi, f"{delta:+.2f} pp",
            ha="left", va="center", fontsize=6.8,
            color=C["negative"] if delta < 0 else C["procrustes"],
            fontweight="bold" if delta < 0 else "normal")
ax.axvline(0, color=C["dark"], linewidth=0.5)
ax.set_yticks(y)
ax.set_yticklabels(sources)
ax.set_ylim(len(sources) - 0.5, -0.5)
ax.set_xlim(0.35, 0.98)
ax.set_xlabel("Unseen source-macro F1")
vertical_grid(ax)
panel_label(ax, "(b)", x=-0.18)

# (c) Consistent gains across missing-class masks.
ax = axes[2]
masks = data["metadata"]["masks"]
mask_labels = ["M", r"M$_{dev}$", "M3"]
donor = np.asarray([data["panel_c_mask"][m]["donor"]["unseen"] for m in masks])
proc = np.asarray([data["panel_c_mask"][m]["procrustes"]["unseen"] for m in masks])
mask_delta = np.asarray([data["panel_c_mask"][m]["delta_pp"]["unseen"] for m in masks])
assert np.allclose(100 * (proc - donor), mask_delta)
x = np.arange(len(masks))
b1 = ax.bar(x - width / 2, donor, width, color=C["donor"],
            edgecolor=C["dark"], linewidth=0.55, hatch="///", zorder=2)
b2 = ax.bar(x + width / 2, proc, width, color=C["procrustes"],
            edgecolor=C["dark"], linewidth=0.55, zorder=2)
add_bar_labels(ax, b1, offset=0.004)
add_bar_labels(ax, b2, offset=0.004)
for left, right, delta in zip(b1, b2, mask_delta):
    add_delta_bracket(ax, left, right, delta, pad=0.012)
ax.set_xticks(x)
ax.set_xticklabels(mask_labels)
ax.set_ylim(0.66, 0.83)
ax.set_yticks(np.arange(0.68, 0.82, 0.04))
ax.set_ylabel("Unseen source-macro F1")
horizontal_grid(ax)
panel_label(ax, "(c)", x=-0.19)

legend = [
    Patch(facecolor=C["donor"], edgecolor=C["dark"], hatch="///",
          linewidth=0.55, label="FedSC+GB / donor"),
    Patch(facecolor=C["procrustes"], edgecolor=C["dark"],
          linewidth=0.55, label="Procrustes+ADPR"),
]
fig.legend(handles=legend, loc="lower center", ncol=2, frameon=False,
           bbox_to_anchor=(0.5, 0.008), handlelength=1.7, columnspacing=2.0)
fig.subplots_adjust(left=0.074, right=0.995, top=0.90, bottom=0.25, wspace=0.41)
save(fig, "fig4_main_results")
