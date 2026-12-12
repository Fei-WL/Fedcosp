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


def add_bar_labels(ax, bars):
    for bar in bars:
        value = bar.get_height()
        center = bar.get_x() + bar.get_width() / 2
        ax.annotate(f"{value:.3f}", (center, value), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=7)


def add_delta_row(ax, positions, deltas):
    # Keep one row aligned with the bar groups, above the plotting area.
    for position, delta in zip(positions, deltas):
        ax.text(position, 1.025, f"{delta:+.2f} pp",
                transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=7.2, fontweight="bold",
                color=C["negative"] if delta < 0 else C["procrustes"])


fig = plt.figure(figsize=(7.16, 2.75))
panels = fig.add_gridspec(
    1, 3, width_ratios=[1.02, 1.18, 0.96],
    left=0.074, right=0.995, top=0.88, bottom=0.25, wspace=0.41,
)
source_panel = panels[1].subgridspec(1, 2, width_ratios=[1, 0.29], wspace=0.10)

# (a) Main all/seen/unseen comparison.
ax = fig.add_subplot(panels[0])
metrics = ["all", "seen", "unseen"]
labels = ["All", "Seen", "Unseen"]
baseline = data["panel_a_main"]["fedsc_gbn"]["mean"]
method = data["panel_a_main"]["procrustes_adpr"]["mean"]
baseline_values = np.asarray([baseline[k] for k in metrics])
method_values = np.asarray([method[k] for k in metrics])
deltas = np.asarray([data["delta_pp"][k] for k in metrics])
assert np.allclose(100 * (method_values - baseline_values), deltas)

x = np.arange(len(metrics))
bar_width = 0.30
bar_offset = 0.235
b1 = ax.bar(x - bar_offset, baseline_values, bar_width, color=C["donor"],
            edgecolor=C["dark"], linewidth=0.55, hatch="///", zorder=2)
b2 = ax.bar(x + bar_offset, method_values, bar_width, color=C["procrustes"],
            edgecolor=C["dark"], linewidth=0.55, zorder=2)
add_bar_labels(ax, b1)
add_bar_labels(ax, b2)
add_delta_row(ax, x, deltas)
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_xlim(-0.5, len(x) - 0.5)
ax.set_ylim(0.62, 0.98)
ax.set_yticks(np.arange(0.65, 0.96, 0.10))
ax.set_ylabel("Source-macro F1")
horizontal_grid(ax)
panel_label(ax, "(a)", x=-0.19)

# (b) Per-source unseen transfer, including the negative SEU result.
ax = fig.add_subplot(source_panel[0])
delta_ax = fig.add_subplot(source_panel[1], sharey=ax)
delta_ax.set_axis_off()
delta_ax.text(0.5, 1.025, r"$\Delta$ (pp)", transform=delta_ax.transAxes,
              ha="center", va="bottom", fontsize=7.2)
sources = ["CWRU", "SEU", "SDUST", "HUST"]
y = np.arange(len(sources))
donor = np.asarray([data["panel_b_source"][s]["donor"]["unseen"] for s in sources])
proc = np.asarray([data["panel_b_source"][s]["procrustes"]["unseen"] for s in sources])
source_delta = np.asarray([
    data["panel_b_source"][s]["delta_pp"]["unseen"] for s in sources
])
assert np.allclose(100 * (proc - donor), source_delta)
for yi, dval, pval, delta in zip(y, donor, proc, source_delta):
    # Stagger the endpoints so both markers remain visible when scores are close.
    donor_y, proc_y = yi + 0.10, yi - 0.10
    ax.plot([dval, pval], [donor_y, proc_y], color=C["mid_gray"], linewidth=1.3, zorder=1)
    ax.scatter(dval, donor_y, s=23, color=C["donor"], edgecolor=C["dark"],
               linewidth=0.45, marker="o", zorder=3)
    ax.scatter(pval, proc_y, s=25, color=C["procrustes"], edgecolor=C["dark"],
               linewidth=0.45, marker="D", zorder=3)
    ax.annotate(f"{dval:.3f}", (dval, donor_y), xytext=(0, -4),
                textcoords="offset points", ha="center", va="top", fontsize=7)
    ax.annotate(f"{pval:.3f}", (pval, proc_y), xytext=(0, 4),
                textcoords="offset points", ha="center", va="bottom", fontsize=7)
    delta_ax.text(0.5, yi, f"{delta:+.2f}", transform=delta_ax.get_yaxis_transform(),
                  ha="center", va="center", fontsize=7.2,
                  color=C["negative"] if delta < 0 else C["procrustes"],
                  fontweight="bold" if delta < 0 else "normal")
ax.set_yticks(y)
ax.set_yticklabels(sources)
ax.set_ylim(len(sources) - 0.5, -0.5)
ax.set_xlim(0.35, 0.96)
ax.set_xlabel("Unseen source-macro F1")
vertical_grid(ax)
panel_label(ax, "(b)", x=-0.18)

# (c) Consistent gains across missing-class masks.
ax = fig.add_subplot(panels[2])
masks = data["metadata"]["masks"]
mask_labels = ["M", r"M$_{dev}$", "M3"]
donor = np.asarray([data["panel_c_mask"][m]["donor"]["unseen"] for m in masks])
proc = np.asarray([data["panel_c_mask"][m]["procrustes"]["unseen"] for m in masks])
mask_delta = np.asarray([data["panel_c_mask"][m]["delta_pp"]["unseen"] for m in masks])
assert np.allclose(100 * (proc - donor), mask_delta)
x = np.arange(len(masks))
b1 = ax.bar(x - bar_offset, donor, bar_width, color=C["donor"],
            edgecolor=C["dark"], linewidth=0.55, hatch="///", zorder=2)
b2 = ax.bar(x + bar_offset, proc, bar_width, color=C["procrustes"],
            edgecolor=C["dark"], linewidth=0.55, zorder=2)
add_bar_labels(ax, b1)
add_bar_labels(ax, b2)
add_delta_row(ax, x, mask_delta)
ax.set_xticks(x)
ax.set_xticklabels(mask_labels)
ax.set_xlim(-0.5, len(x) - 0.5)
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
save(fig, "fig4_main_results")
