"""Journal Fig. 7: source/mask and client-level transfer boundaries."""
import json
import os
from collections import defaultdict

import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch

from paper_plot_style import (C, DATA_DIR, SOURCE_COLORS, panel_label, plt,
                              save, vertical_grid)


with open(os.path.join(DATA_DIR, "fig7_data.json"), encoding="utf-8") as f:
    data = json.load(f)

sources = ["CWRU", "SEU", "SDUST", "HUST"]
masks = data["metadata"]["masks"]
assert masks == ["M", "M_dev", "M3"]
assert len(data["metadata"]["seeds"]) == 10

fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.78),
                         gridspec_kw={"width_ratios": [0.88, 1.35]})

# (a) Source-by-mask gain heatmap.
ax = axes[0]
matrix = np.asarray([
    [data["panel_a_source_mask"][source][mask]["mean_delta_pp"] for mask in masks]
    for source in sources
])
limit = max(3.0, float(np.ceil(np.max(np.abs(matrix)))))
norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
image = ax.imshow(matrix, cmap="RdBu", norm=norm, aspect="auto")
ax.set_xticks(np.arange(len(masks)))
ax.set_xticklabels(["M", r"M$_{dev}$", "M3"])
ax.set_yticks(np.arange(len(sources)))
ax.set_yticklabels(sources)
for row in range(matrix.shape[0]):
    for col in range(matrix.shape[1]):
        value = matrix[row, col]
        color = "white" if abs(value) > 0.48 * limit else C["dark"]
        ax.text(col, row, f"{value:+.1f}", ha="center", va="center",
                fontsize=7.4, color=color, fontweight="bold" if value < 0 else "normal")
cb = fig.colorbar(image, ax=ax, fraction=0.047, pad=0.04)
cb.set_label(r"$\Delta$ unseen F1 (pp)", fontsize=8)
cb.ax.tick_params(labelsize=7)
panel_label(ax, "(a)", x=-0.25)

# (b) Client mean gains with donor/shared-anchor coverage alongside each bar.
ax = axes[1]
client_ids = sorted(data["panel_b_client"], key=lambda s: int(s.replace("Client", "")))
client_source = {}
coverage = defaultdict(list)
for record in data["records"]:
    client_source[record["client"]] = record["source"]
    for diag in record.get("transport_diag") or []:
        coverage[record["client"]].append((float(diag["donors"]), float(diag["min_shared"])))

values = np.asarray([data["panel_b_client"][cid]["mean_delta_pp"] for cid in client_ids])
y = np.arange(len(client_ids))
bar_colors = [SOURCE_COLORS[client_source[cid]] for cid in client_ids]
bars = ax.barh(y, values, color=bar_colors, edgecolor=C["dark"],
               linewidth=0.45, height=0.72, zorder=2)
ax.axvline(0, color=C["dark"], linewidth=0.75, zorder=3)
for boundary in (3.5, 5.5, 8.5):
    ax.axhline(boundary, color=C["mid_gray"], linewidth=0.65, zorder=1)

for yi, cid, value, bar in zip(y, client_ids, values, bars):
    ha = "left" if value >= 0 else "right"
    offset = 0.28 if value >= 0 else -0.28
    ax.text(value + offset, yi, f"{value:+.1f}", ha=ha, va="center", fontsize=6.6)
    entries = coverage[cid]
    donors = np.mean([v[0] for v in entries]) if entries else np.nan
    shared = np.mean([v[1] for v in entries]) if entries else np.nan
    ax.text(23.5, yi, f"d={donors:.1f}, |S|={shared:.1f}",
            ha="left", va="center", fontsize=6.1, color=C["normal"])

ax.set_yticks(y)
ax.set_yticklabels([cid.replace("Client", "C") for cid in client_ids], fontsize=6.8)
ax.set_ylim(len(client_ids) - 0.4, -0.6)
ax.set_xlim(-4.0, 29.0)
ax.set_xlabel(r"Mean $\Delta$ unseen F1 (pp)")
ax.text(0.995, 1.012, r"coverage: donors $d$, shared anchors $|S|$",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=6.4,
        color=C["normal"])
vertical_grid(ax)
panel_label(ax, "(b)", x=-0.17)

legend = [Patch(facecolor=SOURCE_COLORS[s], edgecolor=C["dark"],
                linewidth=0.45, label=s) for s in sources]
fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False,
           bbox_to_anchor=(0.63, 0.005), columnspacing=1.35, handlelength=1.5)
fig.subplots_adjust(left=0.085, right=0.995, top=0.91, bottom=0.205, wspace=0.35)
save(fig, "fig7_negative_transfer")
