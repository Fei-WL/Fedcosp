"""Journal Fig. 6: identity regularization and readout attribution."""
import json
import os

import numpy as np

from paper_plot_style import C, DATA_DIR, horizontal_grid, panel_label, plt, save


def alpha_key(value):
    return f"{value:g}"


with open(os.path.join(DATA_DIR, "fig3_data.json"), encoding="utf-8") as f:
    data = json.load(f)

alpha_block = data["panel_a_alpha"]
alpha_values = np.asarray(alpha_block["alpha_values"], dtype=float)
all_values = np.asarray([
    alpha_block["variants"][alpha_key(a)]["mean"]["all"] for a in alpha_values
])
unseen_values = np.asarray([
    alpha_block["variants"][alpha_key(a)]["mean"]["unseen"] for a in alpha_values
])

readout_block = data["panel_b_readout"]
order = ["donor_adpr", "procrustes_adpr", "fixed_donor_threshold", "pure_prototype"]
readout = np.asarray([
    readout_block["variants"][name]["mean"]["unseen"] for name in order
])
delta = np.asarray([readout_block["delta_vs_procrustes_pp"][name] for name in order])

assert alpha_values.tolist() == [0.0, 0.1, 0.5, 1.0, 5.0, 10.0]
assert len(data["metadata"]["seeds"]) == 10
assert np.allclose(100 * (readout - readout[1]), delta)

fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.65),
                         gridspec_kw={"width_ratios": [1.05, 1.0]})

# (a) Alpha sensitivity.
ax = axes[0]
x = np.arange(len(alpha_values))
ax.axvspan(0.5, 3.5, color=C["shared"], alpha=0.16, linewidth=0, zorder=0)
ax.plot(x, all_values, color=C["donor"], linestyle="--", marker="s",
        markersize=4.1, markerfacecolor="white", markeredgewidth=0.9,
        linewidth=1.35, label="All", zorder=3)
ax.plot(x, unseen_values, color=C["procrustes"], linestyle="-", marker="o",
        markersize=4.3, linewidth=1.55, label="Unseen", zorder=4)
ax.set_xticks(x)
ax.set_xticklabels([alpha_key(a) for a in alpha_values])
ax.set_xlabel(r"Identity regularization $\alpha$")
ax.set_ylabel("Source-macro F1")
ax.set_xlim(-0.22, len(x) - 0.72)
ax.set_ylim(0.50, 0.92)
ax.set_yticks(np.arange(0.50, 0.91, 0.10))
horizontal_grid(ax)
ax.annotate(r"$\alpha=0$ collapse", xy=(0, unseen_values[0]), xytext=(0.48, 0.59),
            fontsize=7.3, ha="left", va="bottom",
            arrowprops={"arrowstyle": "->", "color": C["mid_gray"],
                        "linewidth": 0.75})
ax.text(2.0, 0.535, r"stable plateau: $\alpha\in[0.1,1]$",
        ha="center", va="center", fontsize=7.3, color=C["procrustes"])
ax.text(0.985, 0.745, r"$\alpha\!\to\!\infty:\ R\!\to\!I$",
        transform=ax.transAxes, ha="right", va="center", fontsize=7.1,
        color=C["normal"])
ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(0.985, 0.055),
          borderaxespad=0, handlelength=1.8, labelspacing=0.25)
panel_label(ax, "(a)", x=-0.17)

# (b) Readout attribution.
ax = axes[1]
x = np.arange(len(order))
colors = [C["donor"], C["procrustes"], C["head"], C["transport"]]
hatches = ["///", "", "\\\\", "xx"]
bars = ax.bar(x, readout, width=0.64, color=colors, edgecolor=C["dark"],
              linewidth=0.55, zorder=2)
for bar, hatch in zip(bars, hatches):
    bar.set_hatch(hatch)
bars[1].set_linewidth(1.15)
for idx, (bar, value, change) in enumerate(zip(bars, readout, delta)):
    center = bar.get_x() + bar.get_width() / 2
    ax.text(center, value + 0.005, f"{value:.3f}", ha="center", va="bottom", fontsize=7.4)
    label = "Full method" if idx == 1 else f"{change:+.2f} pp"
    ax.text(center, value + 0.030, label, ha="center", va="bottom", fontsize=7.1,
            fontweight="bold" if idx == 1 else "normal",
            color=C["procrustes"] if idx == 1 else C["normal"])
ax.set_xticks(x)
ax.set_xticklabels(["Donor\n+ ADPR", "Proc.\n+ ADPR",
                    "Proc.\n+ fixed donor\nthreshold",
                    "Proc.\n+ prototype\nonly"], fontsize=7.2)
ax.set_ylabel("Unseen source-macro F1")
ax.set_ylim(0.60, 0.82)
ax.set_yticks(np.arange(0.60, 0.81, 0.05))
horizontal_grid(ax)
panel_label(ax, "(b)", x=-0.17)

fig.subplots_adjust(left=0.083, right=0.995, top=0.91, bottom=0.27, wspace=0.34)
save(fig, "fig6_alpha_readout")
