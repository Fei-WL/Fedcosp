"""Journal Fig. 9: communication and deployment cost."""
import json
import os

import numpy as np

from paper_plot_style import C, DATA_DIR, panel_label, plt, save


with open(os.path.join(DATA_DIR, "fig9_data.json"), encoding="utf-8") as f:
    data = json.load(f)

comm = data["communication"]
server = data["server"]
inference = data["inference"]
fl_round = data["fl_round"]
relative = data["relative"]

assert data["metadata"]["num_clients"] == len(comm["upload_bytes_by_client"])
assert np.isclose(comm["upload_bytes_per_client"] / comm["shared_model_bytes_per_client"],
                  comm["prototype_over_shared_model_ratio"])
assert np.isclose(comm["upload_bytes_per_client"] / comm["full_model_bytes_per_client"],
                  comm["prototype_over_full_model_ratio"])
assert fl_round["seconds_mean"] is not None

fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.65),
                         gridspec_kw={"width_ratios": [0.92, 1.18]})

# (a) Per-client communication payload.
ax = axes[0]
comm_kib = np.asarray([
    comm["upload_bytes_per_client"],
    comm["shared_model_bytes_per_client"],
    comm["full_model_bytes_per_client"],
]) / 1024.0
labels = ["Class\nprototypes", "Federated\nshared state", "Full client\nmodel"]
colors = [C["transport"], C["light_gray"], C["mid_gray"]]
hatches = ["xx", "///", "\\\\"]
bars = ax.bar(np.arange(3), comm_kib, width=0.62, color=colors,
              edgecolor=C["dark"], linewidth=0.55, zorder=2)
for bar, hatch in zip(bars, hatches):
    bar.set_hatch(hatch)
for bar, value in zip(bars, comm_kib):
    ax.text(bar.get_x() + bar.get_width() / 2, value * 1.18,
            f"{value:.1f} KiB", ha="center", va="bottom", fontsize=7.1)
ratios = [None,
          comm["shared_model_bytes_per_client"] / comm["upload_bytes_per_client"],
          comm["full_model_bytes_per_client"] / comm["upload_bytes_per_client"]]
for idx in (1, 2):
    ax.text(idx, comm_kib[idx] * 1.95, f"{ratios[idx]:.1f}$\times$ larger",
            ha="center", va="center", fontsize=6.8, color=C["normal"])
ax.text(0, 12.0,
        f"{comm['per_class_bytes']} B/class\n"
        f"{min(comm['upload_bytes_by_client'].values())/1024:.1f}--"
        f"{max(comm['upload_bytes_by_client'].values())/1024:.1f} KiB/client",
        ha="center", va="bottom", fontsize=6.8,
        color=C["normal"])
ax.set_yscale("log")
ax.set_ylim(1.0, 1000.0)
ax.set_ylabel("Per-client upload (KiB, log scale)")
ax.set_xticks(np.arange(3))
ax.set_xticklabels(labels, fontsize=7.2)
ax.yaxis.grid(True, which="major", color=C["light_gray"], linewidth=0.55, zorder=0)
panel_label(ax, "(a)", x=-0.19)

# (b) Closed-form server and inference latency versus one FL round.
ax = axes[1]
latency_ms = np.asarray([
    inference["prototype_matching_ms_per_batch64"],
    server["svd_ms_mean"],
    server["transport_total_ms"],
    1000.0 * fl_round["seconds_mean"],
])
labels = ["Prototype match\n(batch 64)", "One donor-pair\nSVD",
          f"All transports\n({server['transport_episodes']} episodes)",
          "One FL\nround"]
colors = [C["head"], C["shared"], C["procrustes"], C["normal"]]
hatches = ["xx", "///", "", "\\\\"]
bars = ax.bar(np.arange(4), latency_ms, width=0.64, color=colors,
              edgecolor=C["dark"], linewidth=0.55, zorder=2)
for bar, hatch in zip(bars, hatches):
    bar.set_hatch(hatch)
display = [f"{latency_ms[0]:.3f} ms",
           f"{latency_ms[1]:.2f} ms\n(p95 {server['svd_ms_p95']:.2f})",
           f"{latency_ms[2]:.0f} ms",
           f"{fl_round['seconds_mean']:.2f} s"]
for bar, value, label in zip(bars, latency_ms, display):
    ax.text(bar.get_x() + bar.get_width() / 2, value * 1.25, label,
            ha="center", va="bottom", fontsize=6.8)
ax.text(2, latency_ms[2] * 4.2,
        f"{100 * relative['server_transport_over_one_fl_round']:.2f}% of one FL round",
        ha="center", va="bottom", fontsize=7.0, color=C["procrustes"],
        fontweight="bold")
ax.set_yscale("log")
ax.set_ylim(0.05, 30000.0)
ax.set_ylabel("Latency (ms, log scale)")
ax.set_xticks(np.arange(4))
ax.set_xticklabels(labels, fontsize=7.0)
ax.yaxis.grid(True, which="major", color=C["light_gray"], linewidth=0.55, zorder=0)
panel_label(ax, "(b)", x=-0.16)

fig.subplots_adjust(left=0.083, right=0.995, top=0.90, bottom=0.25, wspace=0.35)
save(fig, "fig9_cost")
