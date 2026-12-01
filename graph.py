
import matplotlib.pyplot as plt
import numpy as np

# Experiment results
baseline = 81.1
optimized = 46.3
baseline_transfer = 40.066
optimized_transfer = 19.998

speedup = baseline / optimized
improvement = ((baseline - optimized) / baseline) * 100
transfer_improvement = (
    (baseline_transfer - optimized_transfer) / baseline_transfer
) * 100

# Professional dark theme
plt.rcParams.update({
    "font.family": "Segoe UI",
    "font.size": 11
})

fig, ax = plt.subplots(figsize=(13, 7))
fig.patch.set_facecolor("#101827")
ax.set_facecolor("#101827")

# Bars
colors = ["#FF6B6B", "#36D6B5"]
bars = ax.bar(
    ["BASELINE", "OPTIMIZED"],
    [baseline, optimized],
    width=0.52,
    color=colors,
    edgecolor="none",
    zorder=3
)

# Labels above bars
for bar, value in zip(bars, [baseline, optimized]):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 2,
        f"{value:.1f} ms",
        ha="center",
        va="bottom",
        fontsize=16,
        fontweight="bold",
        color="white"
    )

# Highlight improvement
ax.annotate(
    f"{improvement:.1f}% FASTER",
    xy=(1, optimized),
    xytext=(0.5, 72),
    ha="center",
    color="#36D6B5",
    fontsize=15,
    fontweight="bold",
    arrowprops=dict(
        arrowstyle="->",
        color="#36D6B5",
        lw=2
    )
)

# Axis styling
ax.set_ylim(0, 100)
ax.set_ylabel("Execution Time (milliseconds)", color="#CBD5E1", fontsize=12)
ax.set_xticks([0, 1])
ax.set_xticklabels(["BASELINE", "OPTIMIZED"], color="white",
                   fontsize=13, fontweight="bold")

ax.tick_params(axis="y", colors="#CBD5E1")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color("#475569")
ax.spines["bottom"].set_color("#475569")

ax.grid(axis="y", linestyle="--", alpha=0.2, color="white", zorder=0)

# Title
fig.suptitle(
    "GPU PERFORMANCE PROFILING",
    fontsize=23,
    fontweight="bold",
    color="white",
    y=0.96
)

ax.set_title(
    "Baseline vs Optimized Memory Transfer",
    fontsize=13,
    color="#94A3B8",
    pad=18
)

# KPI footer
footer = (
    f"SPEEDUP   {speedup:.2f}x     |     "
    f"TIME REDUCTION   {improvement:.2f}%     |     "
    f"H2D TRANSFER REDUCTION   {transfer_improvement:.2f}%"
)

fig.text(
    0.5, 0.045,
    footer,
    ha="center",
    fontsize=12,
    fontweight="bold",
    color="#36D6B5"
)

plt.tight_layout(rect=[0.04, 0.11, 0.96, 0.91])

plt.savefig(
    "comparison_graph.png",
    dpi=300,
    facecolor=fig.get_facecolor(),
    bbox_inches="tight"
)

print("Professional graph saved: comparison_graph.png")
print(f"Speedup: {speedup:.2f}x")
print(f"Execution improvement: {improvement:.2f}%")
print(f"Transfer improvement: {transfer_improvement:.2f}%")

plt.close()
