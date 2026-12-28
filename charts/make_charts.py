import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.2,
    "axes.titlesize": 12.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "axes.edgecolor": "#CCCCCC",
    "axes.linewidth": 0.9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "grid.color": "#E6E6E6",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
})

C_GRAY = "#7F8C8D"
C_BLUE = "#2B6CB0"
C_ORANGE = "#DD6B20"
C_TEAL = "#2C7A7B"
C_GREEN = "#2F855A"
C_RED = "#C53030"
C_LIGHT = "#CBD5E0"

# ==============================================================================
# CHART 1: L4 Memory — Hand Math vs. Measured Peak Used vs. PyTorch Reserved
# ==============================================================================
fig, ax = plt.subplots(figsize=(9.6, 5.2), dpi=200)

labels = [
    "Qwen3-1.7B\n1 user x 256 tok",
    "Qwen3-1.7B\n32 users x 2048 tok",
    "Qwen3-4B\n1 user x 256 tok",
    "Qwen3-4B\n32 users x 2048 tok\n(OOM)",
]
guess = [3.23, 10.20, 7.53, 16.49]
peak = [3.25, 13.49, 7.61, 17.87]
reserved = [3.27, 14.78, 7.63, 20.63]

x = np.arange(len(labels))
w = 0.25

b1 = ax.bar(x - w, guess, width=w, label="Hand math (Weights + KV)", color=C_GRAY, zorder=3)
b2 = ax.bar(x, peak, width=w, label="Measured peak allocated", color=C_BLUE, zorder=3)
b3 = ax.bar(x + w, reserved, width=w, label="PyTorch reserved", color=C_ORANGE, zorder=3)

ax.axhline(22.03, color=C_RED, linestyle="--", linewidth=1.6, zorder=4)
ax.text(0.02, 22.35, "L4 usable VRAM limit: 22.03 GiB", color=C_RED, fontweight="bold", fontsize=9.8, va="bottom")

for bars in (b1, b2, b3):
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.35,
            f"{h:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#222222",
        )

ax.annotate(
    "OOM: needed 1.19 GiB,\nonly 1.17 GiB left",
    xy=(3 + w, 20.63),
    xytext=(2.18, 19.3),
    fontsize=8.8,
    fontweight="bold",
    color=C_RED,
    ha="center",
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF5F5", edgecolor=C_RED, lw=1.0),
    arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2, connectionstyle="arc3,rad=-0.12"),
    zorder=5,
)

ax.set_ylabel("GPU Memory (GiB)")
ax.set_title("Colab L4 Memory (PyTorch FP16): Hand Math vs. Real GPU Usage", pad=14)
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0, 24.5)
ax.yaxis.grid(True, zorder=0)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=9.4, bbox_to_anchor=(0.0, 0.90))

plt.tight_layout()
fig.savefig("l4_memory_handmath_vs_gpu.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# ==============================================================================
# CHART 2: Single-User Decode Speed Progression on Colab L4 (1x256 -> 128 tok)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 5.2), dpi=200, gridspec_kw={"width_ratios": [1, 1.7]})

# Left: Qwen3-1.7B
m1_labels = ["Plain PyTorch\nFP16\n(3.21 GiB)", "vLLM 0.36.0\nFP16\n(3.22 GiB)"]
m1_vals = [25.1, 67.9]
m1_colors = [C_GRAY, C_BLUE]

ax1.bar(m1_labels, m1_vals, width=0.50, color=m1_colors, zorder=3)
ax1.axhline(87.2, color=C_RED, linestyle="--", linewidth=1.4, zorder=4)
ax1.text(0.5, 89.2, "FP16 bandwidth ceiling: ~87.2 tok/s", color=C_RED, ha="center", va="bottom", fontsize=8.8, fontweight="bold")

ax1.text(0, 25.1 + 2.0, "25.1 tok/s\n(~29% spec)", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#222222")
ax1.text(1, 67.9 + 2.0, "67.9 tok/s\n(2.71x | 78% spec)", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=C_BLUE)

ax1.set_title("Qwen3-1.7B (1 user, 256 -> 128 tok)", pad=12)
ax1.set_ylabel("Speed (tokens / sec)")
ax1.set_ylim(0, 102)
ax1.yaxis.grid(True, zorder=0)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

# Right: Qwen3-4B (PyTorch -> vLLM FP16 -> FP8 -> 4-bit AWQ)
m2_labels = [
    "Plain PyTorch\nFP16\n(7.55 GiB)",
    "vLLM\nFP16\n(7.56 GiB)",
    "vLLM\nFP8 (8-bit)\n(4.23 GiB)",
    "vLLM\n4-bit AWQ\n(2.50 GiB)",
]
m2_vals = [19.3, 30.1, 52.1, 80.6]
m2_colors = [C_GRAY, C_BLUE, C_TEAL, C_GREEN]

ax2.bar(m2_labels, m2_vals, width=0.54, color=m2_colors, zorder=3)
ax2.axhline(37.3, color=C_RED, linestyle="--", linewidth=1.4, zorder=4)

# Put FP16 ceiling callout cleanly in open whitespace above bars 0 & 1
ax2.annotate(
    "FP16 bandwidth ceiling: ~37.3 tok/s",
    xy=(0.45, 37.3),
    xytext=(0.55, 53.0),
    fontsize=8.6,
    fontweight="bold",
    color=C_RED,
    ha="center",
    bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF5F5", edgecolor=C_RED, lw=0.9),
    arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.1),
    zorder=5,
)

ax2.text(0, 19.3 + 1.8, "19.3 tok/s\n(baseline)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#222222")
# Put bar 1 label cleanly inside the blue bar so it never touches the 37.3 red dashed line!
ax2.text(1, 15.0, "30.1 tok/s\n(1.56x vs PT\n81% spec)", ha="center", va="center", fontsize=8.6, fontweight="bold", color="white", zorder=5)
ax2.text(2, 52.1 + 1.8, "52.1 tok/s\n(1.73x vs FP16)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_TEAL)
ax2.text(3, 80.6 + 1.8, "80.6 tok/s\n(2.68x vs FP16\n4.18x vs PT)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_GREEN)

ax2.set_title("Qwen3-4B (1 user, 256 -> 128 tok)", pad=12)
ax2.set_ylim(0, 102)
ax2.yaxis.grid(True, zorder=0)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

fig.suptitle("Colab L4 Single-User Speed: Engine + Quantization Gains", fontsize=13.5, fontweight="bold", y=1.02)
plt.tight_layout()
fig.savefig("l4_speed_progression.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# ==============================================================================
# CHART 3: 32-User Throughput & VRAM Breakdown on Colab L4 (Qwen3-4B)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 5.2), dpi=200, gridspec_kw={"width_ratios": [1.18, 1.0]})

# Left: 32-user total throughput
b32_labels = ["Plain PyTorch\nFP16", "vLLM\nFP16", "vLLM\nFP8 (8-bit)", "vLLM\n4-bit AWQ"]
b32_vals = [0.0, 197.9, 200.4, 232.4]
b32_colors = [C_RED, C_BLUE, C_TEAL, C_GREEN]

ax1.bar(b32_labels, b32_vals, width=0.54, color=b32_colors, zorder=3)

ax1.text(
    0, 22, "OOM\nCrash", ha="center", va="center", fontsize=9.8, fontweight="bold", color=C_RED,
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF5F5", edgecolor=C_RED, lw=1.1),
)
ax1.text(1, 197.9 + 5, "197.9 tok/s\n(20.70 s)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_BLUE)
ax1.text(2, 200.4 + 5, "200.4 tok/s\n(20.44 s | +1.3%)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_TEAL)
ax1.text(3, 232.4 + 5, "232.4 tok/s\n(17.62 s | +17.5%)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_GREEN)

# Clean whitespace above bar 0 pointing to FP8 bar
ax1.annotate(
    "MarlinFp8 fallback:\n16-bit activation math",
    xy=(2.0, 178),
    xytext=(0.12, 138),
    fontsize=8.2,
    color="#2D3748",
    ha="center",
    bbox=dict(boxstyle="round,pad=0.32", facecolor="#EDF2F7", edgecolor="#A0AEC0", lw=0.9),
    arrowprops=dict(arrowstyle="->", color="#4A5568", lw=1.0, connectionstyle="arc3,rad=-0.10"),
    zorder=5,
)

ax1.set_title("32-User Total Throughput (2048 -> 128 tok)", pad=12)
ax1.set_ylabel("Total Throughput (tokens / sec)")
ax1.set_ylim(0, 275)
ax1.yaxis.grid(True, zorder=0)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

# Right: VRAM layout in vLLM (22.03 GiB usable)
v_labels = ["FP16\n(88.1% KV full)", "FP8\n(67.4% KV full)", "4-bit AWQ\n(62.1% KV full)"]
weights = np.array([7.56, 4.23, 2.50])
kv_pool = np.array([10.55, 13.78, 15.40])
other = 22.03 - (weights + kv_pool)

ax2.bar(v_labels, weights, width=0.52, label="Model weights", color="#4A5568", zorder=3)
ax2.bar(v_labels, kv_pool, bottom=weights, width=0.52, label="KV cache pool", color=C_BLUE, zorder=3)
ax2.bar(v_labels, other, bottom=weights + kv_pool, width=0.52, label="Graphs / activations / headroom", color=C_LIGHT, zorder=3)

ax2.axhline(22.03, color=C_RED, linestyle="--", linewidth=1.3, zorder=4)
ax2.text(2.38, 22.35, "22.03 GiB L4", color=C_RED, ha="right", va="bottom", fontsize=8.5, fontweight="bold")

kv_toks = ["76.8k tok", "100.4k tok", "112.1k tok"]
for i in range(3):
    ax2.text(i, weights[i] / 2, f"{weights[i]:.2f} GiB", ha="center", va="center", color="white", fontsize=8.8, fontweight="bold")
    ax2.text(i, weights[i] + kv_pool[i] / 2, f"{kv_pool[i]:.2f} GiB\n({kv_toks[i]})", ha="center", va="center", color="white", fontsize=8.8, fontweight="bold")

ax2.set_title("vLLM VRAM Layout on Colab L4 (0.90 util)", pad=12)
ax2.set_ylabel("GPU Memory (GiB)")
ax2.set_ylim(0, 27.8)
ax2.yaxis.grid(True, zorder=0)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.legend(loc="upper center", ncol=1, frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.3, bbox_to_anchor=(0.45, 0.99))

fig.suptitle("Qwen3-4B at 32 Users: Why 4-Bit AWQ Beat FP8 on Throughput & KV Room", fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
fig.savefig("l4_batch32_quantization.png", dpi=200, bbox_inches="tight")
plt.close(fig)

print("All 3 charts generated cleanly!")
