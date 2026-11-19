import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sys
# usage: python mkfigs.py <analysis_dir> <out_figs_dir>
R, OUT = sys.argv[1:3]
C6 = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8a8984",
                     "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e"})
f1 = pd.read_csv(f"{R}/csv/e1_f1.csv").set_index("dataset")
M = list(f1.columns); MNs = {"FT-Transformer": "FT-T", "Poisson": "Poisson"}
rank = f1.rank(axis=1, ascending=False)
fig, ax = plt.subplots(figsize=(9, 3.3))
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#1c4f8f", "#2a78d6", "#9cc3ee", "#eef4fb"])
ax.imshow(rank.values, cmap=cmap, vmin=1, vmax=9, aspect="auto")
for i in range(rank.shape[0]):
    for j in range(rank.shape[1]):
        r = rank.values[i, j]
        ax.text(j, i, f"{f1.values[i, j]:.3f}\n#{int(r)}", ha="center", va="center", fontsize=7.5,
                color="white" if r <= 4 else "#0b0b0b", fontweight="bold" if M[j] == "HARBOUR" else "normal")
ax.set_xticks(range(len(M))); ax.set_xticklabels([MNs.get(m, m) for m in M], fontsize=8)
ax.set_yticks(range(len(f1))); ax.set_yticklabels([{"DryBean": "Dry Bean"}.get(d, d) for d in f1.index])
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0); plt.tight_layout(); plt.savefig(f"{OUT}/fig3_accuracy.png", dpi=220); plt.close()
F4 = pd.read_csv(f"{R}/csv/e4.csv")
fig, ax = plt.subplots(figsize=(6.2, 3.0)); x = np.arange(len(F4))
ax.bar(x - 0.18, F4["top3"], 0.34, color=C6[0], label="remove the 3 highest-attributed anchor cells")
ax.bar(x + 0.18, F4["rnd3"], 0.34, color=C6[1], label="remove 3 random cells of the same class")
ax.set_xticks(x); ax.set_xticklabels([{"DryBean": "Dry Bean"}.get(d, d) for d in F4["dataset"]], fontsize=8)
ax.set_ylabel("drop in predicted-class probability"); ax.set_ylim(0, 0.9); ax.legend(frameon=False, fontsize=7.5, loc="upper left")
ax.grid(axis="y", color="#e4e3df", lw=0.6); plt.tight_layout(); plt.savefig(f"{OUT}/fig6_faithfulness.png", dpi=220); print("ok")
