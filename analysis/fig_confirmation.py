import sys, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = sys.argv[1]
C6 = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]; MK = ["o", "s", "^", "D", "v", "P"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8a8984",
                     "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e"})
O = pd.read_csv(f"{OUT}/csv/c_ood_all.csv"); DSs = list(dict.fromkeys(O.dataset))
fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.1))
for ax, (col, lab) in zip(axes[:2], [("HARBOUR-C", "earlier rule C"), ("XGB+kNN", "XGBoost + k-NN distance")]):
    ax.plot([0, 1], [0, 1], color="#8a8984", lw=0.9, ls="--", zorder=1)
    for k, d in enumerate(DSs):
        s = O[O.dataset == d]
        ax.scatter(s[col], s["HARBOUR2-R"], s=34, marker=MK[k], color=C6[k], edgecolor="#fcfcfb", lw=0.7, label=d, zorder=3)
    ax.set_xlim(0.2, 1.01); ax.set_ylim(0.2, 1.01); ax.set_aspect("equal")
    ax.set_xlabel(f"AUROC of {lab}"); ax.set_ylabel("AUROC of HARBOUR rule R")
    w = int((O["HARBOUR2-R"] > O[col]).sum())
    ax.set_title(f"Above the line: {w} of {len(O)} splits", loc="left", fontsize=8.5)
    ax.grid(color="#e4e3df", lw=0.6)
axes[0].legend(frameon=False, fontsize=7.5, loc="lower right")
ax = axes[2]
S = [("HARBOUR2-R", "HARBOUR rule R"), ("XGB+kNN", "XGB + k-NN"), ("RF-MSP", "RF confidence"), ("kNN-dist", "k-NN distance"), ("HARBOUR-C", "earlier rule C")]
m = O.groupby("dataset")[[c for c, _ in S]].mean().loc[DSs]
x = np.arange(len(DSs)); w = 0.16
for k, (c, lab) in enumerate(S):
    ax.bar(x + (k - 2) * w, m[c], w, color=C6[k], label=lab)
ax.set_xticks(x); ax.set_xticklabels(DSs, fontsize=7.5, rotation=20); ax.set_ylim(0.5, 1.0)
ax.set_ylabel("mean AUROC over held-out classes"); ax.grid(axis="y", color="#e4e3df", lw=0.6)
ax.set_title("Mean AUROC per confirmation dataset", loc="left", fontsize=8.5)
ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper left", bbox_to_anchor=(0.0, -0.22))
plt.tight_layout(); plt.savefig(f"{OUT}/fig4_confirm.png", dpi=200); plt.close(); print("ok")
