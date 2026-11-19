import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
C6 = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]; MK = ["o", "s", "^", "D", "v", "P"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8a8984",
                     "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e"})
# usage: python fig_labels_runtime.py <analysis_dir> <out_dir>
A, O = sys.argv[1:3]
D = pd.read_csv(f"{A}/csv/e3_all.csv")
E3M = [("HARBOUR-semi", "HARBOUR"), ("Poisson-learning", "Poisson learning"), ("LabelSpreading", "Label spreading"),
       ("XGBoost-labelled-only", "XGBoost (labelled only)"), ("MLP-labelled-only", "MLP (labelled only)"), ("FT-Transformer-labelled-only", "FT-T (labelled only)")]
DSs = ["Heart", "DryBean", "Diabetes", "NSL-KDD", "Covertype", "UNSW-NB15"]
fig, axes = plt.subplots(2, 4, figsize=(14, 6.4))
for ax, ds in zip([axes[0,0],axes[0,1],axes[0,2],axes[1,0],axes[1,1],axes[1,2]], DSs):
    g = D[(D.dataset == ds) & (D.strategy == "alg3")].groupby(["method", "frac"])["f1"].mean()
    for k, (m, lab) in enumerate(E3M):
        s = g.loc[m]; ax.plot(s.index*100, s.values, marker=MK[k], color=C6[k], lw=1.5, ms=4.5, label=lab)
    ax.set_xscale("log"); ax.set_xticks([1,5,10,20]); ax.set_xticklabels(["1%","5%","10%","20%"])
    ax.set_title(ds.replace("DryBean","Dry Bean"), loc="left", fontsize=9.5); ax.grid(color="#e4e3df", lw=0.6)
for a in (axes[0,0], axes[1,0]): a.set_ylabel("macro-F1 (Algorithm 3 labels)")
for a in axes[1,:3]: a.set_xlabel("labelled fraction")
axes[0,3].axis("off"); h, l = axes[0,0].get_legend_handles_labels(); axes[0,3].legend(h, l, frameon=False, loc="center left", fontsize=8.5)
ax = axes[1,3]
d = D.groupby(["dataset","frac","strategy"])["f1"].mean().unstack()
diff = (d["alg3"] - d["random"]).unstack("frac")[[0.01,0.05,0.1,0.2]].loc[DSs]
x = np.arange(len(DSs)); w = 0.2
for k, f in enumerate([0.01,0.05,0.1,0.2]):
    ax.bar(x + (k-1.5)*w, diff[f], w, color=C6[k], label=f"{int(f*100)}%")
ax.axhline(0, color="#52514e", lw=0.8); ax.set_xticks(x); ax.set_xticklabels([s.replace("DryBean","Bean").replace("UNSW-NB15","UNSW").replace("Covertype","Cover") for s in DSs], fontsize=7.5, rotation=25)
ax.set_title("Algorithm 3 minus random selection", loc="left", fontsize=9); ax.set_ylabel("Δ macro-F1 (mean over methods)")
ax.legend(frameon=False, fontsize=7, ncol=2); ax.grid(axis="y", color="#e4e3df", lw=0.6)
plt.tight_layout(); plt.savefig(f"{O}/fig5_labels.png", dpi=200); plt.close()
E8 = pd.read_csv(f"{A}/csv/e8.csv")
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
for k, m in enumerate(["HARBOUR","XGBoost","MLP","FT-Transformer"]):
    s = E8[E8.method == m].sort_values("n")
    axes[0].plot(s.n, s.fit, marker=MK[k], color=C6[k], lw=1.6, ms=5, label=m.replace("FT-Transformer","FT-T"))
    axes[1].plot(s.n, s.f1, marker=MK[k], color=C6[k], lw=1.6, ms=5, label=m.replace("FT-Transformer","FT-T"))
axes[0].set_xscale("log"); axes[0].set_yscale("log"); axes[0].set_ylabel("fit time (s)"); axes[0].set_title("Fit time (log–log)", loc="left", fontsize=9)
axes[1].set_xscale("log"); axes[1].set_ylabel("macro-F1"); axes[1].set_title("Macro-F1 on 20,000 test records", loc="left", fontsize=9)
for a in axes: a.set_xlabel("training records (Covertype)"); a.grid(color="#e4e3df", lw=0.6); a.legend(frameon=False, fontsize=7.5)
plt.tight_layout(); plt.savefig(f"{O}/fig7_runtime.png", dpi=200); print("ok")
