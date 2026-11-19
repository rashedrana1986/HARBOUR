"""Main analysis: tables (CSV + LaTeX) and statistics from the raw result files."""
import json, glob, os, sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare, spearmanr
from sklearn.metrics import roc_auc_score

RES = sys.argv[1]
OUT = sys.argv[2]
os.makedirs(f"{OUT}/tables", exist_ok=True); os.makedirs(f"{OUT}/figs", exist_ok=True); os.makedirs(f"{OUT}/csv", exist_ok=True)
M = ["HARBOUR", "Poisson", "LogReg", "kNN", "RF", "XGBoost", "MLP", "ResNet", "FT-Transformer"]
MN = {"Poisson": "Poisson$_{\\mu\\approx0}$", "FT-Transformer": "FT-T"}
DS = ["Heart", "Diabetes", "DryBean", "Covertype", "NSL-KDD", "UNSW-NB15"]
DN = {"DryBean": "Dry Bean"}
NUM = {}          # key numbers used in the report text


def read(exp):
    rows = {}
    p = f"{RES}/r2_{exp}.jsonl"
    if os.path.exists(p):
        for line in open(p):
            r = json.loads(line); rows[r["key"]] = r
    return list(rows.values())


def tex_table(df, name, fmt="{:.3f}", bold_max_cols=None, bold_rows=True, higher=True):
    """Write a booktabs table; bold the best value in each row among numeric columns."""
    cols = list(df.columns)
    lines = ["\\begin{tabular}{l" + "c" * (len(cols) - 1) + "}", "\\toprule",
             " & ".join(MN.get(c, c) for c in cols) + " \\\\", "\\midrule"]
    for _, r in df.iterrows():
        vals = r[cols[1:]].astype(float).values
        best = (np.nanmax if higher else np.nanmin)(np.round(vals, 3)) if bold_rows else None
        cells = []
        for v in vals:
            if np.isnan(v):
                cells.append("--")
            else:
                s = fmt.format(v)
                cells.append("\\textbf{" + s + "}" if bold_rows and np.isclose(round(v, 3), best) else s)
        lines.append(f"{DN.get(r[cols[0]], r[cols[0]])} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(f"{OUT}/tables/{name}.tex", "w").write("\n".join(lines))
    df.to_csv(f"{OUT}/csv/{name}.csv", index=False)


E = read("E1E2")
e1 = [r for r in E if r["split"] == "E1-random"]
e2 = [r for r in E if r["split"] != "E1-random"]

# ======================================================================= E1
recs = []
for r in e1:
    for m in M:
        x = r["results"][m]
        recs.append(dict(dataset=r["dataset"], seed=r["seed"], method=m, f1=x["macro_f1"], bal=x["bal_acc"],
                         auroc=x["auroc"], ece=x["ece"], fit=x["fit_time"]))
E1 = pd.DataFrame(recs)
for metric, name, higher in [("f1", "e1_f1", True), ("bal", "e1_bal", True), ("auroc", "e1_auroc", True), ("ece", "e1_ece", False)]:
    piv = E1.groupby(["dataset", "method"])[metric].mean().unstack()[M].loc[DS].reset_index()
    tex_table(piv, name, higher=higher)
# mean +- sd macro-F1 table
mu = E1.groupby(["dataset", "method"])["f1"].mean().unstack()[M].loc[DS]
sd = E1.groupby(["dataset", "method"])["f1"].std().unstack()[M].loc[DS]
lines = ["\\begin{tabular}{l" + "c" * len(M) + "}", "\\toprule", "Dataset & " + " & ".join(MN.get(m, m) for m in M) + " \\\\", "\\midrule"]
for d in DS:
    best = np.round(mu.loc[d].values, 3).max()
    cells = []
    for m in M:
        s = f"{mu.loc[d, m]:.3f}"
        s = "\\textbf{" + s + "}" if np.isclose(round(mu.loc[d, m], 3), best) else s
        cells.append(s + f"\\,{{\\scriptsize$\\pm${sd.loc[d, m]:.3f}}}")
    lines.append(f"{DN.get(d, d)} & " + " & ".join(cells) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
open(f"{OUT}/tables/e1_f1_sd.tex", "w").write("\n".join(lines))
# ranks and Friedman
rank = mu.rank(axis=1, ascending=False)
mean_rank = rank.mean().sort_values()
NUM["e1_mean_rank"] = mean_rank.round(2).to_dict()
NUM["e1_friedman"] = friedmanchisquare(*[mu[m].values for m in M]).pvalue
k, N = len(M), len(DS)
NUM["e1_nemenyi_cd"] = 3.102 * np.sqrt(k * (k + 1) / (6 * N))
pd.DataFrame({"method": mean_rank.index, "mean_rank": mean_rank.values}).to_csv(f"{OUT}/csv/e1_mean_rank.csv", index=False)
NUM["harbour_rank_per_dataset"] = rank["HARBOUR"].to_dict()
NUM["gap_to_best"] = (mu.max(1) - mu["HARBOUR"]).round(3).to_dict()
NUM["best_method"] = mu.idxmax(1).to_dict()
# paired seed-level comparison HARBOUR vs each method
pair = []
for m in M[1:]:
    a = E1[E1.method == "HARBOUR"].set_index(["dataset", "seed"])["f1"]
    b = E1[E1.method == m].set_index(["dataset", "seed"])["f1"]
    d = (a - b.loc[a.index]).values
    w, t, l = (d > 0.005).sum(), (np.abs(d) <= 0.005).sum(), (d < -0.005).sum()
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    pair.append(dict(method=m, mean_diff=d.mean(), wins=w, ties=t, losses=l, p=p))
P = pd.DataFrame(pair); P.to_csv(f"{OUT}/csv/e1_pairwise.csv", index=False)
lines = ["\\begin{tabular}{lccccc}", "\\toprule", "HARBOUR vs & mean $\\Delta$F1 & wins & ties & losses & Wilcoxon $p$ \\\\", "\\midrule"]
for _, r in P.iterrows():
    lines.append(f"{MN.get(r.method, r.method)} & {r.mean_diff:+.3f} & {r.wins} & {r.ties} & {r.losses} & {r.p:.3g} \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
open(f"{OUT}/tables/e1_pairwise.tex", "w").write("\n".join(lines))

# ======================================================================= E2 classification
rows = []
for r in e2:
    rec = dict(split=f"{DN.get(r['dataset'], r['dataset'])}: {r['split'].replace('leave-out-', 'out ').replace('->', '$\\to$').replace('Cleveland', 'Clev.').replace('PhysicianReferral', 'Referral').replace('areas1+3', 'areas 1,3').replace('KDDTrain+', 'Train+').replace('KDDTest+', 'Test+')}")
    for m in M:
        rec[m] = r["results"][m]["macro_f1"] if "macro_f1" in r["results"][m] else np.nan
    rows.append(rec)
E2c = pd.DataFrame(rows)
tex_table(E2c, "e2_f1")
r2 = E2c[M].rank(axis=1, ascending=False)
NUM["e2_mean_rank"] = r2.mean().sort_values().round(2).to_dict()

# ======================================================================= E2 unknown detection
OODK = [("HARBOUR-C", lambda R: R["HARBOUR"]["ood_C"]["ood_auroc"]),
        ("HARBOUR-S", lambda R: R["HARBOUR"]["ood_S"]["ood_auroc"]),
        ("XGB+kNN", lambda R: R["_XGB+kNN-combined"]["ood"]["ood_auroc"]),
        ("XGBoost-MSP", lambda R: R["XGBoost"]["ood_msp"]["ood_auroc"]),
        ("RF-MSP", lambda R: R["RF"]["ood_msp"]["ood_auroc"]),
        ("MLP-MSP", lambda R: R["MLP"]["ood_msp"]["ood_auroc"]),
        ("ResNet-MSP", lambda R: R["ResNet"]["ood_msp"]["ood_auroc"]),
        ("FT-T-MSP", lambda R: R["FT-Transformer"]["ood_msp"]["ood_auroc"]),
        ("MLP-energy", lambda R: R["MLP"]["ood_energy"]["ood_auroc"]),
        ("FT-T-energy", lambda R: R["FT-Transformer"]["ood_energy"]["ood_auroc"]),
        ("kNN-dist", lambda R: R["_input_scores"]["kNN-dist"]["ood_auroc"]),
        ("Mahalanobis", lambda R: R["_input_scores"]["Mahalanobis"]["ood_auroc"])]
rows = []
for r in e2:
    if r["n_unknown"] == 0:
        continue
    rec = dict(split=f"{DN.get(r['dataset'], r['dataset'])}: {r['split'].replace('leave-out-', 'out ').replace('KDDTrain+->KDDTest+', 'new attacks').replace('areas1+3->area4', 'area 4')}")
    for nm, f in OODK:
        try:
            rec[nm] = f(r["results"])
        except KeyError:
            rec[nm] = np.nan
    rows.append(rec)
O = pd.DataFrame(rows)
NUM["n_unknown_splits"] = len(O)
cols_main = ["split", "HARBOUR-C", "HARBOUR-S", "XGB+kNN", "XGBoost-MSP", "MLP-MSP", "FT-T-MSP", "FT-T-energy", "kNN-dist", "Mahalanobis"]
tex_table(O[cols_main], "e2_ood")
O.to_csv(f"{OUT}/csv/e2_ood_all.csv", index=False)
means = O.drop(columns="split").mean().sort_values(ascending=False)
NUM["ood_mean"] = means.round(3).to_dict()
NUM["ood_rank"] = O.drop(columns="split").rank(axis=1, ascending=False).mean().sort_values().round(2).to_dict()
for other in ["XGB+kNN", "XGBoost-MSP", "kNN-dist", "FT-T-MSP", "MLP-MSP", "HARBOUR-S"]:
    d = (O["HARBOUR-C"] - O[other]).values
    NUM[f"ood_HC_vs_{other}"] = dict(mean_diff=round(float(d.mean()), 3), wins=int((d > 0).sum()), n=len(d),
                                      p=float(wilcoxon(d).pvalue))
lines = ["\\begin{tabular}{lcc}", "\\toprule", "Score & mean AUROC & mean rank \\\\", "\\midrule"]
for s in means.index:
    lines.append(f"{s} & {means[s]:.3f} & {NUM['ood_rank'][s]:.2f} \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
open(f"{OUT}/tables/e2_ood_mean.tex", "w").write("\n".join(lines))

# ======================================================================= selective risk
rows = []
for r in e2:
    R = r["results"]
    rows.append(dict(split=f"{DN.get(r['dataset'], r['dataset'])}: {r['split'].replace('leave-out-', 'out ').replace('->', '$\\to$').replace('Cleveland', 'Clev.').replace('PhysicianReferral', 'Referral').replace('areas1+3', 'areas 1,3').replace('KDDTrain+', 'Train+').replace('KDDTest+', 'Test+')}",
                     **{"HARBOUR-C": R["HARBOUR"]["sel_C"]["risk_at_80"], "HARBOUR-MSP": R["HARBOUR"]["sel_msp"]["risk_at_80"],
                        "XGB-MSP": R["XGBoost"]["sel_msp"]["risk_at_80"],
                        "XGB+kNN": R["_XGB+kNN-combined"]["sel"]["risk_at_80"],
                        "MLP-MSP": R["MLP"]["sel_msp"]["risk_at_80"], "FT-T-MSP": R["FT-Transformer"]["sel_msp"]["risk_at_80"]}))
S = pd.DataFrame(rows)
tex_table(S, "e2_selective", higher=False)
NUM["sel_mean"] = S.drop(columns="split").mean().round(3).to_dict()
rr = [(r["results"]["HARBOUR"].get("reject_rate_known"), r["results"]["HARBOUR"].get("detect_unknown")) for r in e2]
NUM["harbour_reject_known_range"] = (round(min(x[0] for x in rr), 3), round(max(x[0] for x in rr), 3))

# ======================================================================= E3
E3 = read("E3")
t = []
for r in E3:
    for m, v in r["results"].items():
        if "macro_f1" in v:
            t.append(dict(dataset=r["dataset"], frac=r["frac"], strategy=r["strategy"], seed=r["seed"], method=m, f1=v["macro_f1"]))
D3 = pd.DataFrame(t)
D3.to_csv(f"{OUT}/csv/e3_all.csv", index=False)
complete = [d for d in D3.dataset.unique() if D3[D3.dataset == d].groupby(["frac", "strategy", "seed"]).ngroups == 36]
NUM["e3_complete"] = complete
D3c = D3[D3.dataset.isin(complete)]
E3M = ["HARBOUR-semi", "Poisson-learning", "LabelSpreading", "XGBoost-labelled-only", "MLP-labelled-only", "FT-Transformer-labelled-only"]
E3N = {"HARBOUR-semi": "HARBOUR", "Poisson-learning": "Poisson learn.", "LabelSpreading": "Label spread.",
       "XGBoost-labelled-only": "XGBoost", "MLP-labelled-only": "MLP", "FT-Transformer-labelled-only": "FT-T"}
lines = ["\\begin{tabular}{llcccccc}", "\\toprule", "Dataset & labels & " + " & ".join(E3N[m] for m in E3M) + " \\\\", "\\midrule"]
for d in complete:
    for f in sorted(D3c.frac.unique()):
        g = D3c[(D3c.dataset == d) & (D3c.frac == f) & (D3c.strategy == "alg3")].groupby("method")["f1"].mean()
        best = np.round(g[E3M].values, 3).max()
        cells = [("\\textbf{%.3f}" % g[m] if np.isclose(round(g[m], 3), best) else "%.3f" % g[m]) for m in E3M]
        lines.append(f"{DN.get(d, d)} & {int(f * 100)}\\% & " + " & ".join(cells) + " \\\\")
    lines.append("\\midrule")
lines[-1] = "\\bottomrule"; lines.append("\\end{tabular}")
open(f"{OUT}/tables/e3_methods.tex", "w").write("\n".join(lines))
# strategy comparison (mean over methods and seeds), per dataset and budget
st = D3c.groupby(["dataset", "frac", "strategy"])["f1"].mean().unstack()[["random", "kcenter", "alg3"]].reset_index()
lines = ["\\begin{tabular}{llccc}", "\\toprule", "Dataset & labels & random & $k$-center & Algorithm 3 \\\\", "\\midrule"]
for _, r in st.iterrows():
    vals = r[["random", "kcenter", "alg3"]].astype(float).values; best = np.round(vals, 3).max()
    cells = [("\\textbf{%.3f}" % v if np.isclose(round(v, 3), best) else "%.3f" % v) for v in vals]
    lines.append(f"{DN.get(r.dataset, r.dataset)} & {int(r.frac * 100)}\\% & " + " & ".join(cells) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
open(f"{OUT}/tables/e3_strategy.tex", "w").write("\n".join(lines))
# paired: alg3 vs random over (dataset, frac, seed, method)
pv = D3c.pivot_table(index=["dataset", "frac", "seed", "method"], columns="strategy", values="f1")
for o in ["random", "kcenter"]:
    d = (pv["alg3"] - pv[o]).dropna().values
    NUM[f"e3_alg3_vs_{o}"] = dict(mean_diff=round(float(d.mean()), 4), wins=int((d > 0).sum()), n=len(d), p=float(wilcoxon(d).pvalue))
# HARBOUR-semi vs Poisson learning (alg3 and all strategies)
pm = D3c.pivot_table(index=["dataset", "frac", "seed", "strategy"], columns="method", values="f1")
d = (pm["HARBOUR-semi"] - pm["Poisson-learning"]).dropna().values
NUM["e3_harbour_vs_poisson"] = dict(mean_diff=round(float(d.mean()), 4), wins=int((d > 0).sum()), n=len(d), p=float(wilcoxon(d).pvalue))
for m in ["XGBoost-labelled-only", "MLP-labelled-only", "FT-Transformer-labelled-only", "LabelSpreading"]:
    d = (pm["HARBOUR-semi"] - pm[m]).dropna().values
    NUM[f"e3_harbour_vs_{m}"] = dict(mean_diff=round(float(d.mean()), 4), wins=int((d > 0).sum()), n=len(d), p=float(wilcoxon(d).pvalue))
# Theorem 1
th = pd.DataFrame([dict(dataset=r["dataset"], frac=r["frac"], strategy=r["strategy"], seed=r["seed"], **r["results"]["theorem1"])
                   for r in E3 if "theorem1" in r["results"] and r["dataset"] in complete])
th["ratio"] = th["lhs"] / th["rhs"]
NUM["thm1_holds"] = f"{int(th.holds.sum())}/{len(th)}"
NUM["thm1_ratio_range"] = (float(th.ratio.min()), float(th.ratio.max()))
cons = th.groupby(["dataset", "strategy"])[["R", "n_max", "K_W"]].mean().round(1)
cons.reset_index().to_csv(f"{OUT}/csv/e3_thm1_constants.csv", index=False)
NUM["thm1_constants"] = cons.reset_index().to_dict("records")
sp = []
for (d, f), g in th.groupby(["dataset", "frac"]):
    sp.append(dict(dataset=d, frac=f, rho=spearmanr(g["rhs"], g["lhs"])[0], n=len(g)))
SP = pd.DataFrame(sp); SP.to_csv(f"{OUT}/csv/e3_bound_spearman.csv", index=False)
NUM["thm1_spearman"] = SP.round(3).to_dict("records")

# ======================================================================= E4
E4 = read("E4")
rows = []
for r in E4:
    R = r["results"]; cr = R["cell_removal"]
    rows.append(dict(dataset=r["dataset"], h_s=R["harbour_seconds_per_explanation"] * 1e3, eff=R["harbour_efficiency_max_error"],
                     top3=cr["mean_drop_top3"], rnd3=cr["mean_drop_random3"], frac=cr["frac_top_greater"],
                     ks_xgb=R["XGBoost"]["kernelshap_seconds_per_explanation"] * 1e3,
                     ts_xgb=R["XGBoost"]["treeshap_seconds_per_explanation"] * 1e3,
                     ks_mlp=R["MLP"]["kernelshap_seconds_per_explanation"] * 1e3,
                     del_xgb=np.mean(R["XGBoost"]["deletion_drop_kernelshap_k1to5"]), del_xgb_r=np.mean(R["XGBoost"]["deletion_drop_random_k1to5"]),
                     del_mlp=np.mean(R["MLP"]["deletion_drop_kernelshap_k1to5"]), del_mlp_r=np.mean(R["MLP"]["deletion_drop_random_k1to5"])))
F4 = pd.DataFrame(rows).set_index("dataset").loc[DS].reset_index()
F4.to_csv(f"{OUT}/csv/e4.csv", index=False)
lines = ["\\begin{tabular}{lcccccccc}", "\\toprule",
         " & \\multicolumn{4}{c}{HARBOUR anchor attribution} & \\multicolumn{3}{c}{time per explanation (ms)} & \\\\",
         "\\cmidrule(lr){2-5}\\cmidrule(lr){6-8}",
         "Dataset & time (ms) & drop top-3 & drop random-3 & top $>$ random & KernelSHAP XGB & TreeSHAP XGB & KernelSHAP MLP & \\\\", "\\midrule"]
lines = lines[:-2] + ["Dataset & time & drop: top-3 & drop: random-3 & top $>$ random & KernelSHAP (XGB) & TreeSHAP (XGB) & KernelSHAP (MLP) \\\\", "\\midrule"]
lines[0] = "\\begin{tabular}{lccccccc}"
lines[2] = " & \\multicolumn{4}{c}{HARBOUR anchor attribution} & \\multicolumn{3}{c}{time per explanation (ms)} \\\\"
for _, r in F4.iterrows():
    lines.append(f"{DN.get(r.dataset, r.dataset)} & {r.h_s:.3f} & {r.top3:.3f} & {r.rnd3:.3f} & {r.frac * 100:.0f}\\% & {r.ks_xgb:.1f} & {r.ts_xgb:.2f} & {r.ks_mlp:.1f} \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
open(f"{OUT}/tables/e4.tex", "w").write("\n".join(lines))
NUM["e4"] = dict(max_eff=float(F4.eff.max()), mean_top3=float(F4.top3.mean()), mean_rnd3=float(F4.rnd3.mean()),
                 mean_frac=float(F4.frac.mean()), harbour_ms=(float(F4.h_s.min()), float(F4.h_s.max())),
                 speedup_vs_kernelshap_xgb=float((F4.ks_xgb / F4.h_s).median()),
                 speedup_vs_treeshap=float((F4.ts_xgb / F4.h_s).median()))

# ======================================================================= E5
E5 = read("E5")
t = []
for r in E5:
    for v, x in r["results"].items():
        t.append(dict(dataset=r["dataset"], split=r["split"], variant=v, f1=x["macro_f1"],
                      oodC=x.get("ood_C", {}).get("ood_auroc", np.nan)))
D5 = pd.DataFrame(t); D5.to_csv(f"{OUT}/csv/e5_all.csv", index=False)
V = ["full", "pure-Neumann(mu~0)", "point-sources", "naive-extension", "2-layers+hinge", "2-layers-no-hinge"]
VN = {"full": "full", "pure-Neumann(mu~0)": "pure Neumann", "point-sources": "point sources",
      "naive-extension": "naive ext.", "2-layers+hinge": "2 layers", "2-layers-no-hinge": "2 layers, no hinge"}
f1 = D5[D5.split == "E1-random"].pivot(index="dataset", columns="variant", values="f1")[V].loc[DS]
oo = D5[D5.split != "E1-random"].groupby(["dataset", "variant"])["oodC"].mean().unstack()[V]
lines = ["\\begin{tabular}{l" + "c" * len(V) + "}", "\\toprule", "Dataset & " + " & ".join(VN[v] for v in V) + " \\\\", "\\midrule",
         "\\multicolumn{7}{l}{\\emph{Macro-F1, in-distribution (seed 0)}} \\\\"]
for d in DS:
    vals = f1.loc[d].values; best = np.round(vals, 3).max()
    lines.append(f"{DN.get(d, d)} & " + " & ".join(("\\textbf{%.3f}" % v if np.isclose(round(v, 3), best) else "%.3f" % v) for v in vals) + " \\\\")
lines += ["\\midrule", "\\multicolumn{7}{l}{\\emph{Unknown-detection AUROC of the combined score $C$ (mean over unknown splits)}} \\\\"]
for d in oo.index:
    vals = oo.loc[d].values; best = np.round(vals, 3).max()
    lines.append(f"{DN.get(d, d)} & " + " & ".join(("\\textbf{%.3f}" % v if np.isclose(round(v, 3), best) else "%.3f" % v) for v in vals) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
open(f"{OUT}/tables/e5.tex", "w").write("\n".join(lines))
NUM["e5_f1_mean"] = f1.mean().round(3).to_dict()
NUM["e5_ood_mean"] = oo.mean().round(3).to_dict()

# ======================================================================= E6 fairness (Diabetes)
t = []
for f in sorted(glob.glob(f"{RES}/preds/E1E2__Diabetes__*.npz")):
    z = np.load(f, allow_pickle=False)
    y = (z["y"] == "1").astype(int); classes = list(z["classes"]); pos = classes.index("1")
    for m in M:
        Pm = z[m + "_P"]; p = Pm[:, pos]; pred = (Pm.argmax(1) == pos).astype(int)
        for gname in ("sex", "age", "race"):
            g = z["group_" + gname]
            vals = [v for v in np.unique(g) if (g == v).sum() >= 200 and v not in ("Unknown/Invalid", "missing", "?")]
            tpr = [pred[(g == v) & (y == 1)].mean() for v in vals]
            fpr = [pred[(g == v) & (y == 0)].mean() for v in vals]
            auc = [roc_auc_score(y[g == v], p[g == v]) for v in vals]
            t.append(dict(run=os.path.basename(f), method=m, group=gname, tpr_gap=max(tpr) - min(tpr),
                          fpr_gap=max(fpr) - min(fpr), auroc_gap=max(auc) - min(auc), pos_rate=pred.mean(),
                          tpr=pred[y == 1].mean()))
F6 = pd.DataFrame(t); F6.to_csv(f"{OUT}/csv/e6_all.csv", index=False)
g6 = F6.groupby(["method", "group"])[["tpr_gap", "fpr_gap", "auroc_gap"]].mean().unstack("group")
ov = F6[F6.group == "sex"].groupby("method")[["tpr", "pos_rate"]].mean()
lines = ["\\begin{tabular}{lcccccccc}", "\\toprule",
         " & \\multicolumn{3}{c}{TPR gap} & \\multicolumn{3}{c}{AUROC gap} & & \\\\",
         "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
         "Method & sex & age & race & sex & age & race & TPR & positive rate \\\\", "\\midrule"]
for m in M:
    r = g6.loc[m]
    lines.append(f"{MN.get(m, m)} & {r[('tpr_gap', 'sex')]:.3f} & {r[('tpr_gap', 'age')]:.3f} & {r[('tpr_gap', 'race')]:.3f} & "
                 f"{r[('auroc_gap', 'sex')]:.3f} & {r[('auroc_gap', 'age')]:.3f} & {r[('auroc_gap', 'race')]:.3f} & "
                 f"{ov.loc[m, 'tpr']:.3f} & {ov.loc[m, 'pos_rate']:.3f} \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
open(f"{OUT}/tables/e6.tex", "w").write("\n".join(lines))
NUM["e6_runs"] = int(F6.run.nunique())
NUM["e6"] = {m: dict(tpr=round(float(ov.loc[m, "tpr"]), 3), pos=round(float(ov.loc[m, "pos_rate"]), 3),
                     tpr_gap_age=round(float(g6.loc[m][("tpr_gap", "age")]), 3)) for m in M}

# ======================================================================= E8
E8 = read("E8")
rows = []
for r in E8:
    for m, v in r["results"].items():
        rows.append(dict(n=r["n_train"], method=m, fit=v["fit_s"], pred=v["predict_s"], f1=v["macro_f1"],
                         ram=v.get("peak_ram_gb", np.nan), gpu=v.get("peak_gpu_gb", np.nan), epochs=v.get("epochs", np.nan)))
D8 = pd.DataFrame(rows).sort_values(["n", "method"]); D8.to_csv(f"{OUT}/csv/e8.csv", index=False)
fitp = D8.pivot(index="n", columns="method", values="fit")
f1p = D8.pivot(index="n", columns="method", values="f1")
E8M = ["HARBOUR", "XGBoost", "MLP", "FT-Transformer"]
lines = ["\\begin{tabular}{r" + "c" * 8 + "}", "\\toprule",
         " & \\multicolumn{4}{c}{fit time (s)} & \\multicolumn{4}{c}{macro-F1} \\\\", "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
         "$n$ & " + " & ".join(MN.get(m, m) for m in E8M) + " & " + " & ".join(MN.get(m, m) for m in E8M) + " \\\\", "\\midrule"]
for n in fitp.index:
    lines.append(f"{n:,} & " + " & ".join("%.1f" % fitp.loc[n, m] for m in E8M) + " & " + " & ".join("%.3f" % f1p.loc[n, m] for m in E8M) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
open(f"{OUT}/tables/e8.tex", "w").write("\n".join(lines))
h = D8[D8.method == "HARBOUR"].sort_values("n")
NUM["e8_harbour"] = h[["n", "fit", "pred", "ram", "f1"]].round(3).to_dict("records")
slope = np.polyfit(np.log(h.n), np.log(h.fit), 1)[0]
NUM["e8_harbour_scaling_exponent"] = round(float(slope), 2)

json.dump(NUM, open(f"{OUT}/numbers.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(json.dumps(NUM, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))[:6000])
