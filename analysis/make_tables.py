import json, numpy as np, pandas as pd
from scipy.stats import wilcoxon
import sys
# usage: python mktables.py <analysis_dir> <harbour2_analysis_dir> <raw_results_dir> <out_tables_dir>
R4, R3, RES, T = sys.argv[1:5]
NUM = {}
def w(name, s): open(f"{T}/{name}.tex", "w").write(s)
# ---------- unknown detection, two suites
P = pd.read_csv(f"{R3}/csv/p_ood_all.csv"); C = pd.read_csv(f"{R3}/csv/c_ood_all.csv")
rows = [("HARBOUR, rule $R$ (escape + gap)", "HARBOUR2-R"), ("\\quad escape probability $e$ only", "HARBOUR2-e"),
        ("\\quad logit gap $g$ only", "HARBOUR2-gap"), ("\\quad depth score $S$ (earlier rule)", "HARBOUR-S"),
        ("\\quad depth + margin $C$ (earlier rule)", "HARBOUR-C"),
        ("XGBoost + $k$-NN distance", "XGB+kNN"), ("RF confidence", "RF-MSP"), ("XGBoost confidence", "XGBoost-MSP"),
        ("MLP confidence", "MLP-MSP"), ("ResNet energy", "ResNet-energy"), ("FT-T confidence", "FT-Transformer-MSP"),
        ("FT-T energy", "FT-Transformer-energy"), ("$k$-NN distance", "kNN-dist"), ("Mahalanobis distance", "Mahalanobis"),
        ("Isolation forest", "IsoForest")]
cols = [c for c in C.columns if c not in ("dataset", "split")]
rkP = P[cols].rank(axis=1, ascending=False).mean(); rkC = C[cols].rank(axis=1, ascending=False).mean()
L = ["\\begin{tabular}{lcccccc}", "\\toprule", " & \\multicolumn{3}{c}{Main datasets (18 splits)} & \\multicolumn{3}{c}{Confirmation datasets (26 splits)} \\\\",
     "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}", "Score & mean & worst & mean rank & mean & worst & mean rank \\\\", "\\midrule"]
for lab, c in rows:
    vals = [P[c].mean(), P[c].min(), rkP[c], C[c].mean(), C[c].min(), rkC[c]]
    b = lambda v, i: f"\\textbf{{{v:.3f}}}" if i == 0 and c == "HARBOUR2-R" else (f"{v:.3f}" if i in (0, 1, 3, 4) else f"{v:.1f}")
    L.append(f"{lab} & " + " & ".join(b(v, 0 if i in (0, 3) else i) if i in (0, 3) else (f"{v:.3f}" if i in (1, 4) else f"{v:.1f}") for i, v in enumerate(vals)) + " \\\\")
    if c == "HARBOUR-C": L.append("\\midrule")
L += ["\\bottomrule", "\\end{tabular}"]
w("ood_main", "\n".join(L))
NUM["n_scores"] = len(cols)
# per-split table for appendix
def split_table(D, name):
    L = ["\\begin{tabular}{llccccc}", "\\toprule", "Dataset & held-out class & HARBOUR $R$ & XGB + $k$-NN & RF conf. & $k$-NN dist. & FT-T energy \\\\", "\\midrule"]
    for _, r in D.iterrows():
        v = [r["HARBOUR2-R"], r["XGB+kNN"], r["RF-MSP"], r["kNN-dist"], r["FT-Transformer-energy"]]
        m = max(round(x, 3) for x in v)
        L.append(f"{r['dataset'].replace('DryBean','Dry Bean')} & {r['split'].replace('out ','')} & " + " & ".join((f"\\textbf{{{x:.3f}}}" if round(x, 3) == m else f"{x:.3f}") for x in v) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]; w(name, "\n".join(L))
split_table(C, "ood_confirm_splits"); split_table(P, "ood_round2_splits")
# ---------- confirmation accuracy
F = pd.read_csv(f"{R3}/csv/c_f1.csv").set_index("dataset")
M = ["HARBOUR2", "Poisson", "LogReg", "kNN", "RF", "XGBoost", "MLP", "ResNet", "FT-Transformer"]
L = ["\\begin{tabular}{lccccccccc}", "\\toprule", "Dataset & HARBOUR & Poisson & LogReg & $k$-NN & RF & XGBoost & MLP & ResNet & FT-T \\\\", "\\midrule"]
for d, r in F[M].iterrows():
    m = round(r.max(), 3)
    L.append(f"{d} & " + " & ".join((f"\\textbf{{{x:.3f}}}" if round(x, 3) == m else f"{x:.3f}") for x in r.values) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}"]; w("confirm_f1", "\n".join(L))
# ---------- fairness (TPR and FPR gaps)
E6 = pd.read_csv(f"{R4}/csv/e6_all.csv")
g = E6.groupby(["method", "group"])[["tpr_gap", "fpr_gap"]].mean().unstack()
tp = E6.groupby("method")[["tpr", "pos_rate"]].mean()
order = ["HARBOUR", "LogReg", "MLP", "ResNet", "FT-Transformer", "Poisson", "XGBoost", "RF", "kNN"]
L = ["\\begin{tabular}{lcccccccc}", "\\toprule", " & & & \\multicolumn{3}{c}{TPR gap} & \\multicolumn{3}{c}{FPR gap} \\\\",
     "\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}", "Method & TPR & flagged & sex & age & race & sex & age & race \\\\", "\\midrule"]
for m in order:
    L.append(f"{ {'FT-Transformer':'FT-T'}.get(m,m)} & {tp.loc[m,'tpr']:.3f} & {tp.loc[m,'pos_rate']:.3f} & " +
             " & ".join(f"{g.loc[m,(a,b)]:.3f}" for a in ("tpr_gap", "fpr_gap") for b in ("sex", "age", "race")) + " \\\\")
    if m == "FT-Transformer": L.append("\\midrule")
L += ["\\bottomrule", "\\end{tabular}"]; w("fairness", "\n".join(L))
# ---------- ECE of final model per dataset (E1, main benchmark)
V = {json.loads(l)["key"].split("|", 1)[1]: json.loads(l) for l in open(f"{RES}/r2_E1E2v2.jsonl")}
E = [json.loads(l) for l in open(f"{RES}/r2_E1E2.jsonl")]
ec = []
for r in E:
    if r["split"] != "E1-random": continue
    k = r["key"].split("|", 1)[1]
    row = dict(dataset=r["dataset"], HARBOUR=V[k]["results"]["HARBOUR2"]["ece"])
    for m in ["LogReg", "kNN", "RF", "XGBoost", "MLP", "ResNet", "FT-Transformer"]: row[m] = r["results"][m]["ece"]
    ec.append(row)
EC = pd.DataFrame(ec).groupby("dataset").mean().loc[["Heart", "Diabetes", "DryBean", "Covertype", "NSL-KDD", "UNSW-NB15"]]
L = ["\\begin{tabular}{lcccccccc}", "\\toprule", "Dataset & HARBOUR & LogReg & $k$-NN & RF & XGBoost & MLP & ResNet & FT-T \\\\", "\\midrule"]
for d, r in EC.iterrows():
    m = round(r.min(), 3)
    L.append(f"{d.replace('DryBean','Dry Bean')} & " + " & ".join((f"\\textbf{{{x:.3f}}}" if round(x, 3) == m else f"{x:.3f}") for x in r.values) + " \\\\")
L += ["\\midrule", "Mean & " + " & ".join(f"{x:.3f}" for x in EC.mean().values) + " \\\\", "\\bottomrule", "\\end{tabular}"]
w("ece", "\n".join(L)); NUM["ece_mean"] = EC.mean().round(3).to_dict()
# ---------- E3 per-dataset deltas
D3 = pd.read_csv(f"{R4}/csv/e3_all.csv")
a = D3[D3.strategy == "alg3"].pivot_table(index=["dataset", "frac", "seed"], columns="method", values="f1")
st = D3.groupby(["dataset", "frac", "seed", "method", "strategy"])["f1"].mean().unstack("strategy")
DS = ["Heart", "DryBean", "Diabetes", "NSL-KDD", "Covertype", "UNSW-NB15"]
L = ["\\begin{tabular}{lcccc}", "\\toprule", "Dataset & Alg.\\,3 $-$ random & HARBOUR $-$ XGBoost & HARBOUR $-$ Poisson & HARBOUR $-$ label spr. \\\\", "\\midrule"]
for d in DS:
    s = st.loc[d]; ad = (s["alg3"] - s["random"]).mean()
    x = a.loc[d]
    L.append(f"{d.replace('DryBean','Dry Bean')} & {ad:+.3f} & {(x['HARBOUR-semi']-x['XGBoost-labelled-only']).mean():+.3f} & {(x['HARBOUR-semi']-x['Poisson-learning']).mean():+.3f} & {(x['HARBOUR-semi']-x['LabelSpreading']).mean():+.3f} \\\\")
L += ["\\bottomrule", "\\end{tabular}"]; w("e3_perds", "\n".join(L))
json.dump(NUM, open(f"{T}/nums.json", "w"), indent=1, default=float); print(NUM)
