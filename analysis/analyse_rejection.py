"""Evaluation of the rejection layer: confirmation datasets (criteria fixed before the run) and main benchmark (post hoc)."""
import json, os, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

RES, OUT = sys.argv[1], sys.argv[2]
for d in ("tables", "csv", "figs"):
    os.makedirs(f"{OUT}/{d}", exist_ok=True)
NUM = {}


def read(exp):
    rows = {}
    for line in open(f"{RES}/r2_{exp}.jsonl"):
        r = json.loads(line); rows[r["key"]] = r
    return list(rows.values())


def g(d, *ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return np.nan
        d = d[k]
    return d


def scores(R):
    """All unknown-detection AUROCs available in one result row."""
    s = {"HARBOUR2-R": g(R, "HARBOUR2", "ood_R", "ood_auroc"),
         "HARBOUR2-e": g(R, "HARBOUR2", "ood_e", "ood_auroc"),
         "HARBOUR2-gap": g(R, "HARBOUR2", "ood_gap", "ood_auroc"),
         "HARBOUR2-MSP": g(R, "HARBOUR2", "ood_msp", "ood_auroc"),
         "HARBOUR-C": g(R, "HARBOUR", "ood_C", "ood_auroc"),
         "HARBOUR-S": g(R, "HARBOUR", "ood_S", "ood_auroc"),
         "XGB+kNN": g(R, "_XGB+kNN-combined", "ood", "ood_auroc")}
    for m in ["Poisson", "LogReg", "kNN", "RF", "XGBoost", "MLP", "ResNet", "FT-Transformer"]:
        s[f"{m}-MSP"] = g(R, m, "ood_msp", "ood_auroc")
    for m in ["MLP", "ResNet", "FT-Transformer"]:
        s[f"{m}-energy"] = g(R, m, "ood_energy", "ood_auroc")
    for k in ["kNN-dist", "Mahalanobis", "IsoForest"]:
        s[k] = g(R, "_input_scores", k, "ood_auroc")
    return s


BASE = ["XGB+kNN"] + [f"{m}-MSP" for m in ["Poisson", "LogReg", "kNN", "RF", "XGBoost", "MLP", "ResNet", "FT-Transformer"]] + \
       [f"{m}-energy" for m in ["MLP", "ResNet", "FT-Transformer"]] + ["kNN-dist", "Mahalanobis", "IsoForest"]
SINGLE = [b for b in BASE if b != "XGB+kNN"]


def paired(a, b):
    d = (a - b).dropna()
    return dict(mean_diff=round(float(d.mean()), 4), wins=int((d > 0).sum()), losses=int((d < 0).sum()), n=len(d),
                p=float(wilcoxon(d).pvalue) if len(d) > 5 and np.any(d != 0) else np.nan)


def ood_frame(rows):
    out = []
    for r in rows:
        if not r["split"].startswith("leave") and not g(r, "results", "HARBOUR2", "ood_R"):
            continue
        s = scores(r["results"])
        if np.isnan(s["HARBOUR2-R"]):
            continue
        out.append(dict(dataset=r["dataset"], split=r["split"].replace("leave-out-", "out "), **s))
    return pd.DataFrame(out)


# ============================================================ confirmation: five fresh datasets (E2C)
C = read("E2C")
OC = ood_frame(C)
OC.to_csv(f"{OUT}/csv/c_ood_all.csv", index=False)
NUM["c_n_splits"] = len(OC)
NUM["c_splits_per_ds"] = OC.groupby("dataset").size().to_dict()
cmean = OC.drop(columns=["dataset", "split"]).mean().sort_values(ascending=False)
NUM["c_ood_mean"] = cmean.round(3).to_dict()
NUM["c_ood_worst"] = OC.drop(columns=["dataset", "split"]).min().round(3).to_dict()
best_single = max(SINGLE, key=lambda k: cmean[k])
NUM["c_best_single"] = best_single
NUM["c_R_vs_HC"] = paired(OC["HARBOUR2-R"], OC["HARBOUR-C"])
NUM["c_R_vs_XGBkNN"] = paired(OC["HARBOUR2-R"], OC["XGB+kNN"])
NUM["c_R_vs_best_single"] = paired(OC["HARBOUR2-R"], OC[best_single])
NUM["c_R_vs_kNNdist"] = paired(OC["HARBOUR2-R"], OC["kNN-dist"])
NUM["c_rank"] = OC[["HARBOUR2-R", "HARBOUR-C"] + BASE].rank(axis=1, ascending=False).mean().sort_values().round(2).to_dict()
NUM["c_ood_by_ds"] = OC.groupby("dataset")[["HARBOUR2-R", "HARBOUR-C", "XGB+kNN", best_single, "kNN-dist"]].mean().round(3).to_dict(orient="index")

# false rejection on known test records
fr = []
for r in C:
    h = g(r, "results", "HARBOUR2")
    fr.append(dict(dataset=r["dataset"], kind="in-distribution" if r["split"] == "E1-random" else "known records, unknown split",
                   rej2=h["reject_rate_known"], rej1=g(r, "results", "HARBOUR", "reject_rate_known"),
                   det2=h.get("detect_unknown", np.nan), det1=g(r, "results", "HARBOUR", "detect_unknown"), tau=h.get("tau")))
FR = pd.DataFrame(fr)
FR.to_csv(f"{OUT}/csv/c_reject.csv", index=False)
NUM["c_reject"] = FR.groupby(["dataset", "kind"])[["rej2", "rej1", "det2", "det1"]].mean().round(3).reset_index().to_dict(orient="records")
NUM["c_reject_overall"] = dict(rej2_e1=round(FR[FR.kind == "in-distribution"].rej2.mean(), 4),
                               rej2_all=round(FR.rej2.mean(), 4),
                               rej2_range=(round(FR.rej2.min(), 3), round(FR.rej2.max(), 3)),
                               rej1_all=round(FR.rej1.mean(), 4),
                               det2=round(FR.det2.mean(), 3), det1=round(FR.det1.mean(), 3))

# accuracy: in-distribution macro-F1, mean over seeds
M = ["HARBOUR2", "HARBOUR", "Poisson", "LogReg", "kNN", "RF", "XGBoost", "MLP", "ResNet", "FT-Transformer"]
acc = []
for r in C:
    if r["split"] != "E1-random":
        continue
    for m in M:
        acc.append(dict(dataset=r["dataset"], seed=r["seed"], method=m, f1=r["results"][m]["macro_f1"],
                        bal=r["results"][m]["bal_acc"], ece=r["results"][m]["ece"]))
A = pd.DataFrame(acc)
AF = A.pivot_table(index="dataset", columns="method", values="f1")[M]
AF.to_csv(f"{OUT}/csv/c_f1.csv")
base_cols = [m for m in M if m not in ("HARBOUR2", "HARBOUR")]
AF["best_baseline"] = AF[base_cols].max(axis=1)
AF["best_name"] = AF[base_cols].idxmax(axis=1)
AF["gap"] = AF["best_baseline"] - AF["HARBOUR2"]
NUM["c_acc_gap"] = AF[["gap", "best_name"]].round(4).to_dict(orient="index")
NUM["c_acc_within_002"] = int((AF["gap"] <= 0.02).sum())
NUM["c_f1_rank"] = AF[M].rank(axis=1, ascending=False).mean().sort_values().round(2).to_dict()
AE = A.pivot_table(index="dataset", columns="method", values="ece")[["HARBOUR2", "HARBOUR"]]
NUM["c_ece"] = AE.round(4).to_dict(orient="index")

# selective risk at 80% coverage on unknown splits
sel = []
for r in C:
    if r["split"] == "E1-random":
        continue
    R_ = r["results"]
    sel.append(dict(dataset=r["dataset"], split=r["split"],
                    **{"HARBOUR2-R": g(R_, "HARBOUR2", "sel_R", "risk_at_80"), "HARBOUR-C": g(R_, "HARBOUR", "sel_C", "risk_at_80"),
                       "XGB+kNN": g(R_, "_XGB+kNN-combined", "sel", "risk_at_80"), "XGBoost-MSP": g(R_, "XGBoost", "sel_msp", "risk_at_80"),
                       "MLP-MSP": g(R_, "MLP", "sel_msp", "risk_at_80"), "FT-T-MSP": g(R_, "FT-Transformer", "sel_msp", "risk_at_80")}))
SEL = pd.DataFrame(sel)
NUM["c_sel_mean"] = SEL.drop(columns=["dataset", "split"]).mean().round(3).to_dict()

# ============================================================ post hoc: six main-benchmark datasets (E1E2 + E1E2v2)
E = {r["key"].split("|", 1)[1]: r for r in read("E1E2")}
V = {r["key"].split("|", 1)[1]: r for r in read("E1E2v2")}
merged = []
for k, r in E.items():
    if k in V:
        r = json.loads(json.dumps(r))
        r["results"]["HARBOUR2"] = V[k]["results"]["HARBOUR2"]
        if "_input_scores" in V[k]["results"] and not r["results"].get("_input_scores"):
            r["results"]["_input_scores"] = V[k]["results"]["_input_scores"]
        merged.append(r)
NUM["p_merged_rows"] = len(merged)
OP = ood_frame([r for r in merged if r["results"]["HARBOUR2"].get("ood_R")])
OP.to_csv(f"{OUT}/csv/p_ood_all.csv", index=False)
NUM["p_n_splits"] = len(OP)
pmean = OP.drop(columns=["dataset", "split"]).mean().sort_values(ascending=False)
NUM["p_ood_mean"] = pmean.round(3).to_dict()
NUM["p_R_vs_HC"] = paired(OP["HARBOUR2-R"], OP["HARBOUR-C"])
NUM["p_R_vs_XGBkNN"] = paired(OP["HARBOUR2-R"], OP["XGB+kNN"])
NUM["p_R_vs_RFMSP"] = paired(OP["HARBOUR2-R"], OP["RF-MSP"])
NUM["p_R_vs_kNNdist"] = paired(OP["HARBOUR2-R"], OP["kNN-dist"])
NUM["p_ood_by_ds"] = OP.groupby("dataset")[["HARBOUR2-R", "HARBOUR2-e", "HARBOUR2-gap", "HARBOUR-C", "XGB+kNN", "RF-MSP", "kNN-dist"]].mean().round(3).to_dict(orient="index")
pf = []
for r in merged:
    pf.append(dict(dataset=r["dataset"], split=r["split"], f1_2=r["results"]["HARBOUR2"]["macro_f1"], f1_1=r["results"]["HARBOUR"]["macro_f1"],
                   rej2=r["results"]["HARBOUR2"]["reject_rate_known"], rej1=r["results"]["HARBOUR"]["reject_rate_known"] if "reject_rate_known" in r["results"]["HARBOUR"] else np.nan,
                   ece2=r["results"]["HARBOUR2"]["ece"], ece1=r["results"]["HARBOUR"]["ece"]))
PF = pd.DataFrame(pf)
NUM["p_f1_diff_mean"] = round(float((PF.f1_2 - PF.f1_1).mean()), 4)
NUM["p_f1_diff_absmax"] = round(float((PF.f1_2 - PF.f1_1).abs().max()), 4)
NUM["p_ece"] = dict(h2=round(PF[PF.split == "E1-random"].ece2.mean(), 4), h1=round(PF[PF.split == "E1-random"].ece1.mean(), 4))
NUM["p_reject"] = PF.assign(kind=np.where(PF.split == "E1-random", "E1", "shift/unknown")).groupby(["dataset", "kind"])[["rej2", "rej1"]].mean().round(3).reset_index().to_dict(orient="records")
NUM["p_reject_e1_mean"] = round(PF[PF.split == "E1-random"].rej2.mean(), 4)
NUM["p_reject_shift_range"] = (round(PF[PF.split != "E1-random"].rej2.min(), 3), round(PF[PF.split != "E1-random"].rej2.max(), 3))
psel = []
for r in merged:
    if r["split"] == "E1-random":
        continue
    R_ = r["results"]
    psel.append({"HARBOUR2-R": g(R_, "HARBOUR2", "sel_R", "risk_at_80"), "HARBOUR-C": g(R_, "HARBOUR", "sel_C", "risk_at_80"),
                 "XGB+kNN": g(R_, "_XGB+kNN-combined", "sel", "risk_at_80"), "MLP-MSP": g(R_, "MLP", "sel_msp", "risk_at_80")})
NUM["p_sel_mean"] = pd.DataFrame(psel).mean().round(3).to_dict()

json.dump(NUM, open(f"{OUT}/numbers_h2.json", "w"), indent=1, default=float)
print(json.dumps(NUM, indent=1, default=float))
