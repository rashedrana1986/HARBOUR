"""HARBOUR experiments (all studies reported in the article).

Examples
  python scripts/run_round2.py --exp E1E2 --datasets heart beans
  python scripts/run_round2.py --exp E3 --datasets beans --seeds 0 1 2
  python scripts/run_round2.py --exp E1E2 --datasets heart --quick       # fast test
Experiments
  E1E2 : in-distribution (E1, several seeds) and shift / unknown classes (E2)
  E3   : label efficiency (random, k-center, Algorithm 3 selection) + Theorem 1 bound check
  E4   : explanation faithfulness and cost (anchor removal; KernelSHAP / TreeSHAP)
  E5   : ablations of HARBOUR components
  E8   : runtime and memory on Covertype
  (E6 fairness is computed from the saved Diabetes predictions by summarise_r2.py)
Results are appended to <out>/r2_<exp>.jsonl after every run; finished runs are skipped
when the command is repeated, so a stopped session can simply be restarted.
"""
import os, sys, json, time, argparse, warnings, traceback
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from harbour.core import HARBOUR, HARBOUR2
from harbour.datasets import (Prep, load_unsw, load_nsl, load_heart, load_diabetes, load_beans, load_covtype)
from harbour.evaluation import (strat_sample, fit_cal_sel, cls_metrics, ood_metrics, selective, ecdf, margin_of,
                                InputScorers, thm1_constants, dirichlet_energy)
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, balanced_accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight

try:
    import torch
    CUDA = torch.cuda.is_available()
except Exception:
    torch, CUDA = None, False

# ====================================================================== settings
ARGS = None
CAPS = dict(fit=20000, cal=3000, sel=3000, test=20000)


def nn_epochs():
    return 15 if ARGS.quick else 200


GRIDS = {
    "HARBOUR": [dict(mu=mu, prior=pr) for mu in (0.1, 0.3, 1.0, 3.0) for pr in (0.0, 1.0)],
    "HARBOUR2": [dict(mu=mu, prior=pr) for mu in (0.1, 0.3, 1.0, 3.0) for pr in (0.0, 1.0)],
    "LogReg": [dict(C=C, cw=cw) for C in (0.01, 0.1, 1.0, 10.0) for cw in (None, "balanced")],
    "kNN": [dict(k=k, w=w) for k in (5, 15, 30, 50) for w in ("uniform", "distance")],
    "RF": [dict(mf=mf, leaf=l, cw=cw) for mf in ("sqrt", 0.3) for l in (1, 5) for cw in (None, "balanced_subsample")],
    "XGBoost": [dict(depth=d, lr=lr, bal=b) for d in (4, 8) for lr in (0.05, 0.1) for b in (False, True)],
    "MLP": [dict(width=w, dropout=dr, balanced=b) for w in (256, 512) for dr in (0.1, 0.3) for b in (False, True)],
    "ResNet": [dict(d=d, dropout=dr, balanced=b) for d in (128, 256) for dr in (0.1, 0.3) for b in (False, True)],
    "FT-Transformer": [dict(d_token=dt, n_layers=nl, balanced=b) for dt in (64, 128) for nl in (2, 3) for b in (False, True)],
    "Poisson": [dict()],      # near-pure Neumann reference, not tuned
    "TabPFN": [dict()],       # optional, not tuned
}
NEURAL = ("MLP", "ResNet", "FT-Transformer")


# ====================================================================== model factory
class SKWrap:
    def __init__(self, m, name):
        self.m, self.name = m, name

    def fit(self, Xf, yf, Xc, yc):
        self.classes_ = np.unique(yf)
        self.m.fit(Xf, np.searchsorted(self.classes_, yf))
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(X)


class XGBWrap:
    def __init__(self, cfg, seed):
        self.cfg, self.seed = cfg, seed

    def fit(self, Xf, yf, Xc, yc):
        from xgboost import XGBClassifier
        self.classes_ = np.unique(yf)
        yi = np.searchsorted(self.classes_, yf)
        ok = np.isin(yc, self.classes_)
        kw = dict(n_estimators=60 if ARGS.quick else 2000, max_depth=self.cfg["depth"], learning_rate=self.cfg["lr"],
                  tree_method="hist", random_state=self.seed, verbosity=0, early_stopping_rounds=50,
                  n_jobs=-1, device="cuda" if CUDA else "cpu")
        if len(self.classes_) > 2:
            kw["num_class"] = len(self.classes_)
        self.m = XGBClassifier(**kw)
        sw = compute_sample_weight("balanced", yi) if self.cfg["bal"] else None
        self.m.fit(Xf, yi, sample_weight=sw, eval_set=[(Xc[ok], np.searchsorted(self.classes_, yc[ok]))], verbose=False)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(X)


def make(name, cfg, seed):
    if name == "HARBOUR":
        return HARBOUR(random_state=seed, **cfg)
    if name == "HARBOUR2":
        return HARBOUR2(random_state=seed, **cfg)        # rule "max", fixed by scripts/synthetic_suite.py
    if name == "Poisson":
        return HARBOUR(operator="poisson", grounded=False, random_state=seed)
    if name == "LogReg":
        return SKWrap(LogisticRegression(C=cfg["C"], class_weight=cfg["cw"], max_iter=2000), name)
    if name == "kNN":
        return SKWrap(KNeighborsClassifier(n_neighbors=cfg["k"], weights=cfg["w"], n_jobs=-1), name)
    if name == "RF":
        return SKWrap(RandomForestClassifier(n_estimators=100 if ARGS.quick else 300, max_features=cfg["mf"],
                                             min_samples_leaf=cfg["leaf"], class_weight=cfg["cw"], n_jobs=-1,
                                             random_state=seed), name)
    if name == "XGBoost":
        return XGBWrap(cfg, seed)
    if name in NEURAL:
        from harbour.neural import TorchTabular
        kw = dict(cfg); bal = kw.pop("balanced")
        if name == "MLP":
            kw = dict(width=kw["width"], dropout=kw["dropout"])
        return TorchTabular(name, balanced=bal, random_state=seed, max_epochs=nn_epochs(), **kw)
    if name == "TabPFN":
        from harbour.neural import TabPFNWrapper
        return TabPFNWrapper(random_state=seed)
    raise ValueError(name)


def methods():
    m = ["HARBOUR", "Poisson", "LogReg", "kNN", "RF", "XGBoost", "MLP", "ResNet", "FT-Transformer"]
    if ARGS.exp in ("E1E2v2", "E2C"):           # the final rejection layer (class HARBOUR2) is evaluated here
        m.insert(1, "HARBOUR2")
    if ARGS.tabpfn:
        m.append("TabPFN")
    if ARGS.methods:
        m = [x for x in m if x in ARGS.methods]
    return m


# ====================================================================== io
def out_path(exp):
    os.makedirs(ARGS.out, exist_ok=True)
    return os.path.join(ARGS.out, f"r2_{exp}.jsonl")


def done_keys(exp):
    p = out_path(exp)
    if not os.path.exists(p):
        return set()
    keys = set()
    for line in open(p):
        try:
            r = json.loads(line); keys.add(r["key"])
        except Exception:
            pass
    return keys


def write_row(exp, row):
    with open(out_path(exp), "a") as f:
        f.write(json.dumps(row, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")


def log(msg):
    stamp = time.strftime("%H:%M:%S")
    print(f"[{stamp}] {msg}", flush=True)
    with open(os.path.join(ARGS.out, "r2_log.txt"), "a") as f:
        f.write(f"[{stamp}] {msg}\n")


# ====================================================================== tuning
def tuned_path():
    return os.path.join(ARGS.out, "tuned_configs.json")


def load_tuned():
    p = tuned_path()
    return json.load(open(p)) if os.path.exists(p) else {}


def tune_dataset(dsname, Xf, yf, Xc, yc, Xs, ys, seed):
    """Equal budget (8 configurations) per tuned method; selection by macro-F1 on the selection split."""
    tuned = load_tuned()
    tuned.setdefault(dsname, {})
    for name in methods():
        if name in tuned[dsname]:
            continue
        best, t0 = None, time.time()
        for cfg in GRIDS[name]:
            try:
                m = make(name, cfg, seed).fit(Xf, yf, Xc, yc)
                f = f1_score(ys, m.classes_[m.predict_proba(Xs).argmax(1)], average="macro")
            except Exception as e:
                log(f"  tune {dsname} {name} {cfg} failed: {e}")
                continue
            if best is None or f > best[0]:
                best = (f, cfg)
        if best is None:
            continue
        tuned[dsname][name] = dict(cfg=best[1], sel_macro_f1=best[0], tune_seconds=time.time() - t0)
        json.dump(tuned, open(tuned_path(), "w"), indent=1)
        log(f"  tuned {dsname} {name}: {best[1]} (sel F1 {best[0]:.3f}, {time.time() - t0:.0f}s)")
    return tuned[dsname]


# ====================================================================== one evaluation run
def run_once(exp, dsname, split, seed, Xpool, ypool, Xtest, ytest, unknown, cat, groups=None, tune=False, extra=None):
    key = f"{exp}|{dsname}|{split}|{seed}"
    if key in DONE:
        log(f"skip {key} (done)")
        return
    t_run = time.time()
    fit, cal, sel = fit_cal_sel(np.arange(len(ypool)), ypool, seed, CAPS)
    pre = Prep().fit(Xpool.iloc[fit], cat)
    Xf, yf = pre.transform(Xpool.iloc[fit]), ypool[fit]
    Xc, yc = pre.transform(Xpool.iloc[cal]), ypool[cal]
    Xs, ys = pre.transform(Xpool.iloc[sel]), ypool[sel]
    Xt = pre.transform(Xtest)
    if tune:
        tune_dataset(dsname, Xf, yf, Xc, yc, Xs, ys, seed)
    cfgs = load_tuned().get(dsname, {})
    known = np.isin(ytest, np.unique(yf)) if unknown is None else ~unknown
    unk = ~known
    res, preds = {}, {}
    for name in methods():
        cfg = cfgs.get(name, {}).get("cfg", GRIDS[name][0])
        try:
            t0 = time.time(); m = make(name, cfg, seed).fit(Xf, yf, Xc, yc); ft = time.time() - t0
            t0 = time.time(); P = m.predict_proba(Xt); pt = time.time() - t0
        except Exception as e:
            log(f"  {name} failed on {key}: {e}"); traceback.print_exc(); continue
        classes = m.classes_
        r = cls_metrics(ytest[known], P[known], classes) if known.any() else {}
        r.update(cfg=cfg, fit_time=ft, predict_time=pt)
        correct = (classes[P.argmax(1)] == ytest) & known
        r["sel_msp"] = selective(correct, P.max(1))
        preds[name + "_P"] = P.astype(np.float32)
        if name == "HARBOUR":
            sc = m.score(Xt)
            r["sel_S"] = selective(correct, -sc["S"])
            r["sel_C"] = selective(correct, -(sc["C"] + 1e-6 * sc["S"]))
            r["reject_rate_known"] = float(sc["reject"][known].mean()) if known.any() else None
            r["n_components"] = [L["n_comp"] for L in m.layers]
            r["cg_iters"] = int(getattr(m.layers[-1]["G"], "cg_iters", -1))
            acc_known = (classes[P.argmax(1)] == ytest)[known & ~sc["reject"]]
            r["acc_on_accepted_known"] = float(acc_known.mean()) if acc_known.size else None
            for s in ("S", "C", "E", "margin"):
                preds["HARBOUR_" + s] = sc[s].astype(np.float32)
            if unk.any():
                r["detect_unknown"] = float(sc["reject"][unk].mean())
                for s in ("S", "C", "E"):
                    r[f"ood_{s}"] = ood_metrics(sc[s][known], sc[s][unk])
                r["ood_margin"] = ood_metrics(-sc["margin"][known], -sc["margin"][unk])
        if name == "HARBOUR2":
            sc = m.score(Xt)
            r["sel_R"] = selective(correct, -sc["R"])
            r["reject_rate_known"] = float(sc["reject"][known].mean()) if known.any() else None
            acc_known = (classes[P.argmax(1)] == ytest)[known & ~sc["reject"]]
            r["acc_on_accepted_known"] = float(acc_known.mean()) if acc_known.size else None
            r["tau"] = float(m.tau_)
            for s in ("R", "e", "gap", "S"):
                preds["HARBOUR2_" + s] = np.asarray(sc[s]).astype(np.float32)
            if unk.any():
                r["detect_unknown"] = float(sc["reject"][unk].mean())
                r["ood_R"] = ood_metrics(sc["R"][known], sc["R"][unk])
                r["ood_e"] = ood_metrics(sc["e"][known], sc["e"][unk])
                r["ood_gap"] = ood_metrics(-sc["gap"][known], -sc["gap"][unk])
                r["ood_S"] = ood_metrics(sc["S"][known], sc["S"][unk])
        if unk.any():
            msp = 1 - P.max(1)
            r["ood_msp"] = ood_metrics(msp[known], msp[unk])
            if hasattr(m, "energy"):
                en = m.energy(Xt); preds[name + "_energy"] = en.astype(np.float32)
                r["ood_energy"] = ood_metrics(en[known], en[unk])
        if name == "XGBoost":
            preds["_xgb_margin_cal"] = margin_of(m.predict_proba(Xc)).astype(np.float32)
        res[name] = r
    # input-space unknown scores and the XGBoost combined score (same construction as HARBOUR's C)
    scorers = InputScorers(Xf, yf, seed)
    st = scorers(Xt); sc_cal = scorers(Xc)
    for k, v in st.items():
        preds["input_" + k] = v.astype(np.float32)
    if "XGBoost" in res:
        Pg = preds["XGBoost_P"]
        Fd, Fm = ecdf(sc_cal["kNN-dist"]), ecdf(preds["_xgb_margin_cal"])
        Cx = np.maximum(Fd(st["kNN-dist"]), 1 - Fm(margin_of(Pg)))
        corr_x = (load_classes(yf)[Pg.argmax(1)] == ytest) & known
        res["_XGB+kNN-combined"] = dict(sel=selective(corr_x, -(Cx + 1e-6 * st["kNN-dist"])))
        if unk.any():
            res["_XGB+kNN-combined"]["ood"] = ood_metrics(Cx[known], Cx[unk])
    if unk.any():
        res["_input_scores"] = {k: ood_metrics(v[known], v[unk]) for k, v in st.items()}
    row = dict(key=key, exp=exp, dataset=dsname, split=split, seed=seed, n_fit=len(fit), n_cal=len(cal),
               n_sel=len(sel), n_test=len(ytest), n_unknown=int(unk.sum()), dims=int(Xf.shape[1]),
               device="cuda" if CUDA else "cpu", run_seconds=time.time() - t_run, results=res)
    if extra:
        row.update(extra)
    write_row(exp, row)
    if ARGS.save_preds:
        pdir = os.path.join(ARGS.out, "preds"); os.makedirs(pdir, exist_ok=True)
        g = {f"group_{k}": np.asarray(v).astype(str) for k, v in (groups or {}).items()}
        np.savez_compressed(os.path.join(pdir, key.replace("|", "__").replace("/", "-").replace(">", "to") + ".npz"),
                            y=np.asarray(ytest).astype(str), unknown=unk, classes=np.unique(yf).astype(str), **preds, **g)
    msg = " ".join(f"{k}={v.get('macro_f1', float('nan')):.3f}" for k, v in res.items() if not k.startswith("_"))
    if unk.any() and "HARBOUR" in res:
        msg += f" | unknown AUROC H-C={res['HARBOUR']['ood_C']['ood_auroc']:.3f}"
    if unk.any() and "HARBOUR2" in res:
        msg += f" | unknown AUROC H2={res['HARBOUR2']['ood_R']['ood_auroc']:.3f}"
        if "_XGB+kNN-combined" in res:
            msg += f" XGB+kNN={res['_XGB+kNN-combined']['ood']['ood_auroc']:.3f}"
    log(f"done {key} [{time.time() - t_run:.0f}s] {msg}")


def load_classes(y):
    return np.unique(y)


# ====================================================================== dataset specs
def specs(ds):
    """Yield (split_name, Xpool, ypool, Xtest, ytest, unknown_mask, cat, groups) for E2, and the E1 pool."""
    if ds == "heart":
        d = load_heart(); Xc_, yc_ = d["sites"]["Cleveland"]
        e1 = ("Heart", Xc_, yc_, d["cat"], None)
        e2 = [(f"Cleveland->{s}", Xc_, yc_, d["sites"][s][0], d["sites"][s][1], None, d["cat"], None)
              for s in ("Hungary", "Switzerland", "VA")]
        return e1, e2
    if ds == "beans":
        d = load_beans(); X, y = d["X"], d["y"]
        e2 = []
        for held in sorted(np.unique(y)):
            kn = y != held; idx = np.where(kn)[0]
            tr, te = train_test_split(idx, test_size=0.3, stratify=y[idx], random_state=0)
            tidx = np.r_[te, np.where(~kn)[0]]
            e2.append((f"leave-out-{held}", X.iloc[tr].reset_index(drop=True), y[tr],
                       X.iloc[tidx].reset_index(drop=True), y[tidx], ~kn[tidx], [], None))
        return ("DryBean", X, y, [], None), e2
    if ds == "diabetes":
        d = load_diabetes(); X, y, src = d["X"], d["y"], d["source"]
        er, ref = src == 7, src == 1
        age_band = np.where(d["age"] >= 6, "60+", "<60")
        G = dict(sex=d["sex"], age=age_band, race=d["race"])
        Xer, yer = X[er].reset_index(drop=True), y[er]
        Ger = {k: v[er] for k, v in G.items()}
        ri = strat_sample(np.arange(ref.sum()), y[ref], CAPS["test"], 0)
        Xr, yr = X[ref].reset_index(drop=True).iloc[ri].reset_index(drop=True), y[ref][ri]
        Gr = {k: v[ref][ri] for k, v in G.items()}
        return ("Diabetes", Xer, yer, d["cat"], Ger), [("ER->PhysicianReferral", Xer, yer, Xr, yr, None, d["cat"], Gr)]
    if ds == "nsl":
        d = load_nsl()
        return (("NSL-KDD", d["train"], d["ytrain"], d["cat"], None),
                [("KDDTrain+->KDDTest+", d["train"], d["ytrain"], d["test"], d["ytest"], d["test_novel"], d["cat"], None)])
    if ds == "unsw":
        d = load_unsw(); e2 = []
        for fam in sorted(set(d["ytrain"]) - {"Normal"}):
            keep = d["ytrain"] != fam
            kt = np.where(d["ytest"] != fam)[0]; ut = np.where(d["ytest"] == fam)[0]
            kt = strat_sample(kt, d["ytest"][kt], CAPS["test"], 0)
            ut = np.random.default_rng(0).choice(ut, min(5000, len(ut)), replace=False)
            tidx = np.r_[kt, ut]
            e2.append((f"leave-out-{fam}", d["train"][keep].reset_index(drop=True), d["ytrain"][keep],
                       d["test"].iloc[tidx].reset_index(drop=True), d["ytest"][tidx],
                       np.r_[np.zeros(len(kt), bool), np.ones(len(ut), bool)], d["cat"], None))
        return ("UNSW-NB15", d["train"], d["ytrain"], d["cat"], None), e2
    if ds == "covtype":
        d = load_covtype(); X, y, area = d["X"], d["y"], d["area"]
        src = np.isin(area, [1, 3])
        si = strat_sample(np.arange(src.sum()), y[src], 100000, 0)
        Xs, ys = X[src].reset_index(drop=True).iloc[si].reset_index(drop=True), y[src][si]
        e2 = []
        for a in (2, 4):
            ai = strat_sample(np.arange((area == a).sum()), y[area == a], CAPS["test"], 0)
            Xa, ya = X[area == a].reset_index(drop=True).iloc[ai].reset_index(drop=True), y[area == a][ai]
            e2.append((f"areas1+3->area{a}", Xs, ys, Xa, ya, ~np.isin(ya, np.unique(ys)), [], None))
        return ("Covertype", Xs, ys, [], None), e2
    if ds in FRESH:
        X, y = load_pmlb(ds)
        r = np.random.default_rng(0)
        cls, cnt = np.unique(y, return_counts=True)
        elig = cls[cnt >= 30]
        held_out = sorted(r.choice(elig, min(6, len(elig)), replace=False).tolist())
        e2 = []
        for held in held_out:
            kn = y != held; idx = np.where(kn)[0]
            tr, te = train_test_split(idx, test_size=0.3, stratify=y[idx], random_state=0)
            tidx = np.r_[te, np.where(~kn)[0]]
            e2.append((f"leave-out-{held}", X.iloc[tr].reset_index(drop=True), y[tr],
                       X.iloc[tidx].reset_index(drop=True), y[tidx], ~kn[tidx], [], None))
        return (FRESH[ds], X, y, [], None), e2
    raise ValueError(ds)


FRESH = {"satimage": "Satimage", "soybean": "Soybean", "ann_thyroid": "Thyroid", "dermatology": "Dermatology",
         "pendigits": "Pendigits"}


def load_pmlb(name):
    """Fresh confirmation datasets (PMLB copies; see scripts/get_data.py)."""
    from harbour.datasets import RAW
    df = pd.read_csv(os.path.join(os.path.dirname(RAW), "pmlb", f"{name}.tsv.gz"), sep="\t", compression="gzip")
    y = df["target"].values
    return df.drop(columns="target").reset_index(drop=True), y


def e1_split(X, y, seed):
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.3, stratify=y, random_state=seed)
    te = strat_sample(te, y[te], CAPS["test"], seed)
    return tr, te


# ====================================================================== experiments
def exp_E1E2(ds):
    (name, X, y, cat, G), e2 = specs(ds)
    seeds = ARGS.seeds if ARGS.seeds else (list(range(10)) if ds == "heart" else
                                           [0, 1, 2] if ds in FRESH else [0, 1, 2, 3, 4])
    if ARGS.quick:
        seeds = seeds[:1]
    for i, seed in enumerate(seeds):
        tr, te = e1_split(X, y, seed)
        grp = {k: v[te] for k, v in G.items()} if G else None
        run_once(ARGS.exp, name, "E1-random", seed, X.iloc[tr].reset_index(drop=True), y[tr],
                 X.iloc[te].reset_index(drop=True), y[te], np.zeros(len(te), bool), cat, grp, tune=(i == 0))
    for (split, Xp, yp, Xt, yt, unk, cat2, grp) in (e2[:2] if ARGS.quick else e2):
        run_once(ARGS.exp, name, split, 0, Xp, yp, Xt, yt, unk, cat2, grp)


def _labelled_subset(strategy, Xf, yf, B, seed):
    r = np.random.default_rng(seed)
    if strategy == "random":
        return np.sort(r.choice(len(yf), B, replace=False))
    if strategy == "kcenter":
        S = [int(r.integers(len(Xf)))]; dmin = ((Xf - Xf[S[0]]) ** 2).sum(1)
        for _ in range(B - 1):
            S.append(int(np.argmax(dmin))); dmin = np.minimum(dmin, ((Xf - Xf[S[-1]]) ** 2).sum(1))
        return np.array(sorted(set(S)))
    if strategy == "alg3":
        # Algorithm 3: balanced k-medoids. Equal-size clusters keep the terminal load n_max small;
        # central medoids keep the path length R small (Theorem 1 constants).
        from sklearn.cluster import MiniBatchKMeans
        km = MiniBatchKMeans(B, random_state=seed, n_init=3, batch_size=4096).fit(Xf)
        # medoid of each centre = nearest data point (memory-safe neighbour search)
        from sklearn.neighbors import NearestNeighbors
        S = np.unique(NearestNeighbors(n_neighbors=1, n_jobs=-1).fit(Xf).kneighbors(km.cluster_centers_)[1][:, 0])
        return np.sort(S)
    raise ValueError(strategy)


def exp_E3(ds):
    from sklearn.semi_supervised import LabelSpreading
    (name, X, y, cat, G), _ = specs(ds)
    tuned = load_tuned().get(name, {})
    hcfg = tuned.get("HARBOUR", {}).get("cfg", dict(mu=1.0, prior=0.0))
    seeds = ARGS.seeds if ARGS.seeds else [0, 1, 2]
    fracs = [0.05, 0.2] if ARGS.quick else [0.01, 0.05, 0.10, 0.20]
    for seed in (seeds[:1] if ARGS.quick else seeds):
        tr, te = e1_split(X, y, seed)
        fit, cal, sel = fit_cal_sel(tr, y, seed, dict(fit=min(CAPS["fit"], 10000), cal=CAPS["cal"], sel=CAPS["sel"]))
        pre = Prep().fit(X.iloc[fit], cat)
        Xf, yf, Xt, yt = pre.transform(X.iloc[fit]), y[fit], pre.transform(X.iloc[te]), y[te]
        Xc_all, yc_all = pre.transform(X.iloc[cal]), y[cal]
        for frac in fracs:
            B = max(2 * len(np.unique(yf)), int(frac * len(yf)))
            for strat in ("random", "kcenter", "alg3"):
                key = f"E3|{name}|{strat}|{frac}|{seed}"
                if key in DONE:
                    continue
                t0 = time.time()
                S = _labelled_subset(strat, Xf, yf, B, seed)
                ci = strat_sample(np.arange(len(yc_all)), yc_all, max(len(S), 30), seed)   # realistic labelled calibration size
                Xc, yc = Xc_all[ci], yc_all[ci]
                ylab = yf[S]
                res = {}
                try:
                    ysemi_num = np.full(len(yf), -1); cls = np.unique(ylab); ysemi_num[S] = np.searchsorted(cls, ylab)
                    h = HARBOUR(random_state=seed, **hcfg).fit(Xf, ysemi_num, Xc[np.isin(yc, cls)], np.searchsorted(cls, yc[np.isin(yc, cls)]))
                    Pt = h.predict_proba(Xt); pred = cls[h.classes_[Pt.argmax(1)]]
                    res["HARBOUR-semi"] = dict(macro_f1=f1_score(yt, pred, average="macro"), bal_acc=balanced_accuracy_score(yt, pred))
                    # Theorem 1 / Corollary 1 check on the fit graph
                    W = h.layers[0]["G"].W
                    cst = thm1_constants(W, S)
                    Pf = h.predict_proba(Xf); Yf = (np.searchsorted(cls, yf)[:, None] == np.arange(len(cls))[None, :]).astype(float)
                    valid = np.isin(yf, cls)
                    E = Pf - Yf; E[~valid] = 0
                    lhs = float((E ** 2).sum())
                    rhs = sum(2 * cst["n_max"] * float((E[S, c] ** 2).sum())
                              + 4 * cst["R"] * cst["K_W"] * (dirichlet_energy(W, Pf[:, c]) + dirichlet_energy(W, Yf[:, c]))
                              for c in range(len(cls)))
                    res["theorem1"] = dict(**cst, lhs=lhs, rhs=rhs, holds=bool(lhs <= rhs + 1e-9))
                except Exception as e:
                    log(f"  HARBOUR-semi failed {key}: {e}")
                try:
                    cls = np.unique(ylab); ysn = np.full(len(yf), -1); ysn[S] = np.searchsorted(cls, ylab)
                    p = HARBOUR(operator="poisson", source="cell", grounded=False, random_state=seed).fit(Xf, ysn, Xc[np.isin(yc, cls)], np.searchsorted(cls, yc[np.isin(yc, cls)]))
                    pred = cls[p.predict(Xt)]
                    res["Poisson-learning"] = dict(macro_f1=f1_score(yt, pred, average="macro"), bal_acc=balanced_accuracy_score(yt, pred))
                except Exception as e:
                    log(f"  Poisson failed {key}: {e}")
                try:
                    cls = np.unique(ylab); ysn = np.full(len(yf), -1); ysn[S] = np.searchsorted(cls, ylab)
                    ls = LabelSpreading(kernel="knn", n_neighbors=10, max_iter=100).fit(Xf, ysn)
                    pred = cls[ls.predict(Xt)]
                    res["LabelSpreading"] = dict(macro_f1=f1_score(yt, pred, average="macro"), bal_acc=balanced_accuracy_score(yt, pred))
                except Exception as e:
                    log(f"  LabelSpreading failed {key}: {e}")
                for bname in ("XGBoost", "MLP", "FT-Transformer"):
                    if ARGS.methods and bname not in ARGS.methods:
                        continue
                    try:
                        cfg = tuned.get(bname, {}).get("cfg", GRIDS[bname][0])
                        okc = np.isin(yc, np.unique(ylab))
                        m = make(bname, cfg, seed).fit(Xf[S], ylab, Xc[okc], yc[okc])
                        pred = m.classes_[m.predict_proba(Xt).argmax(1)]
                        res[bname + "-labelled-only"] = dict(macro_f1=f1_score(yt, pred, average="macro"), bal_acc=balanced_accuracy_score(yt, pred))
                    except Exception as e:
                        log(f"  {bname} failed {key}: {e}")
                write_row("E3", dict(key=key, exp="E3", dataset=name, strategy=strat, frac=frac, n_labelled=int(len(S)),
                                     seed=seed, results=res, seconds=time.time() - t0))
                DONE.add(key)
                log(f"done {key} " + " ".join(f"{k}={v.get('macro_f1', float('nan')):.3f}" for k, v in res.items() if "macro_f1" in v))


def exp_E4(ds):
    import shap
    (name, X, y, cat, G), _ = specs(ds)
    key = f"E4|{name}|seed0|0"
    if key in DONE:
        return
    tuned = load_tuned().get(name, {})
    hcfg = tuned.get("HARBOUR", {}).get("cfg", dict(mu=1.0, prior=0.0))
    tr, te = e1_split(X, y, 0)
    fit, cal, sel = fit_cal_sel(tr, y, 0, CAPS)
    pre = Prep().fit(X.iloc[fit], cat)
    Xf, yf, Xc, yc, Xt, yt = (pre.transform(X.iloc[fit]), y[fit], pre.transform(X.iloc[cal]), y[cal],
                              pre.transform(X.iloc[te]), y[te])
    n_exp = 5 if ARGS.quick else ARGS.n_explain
    r = np.random.default_rng(0); pts = r.choice(len(Xt), n_exp, replace=False)
    out = {}
    h = HARBOUR(random_state=0, **hcfg).fit(Xf, yf, Xc, yc)
    t0 = time.time(); att = h.attributions(Xt[:200]); out["harbour_seconds_per_explanation"] = (time.time() - t0) / min(200, len(Xt))
    out["harbour_efficiency_max_error"] = float(np.abs(att["phi"].sum(1) - att["u"]).max())
    # anchor-cell removal: remove the 3 most positive cells vs 3 random cells of the predicted class, refit
    att = h.attributions(Xt[pts]); drops_top, drops_rand = [], []
    for q, i in enumerate(pts):
        c = att["pred"][q]; cls_anchors = np.where(att["acls"] == c)[0]
        if len(cls_anchors) < 4:
            continue
        order = cls_anchors[np.argsort(-att["phi"][q, cls_anchors])]
        top = order[:3]; rnd = r.choice(cls_anchors, 3, replace=False)
        p0 = h.predict_proba(Xt[i:i + 1])[0, c]
        for sel_cells, store in ((top, drops_top), (rnd, drops_rand)):
            rm = np.unique(np.concatenate([att["cells"][j] for j in sel_cells]))
            keep = np.setdiff1d(np.arange(len(yf)), rm)
            h2 = HARBOUR(random_state=0, **hcfg).fit(Xf[keep], yf[keep], Xc, yc)
            c2 = np.searchsorted(h2.classes_, h.classes_[c])
            p1 = h2.predict_proba(Xt[i:i + 1])[0, c2] if c2 < len(h2.classes_) else 0.0
            store.append(float(p0 - p1))
    out["cell_removal"] = dict(n_points=len(drops_top), mean_drop_top3=float(np.mean(drops_top)) if drops_top else None,
                               mean_drop_random3=float(np.mean(drops_rand)) if drops_rand else None,
                               frac_top_greater=float(np.mean(np.array(drops_top) > np.array(drops_rand))) if drops_top else None)
    # feature attributions for XGBoost and MLP: cost and deletion faithfulness
    bg = shap.kmeans(Xf, 20)
    for bname in ("XGBoost", "MLP"):
        cfg = tuned.get(bname, {}).get("cfg", GRIDS[bname][0])
        m = make(bname, cfg, 0).fit(Xf, yf, Xc, yc)
        f = lambda Z: m.predict_proba(np.asarray(Z))
        ke = shap.KernelExplainer(f, bg)
        t0 = time.time(); sv = ke.shap_values(Xt[pts], nsamples=100 if ARGS.quick else 300, silent=True)
        kt = (time.time() - t0) / len(pts)
        pred = m.predict_proba(Xt[pts]).argmax(1)
        sv = np.stack(sv, -1) if isinstance(sv, list) else np.asarray(sv)
        phi = sv[np.arange(len(pts)), :, pred] if sv.ndim == 3 else sv
        rec = dict(kernelshap_seconds_per_explanation=kt)
        if bname == "XGBoost":
            te_ = shap.TreeExplainer(m.m)
            t0 = time.time(); _ = te_.shap_values(Xt[pts]); rec["treeshap_seconds_per_explanation"] = (time.time() - t0) / len(pts)
        mean_bg = Xf.mean(0); base = m.predict_proba(Xt[pts])[np.arange(len(pts)), pred]
        def deletion(order_fn):
            drops = []
            for kdel in range(1, 6):
                Z = Xt[pts].copy()
                for q in range(len(pts)):
                    feats = order_fn(q)[:kdel]; Z[q, feats] = mean_bg[feats]
                drops.append(float(np.mean(base - m.predict_proba(Z)[np.arange(len(pts)), pred])))
            return drops
        rec["deletion_drop_kernelshap_k1to5"] = deletion(lambda q: np.argsort(-phi[q]))
        rec["deletion_drop_random_k1to5"] = deletion(lambda q: r.permutation(Xt.shape[1]))
        out[bname] = rec
    write_row("E4", dict(key=key, exp="E4", dataset=name, results=out))
    log(f"done {key}: {json.dumps(out)[:300]}")


def exp_E5(ds):
    (name, X, y, cat, G), e2 = specs(ds)
    tuned = load_tuned().get(name, {})
    hcfg = tuned.get("HARBOUR", {}).get("cfg", dict(mu=1.0, prior=0.0))
    variants = {"full": dict(), "pure-Neumann(mu~0)": dict(operator="poisson"), "point-sources": dict(source="point"),
                "naive-extension": dict(grounded=False), "2-layers+hinge": dict(n_layers=2),
                "2-layers-no-hinge": dict(n_layers=2, lam=0.0)}
    tr, te = e1_split(X, y, 0)
    runs = [("E1-random", X.iloc[tr].reset_index(drop=True), y[tr], X.iloc[te].reset_index(drop=True), y[te],
             np.zeros(len(te), bool), cat)]
    runs += [(s, Xp, yp, Xt, yt, unk, c2) for (s, Xp, yp, Xt, yt, unk, c2, g) in e2 if unk is not None and unk.any()]
    for (split, Xp, yp, Xtest, ytest, unk, c2) in (runs[:2] if ARGS.quick else runs):
        key = f"E5|{name}|{split}|0"
        if key in DONE:
            continue
        fit, cal, sel = fit_cal_sel(np.arange(len(yp)), yp, 0, CAPS)
        pre = Prep().fit(Xp.iloc[fit], c2)
        Xf, yf, Xc, yc, Xt = pre.transform(Xp.iloc[fit]), yp[fit], pre.transform(Xp.iloc[cal]), yp[cal], pre.transform(Xtest)
        known = ~unk; res = {}
        for vname, vcfg in variants.items():
            cfg = dict(hcfg); cfg.update(vcfg)
            if cfg.get("operator") == "poisson":
                cfg.pop("mu", None)
            try:
                t0 = time.time(); h = HARBOUR(random_state=0, **cfg).fit(Xf, yf, Xc, yc); sc = h.score(Xt)
                rr = cls_metrics(ytest[known], sc["P"][known], h.classes_); rr["fit_time"] = time.time() - t0
                if unk.any():
                    rr["ood_S"] = ood_metrics(sc["S"][known], sc["S"][unk]); rr["ood_C"] = ood_metrics(sc["C"][known], sc["C"][unk])
                res[vname] = rr
            except Exception as e:
                log(f"  E5 {vname} failed: {e}")
        write_row("E5", dict(key=key, exp="E5", dataset=name, split=split, results=res))
        log(f"done {key} " + " ".join(f"{k}={v['macro_f1']:.3f}" for k, v in res.items()))


def exp_E8(ds="covtype"):
    import tracemalloc
    d = load_covtype(); X, y = d["X"], d["y"]
    sizes = [2000, 5000] if ARGS.quick else [10000, 25000, 50000, 100000, 200000]
    tuned = load_tuned().get("Covertype", {})
    for n in sizes:
        key = f"E8|Covertype|{n}|0"
        if key in DONE:
            continue
        idx = strat_sample(np.arange(len(y)), y, n + 25000, 0)
        idx = np.random.default_rng(0).permutation(idx)          # sampled indices are sorted: shuffle before splitting
        tr, te = idx[:n], idx[n:n + 20000]
        cal = tr[: max(500, n // 10)]; fit = tr[len(cal):]
        pre = Prep().fit(X.iloc[fit], [])
        Xf, yf, Xc, yc, Xt = pre.transform(X.iloc[fit]), y[fit], pre.transform(X.iloc[cal]), y[cal], pre.transform(X.iloc[te])
        res = {}
        hcfg = tuned.get("HARBOUR", {}).get("cfg", dict(mu=1.0, prior=0.0))
        tracemalloc.start(); t0 = time.time()
        h = HARBOUR(random_state=0, **hcfg).fit(Xf, yf, Xc, yc); ft = time.time() - t0
        t0 = time.time(); P = h.predict_proba(Xt); pt = time.time() - t0
        peak = tracemalloc.get_traced_memory()[1] / 1e9; tracemalloc.stop()
        res["HARBOUR"] = dict(fit_s=ft, predict_s=pt, peak_ram_gb=peak, macro_f1=f1_score(y[te], h.predict(Xt), average="macro"))
        for bname in ("XGBoost", "MLP", "FT-Transformer"):
            if ARGS.methods and bname not in ARGS.methods:
                continue
            cfg = tuned.get(bname, {}).get("cfg", GRIDS[bname][0])
            if CUDA:
                torch.cuda.reset_peak_memory_stats()
            t0 = time.time(); m = make(bname, cfg, 0).fit(Xf, yf, Xc, yc); ft = time.time() - t0
            t0 = time.time(); P = m.predict_proba(Xt); pt = time.time() - t0
            rec = dict(fit_s=ft, predict_s=pt, macro_f1=f1_score(y[te], m.classes_[P.argmax(1)], average="macro"))
            if hasattr(m, "epochs_"):
                rec["epochs"] = m.epochs_
            if CUDA:
                rec["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
            res[bname] = rec
        write_row("E8", dict(key=key, exp="E8", dataset="Covertype", n_train=n, device="cuda" if CUDA else "cpu",
                             gpu=torch.cuda.get_device_name(0) if CUDA else None, results=res))
        log(f"done {key} " + " ".join(f"{k}: fit {v['fit_s']:.1f}s" for k, v in res.items()))


# ====================================================================== main
def main():
    global ARGS, DONE
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=["E1E2", "E1E2v2", "E2C", "E3", "E4", "E5", "E8"])
    ap.add_argument("--datasets", nargs="+", default=["heart", "beans", "diabetes", "nsl", "unsw", "covtype"])
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--methods", nargs="+", default=None, help="restrict to these methods")
    ap.add_argument("--out", default=os.path.join(ROOT, "results_r2"))
    ap.add_argument("--quick", action="store_true", help="tiny settings for a fast end-to-end test")
    ap.add_argument("--tabpfn", action="store_true", help="also run TabPFN (pip install tabpfn)")
    ap.add_argument("--no_save_preds", dest="save_preds", action="store_false")
    ap.add_argument("--n_explain", type=int, default=20)
    ap.add_argument("--cap_fit", type=int, default=20000)
    ARGS = ap.parse_args()
    if ARGS.quick:
        CAPS.update(fit=2000, cal=400, sel=400, test=2000)
        if ARGS.out == os.path.join(ROOT, "results_r2"):
            ARGS.out = os.path.join(ROOT, "results_quick")
    else:
        CAPS["fit"] = ARGS.cap_fit
    os.makedirs(ARGS.out, exist_ok=True)
    DONE = done_keys(ARGS.exp)
    log(f"=== {ARGS.exp} on {ARGS.datasets} | device={'cuda:' + torch.cuda.get_device_name(0) if CUDA else 'cpu'} "
        f"| cpus={os.cpu_count()} | quick={ARGS.quick} | out={ARGS.out}")
    if ARGS.exp == "E1E2v2" and not ARGS.methods:
        ARGS.methods = ["HARBOUR2"]          # evaluates the final model on the main-benchmark splits
    if ARGS.exp == "E2C" and ARGS.datasets == ap.get_default("datasets"):
        ARGS.datasets = list(FRESH)          # fresh confirmation datasets
    fn = {"E1E2": exp_E1E2, "E1E2v2": exp_E1E2, "E2C": exp_E1E2, "E3": exp_E3, "E4": exp_E4,
          "E5": exp_E5, "E8": exp_E8}[ARGS.exp]
    if ARGS.exp == "E8":
        fn(); return
    for ds in ARGS.datasets:
        t0 = time.time()
        fn(ds)
        log(f"=== {ARGS.exp} {ds} finished in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
