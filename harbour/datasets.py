"""Loaders, preprocessing and fixed shift / unknown-class splits for the six core datasets."""
import numpy as np
import pandas as pd
import pyreadr
from sklearn.preprocessing import OneHotEncoder

import os
RAW = os.environ.get("HARBOUR_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw"))


# ------------------------------------------------------------ preprocessing
class Prep:
    """Fit on training data only: median imputation, log1p for skewed non-negative
    numeric columns, standardisation; binary 0/1 columns kept as 0/1; one-hot for
    categorical columns (rare levels grouped, unseen levels -> zeros)."""

    def fit(self, df, cat_cols):
        self.cat = [c for c in cat_cols if c in df.columns]
        num = [c for c in df.columns if c not in self.cat]
        self.bin = [c for c in num if set(pd.unique(df[c].dropna())) <= {0, 1}]
        self.num = [c for c in num if c not in self.bin]
        X = df[self.num].astype(float)
        self.med = X.median()
        X = X.fillna(self.med)
        self.log = [c for c in self.num if X[c].min() >= 0 and X[c].skew() > 2]
        X[self.log] = np.log1p(X[self.log])
        self.mu, self.sd = X.mean(), X.std().replace(0, 1).fillna(1)
        if self.cat:
            self.ohe = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.005,
                                     max_categories=30, sparse_output=False)
            self.ohe.fit(df[self.cat].astype(str))
        return self

    def transform(self, df):
        X = df[self.num].astype(float).fillna(self.med)
        X[self.log] = np.log1p(X[self.log].clip(lower=0))
        parts = [((X - self.mu) / self.sd).values]
        if self.bin:
            parts.append(df[self.bin].astype(float).fillna(0).values)
        if self.cat:
            parts.append(self.ohe.transform(df[self.cat].astype(str)))
        return np.hstack(parts)


# ------------------------------------------------------------ loaders
def load_unsw():
    # The mirror's file names are swapped; the official training set has 175,341 rows.
    a = pd.read_csv(f"{RAW}/UNSW_NB15_training-set.csv")
    b = pd.read_csv(f"{RAW}/UNSW_NB15_testing-set.csv")
    train, test = (a, b) if len(a) > len(b) else (b, a)
    feats = [c for c in train.columns if c not in ("id", "label", "attack_cat")]
    return dict(train=train[feats], ytrain=train["attack_cat"].str.strip().values,
                test=test[feats], ytest=test["attack_cat"].str.strip().values,
                cat=["proto", "service", "state"])


NSL_MAP = {
    "normal": "normal",
    **{a: "DoS" for a in ["back", "land", "neptune", "pod", "smurf", "teardrop", "apache2", "mailbomb",
                         "processtable", "udpstorm"]},
    **{a: "Probe" for a in ["ipsweep", "nmap", "portsweep", "satan", "mscan", "saint"]},
    **{a: "R2L" for a in ["ftp_write", "guess_passwd", "imap", "multihop", "phf", "spy", "warezclient",
                         "warezmaster", "sendmail", "named", "snmpgetattack", "snmpguess", "xlock",
                         "xsnoop", "httptunnel", "worm"]},
    **{a: "U2R" for a in ["buffer_overflow", "loadmodule", "perl", "rootkit", "ps", "sqlattack", "xterm"]},
}


def load_nsl():
    cols = [f"f{i}" for i in range(41)] + ["attack", "difficulty"]
    tr = pd.read_csv(f"{RAW}/KDDTrain+.txt", header=None, names=cols)
    te = pd.read_csv(f"{RAW}/KDDTest+.txt", header=None, names=cols)
    feats = cols[:41]
    train_types = set(tr["attack"])
    return dict(train=tr[feats], ytrain=tr["attack"].map(NSL_MAP).values,
                test=te[feats], ytest=te["attack"].map(NSL_MAP).values,
                test_novel=~te["attack"].isin(train_types).values,
                test_attack=te["attack"].values, cat=["f1", "f2", "f3"])


def load_heart():
    out = {}
    for s, name in [("cl", "Cleveland"), ("hu", "Hungary"), ("ch", "Switzerland"), ("va", "VA")]:
        r = pyreadr.read_r(f"{RAW}/heart_disease_{s}.rda")
        df = list(r.values())[0].copy()
        y = (pd.to_numeric(df["num"], errors="coerce") > 0).astype(int).values
        X = df[["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak"]].copy()
        for c in ["sex", "cp", "fbs", "restecg", "exang"]:
            X[c] = X[c].astype(str)
        for c in ["age", "trestbps", "chol", "thalach", "oldpeak"]:
            X[c] = pd.to_numeric(X[c], errors="coerce")
        X.loc[X["chol"] == 0, "chol"] = np.nan          # Switzerland records chol = 0 for missing
        X.loc[X["trestbps"] == 0, "trestbps"] = np.nan
        out[name] = (X, y)
    return dict(sites=out, cat=["sex", "cp", "fbs", "restecg", "exang"])


def _icd_group(code):
    if pd.isna(code):
        return "missing"
    s = str(code)
    if s.startswith(("V", "E")):
        return "other"
    try:
        v = float(s)
    except ValueError:
        return "other"
    if 390 <= v <= 459 or int(v) == 785: return "circulatory"
    if 460 <= v <= 519 or int(v) == 786: return "respiratory"
    if 520 <= v <= 579 or int(v) == 787: return "digestive"
    if int(v) == 250: return "diabetes"
    if 800 <= v <= 999: return "injury"
    if 710 <= v <= 739: return "musculoskeletal"
    if 580 <= v <= 629 or int(v) == 788: return "genitourinary"
    if 140 <= v <= 239: return "neoplasms"
    return "other"


def load_diabetes():
    df = pd.read_csv(f"{RAW}/diabetic_data.csv", na_values="?", low_memory=False)
    df = df.sort_values("encounter_id").drop_duplicates("patient_nbr", keep="first")
    df = df[~df["discharge_disposition_id"].isin([11, 13, 14, 19, 20, 21])]
    df["age_ord"] = df["age"].str.extract(r"\[(\d+)").astype(float)[0] / 10
    for c in ["diag_1", "diag_2", "diag_3"]:
        df[c + "_grp"] = df[c].map(_icd_group)
    feats = ["race", "gender", "age_ord", "admission_type_id", "discharge_disposition_id", "time_in_hospital",
             "num_lab_procedures", "num_procedures", "num_medications", "number_outpatient",
             "number_emergency", "number_inpatient", "number_diagnoses", "diag_1_grp", "diag_2_grp",
             "diag_3_grp", "max_glu_serum", "A1Cresult", "insulin", "metformin", "change", "diabetesMed"]
    cat = ["race", "gender", "admission_type_id", "discharge_disposition_id", "diag_1_grp", "diag_2_grp",
           "diag_3_grp", "max_glu_serum", "A1Cresult", "insulin", "metformin", "change", "diabetesMed"]
    X = df[feats].copy()
    for c in cat:
        X[c] = X[c].astype(str)
    y = (df["readmitted"] == "<30").astype(int).values
    return dict(X=X, y=y, source=df["admission_source_id"].values, cat=cat,
                sex=df["gender"].values, age=df["age_ord"].values,
                race=df["race"].fillna("missing").values)


def load_beans():
    r = pyreadr.read_r(f"{RAW}/beans.rda")
    df = list(r.values())[0]
    return dict(X=df.drop(columns="class"), y=df["class"].astype(str).values, cat=[])


def load_covtype():
    df = pd.read_csv(f"{RAW}/covtype.data.gz", header=None)
    area = df.iloc[:, 10:14].values.argmax(1) + 1
    X = df.iloc[:, list(range(10)) + list(range(14, 54))].copy()
    X.columns = [f"c{i}" for i in range(X.shape[1])]
    return dict(X=X, y=df[54].values, area=area, cat=[])
