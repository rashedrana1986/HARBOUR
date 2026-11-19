"""Splits, metrics and unknown-class scores shared by all experiments."""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, balanced_accuracy_score, matthews_corrcoef, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import IsolationForest
from sklearn.covariance import LedoitWolf


# ------------------------------------------------------------------ splits
def strat_sample(idx, y, n, seed):
    idx = np.asarray(idx)
    if len(idx) <= n:
        return idx
    try:
        s, _ = train_test_split(idx, train_size=n, stratify=y, random_state=seed)
    except ValueError:
        s = np.random.default_rng(seed).choice(idx, n, replace=False)
    return np.sort(s)


def _split(idx, y, size, seed):
    try:
        return train_test_split(idx, test_size=size, stratify=y, random_state=seed)
    except ValueError:
        return train_test_split(idx, test_size=size, random_state=seed)


def fit_cal_sel(idx, y, seed, caps):
    """Split a training pool into fit / calibration / selection parts.
    fit: model fitting; cal: early stopping, temperatures, reject thresholds;
    sel: hyper-parameter selection only."""
    idx = strat_sample(idx, y[idx], caps["fit"] + caps["cal"] + caps["sel"], seed)
    n_cs = max(2, min(caps["cal"] + caps["sel"], int(0.2 * len(idx))))
    fit, cs = _split(idx, y[idx], n_cs, seed)
    cal, sel = _split(cs, y[cs], 0.5, seed)
    return np.sort(fit), np.sort(cal), np.sort(sel)


# ------------------------------------------------------------------ metrics
def ece(y, P, classes, bins=15):
    conf = P.max(1); corr = classes[P.argmax(1)] == y
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            e += m.mean() * abs(corr[m].mean() - conf[m].mean())
    return float(e)


def cls_metrics(y, P, classes):
    pred = classes[P.argmax(1)]
    out = dict(macro_f1=f1_score(y, pred, average="macro", labels=np.unique(y)),
               bal_acc=balanced_accuracy_score(y, pred), mcc=matthews_corrcoef(y, pred),
               acc=float((pred == y).mean()), ece=ece(y, P, classes))
    try:
        if len(classes) == 2:
            out["auroc"] = roc_auc_score(y == classes[1], P[:, 1])
        else:
            present = np.isin(classes, np.unique(y))
            Pp = P[:, present] / np.clip(P[:, present].sum(1, keepdims=True), 1e-12, None)
            out["auroc"] = roc_auc_score(y, Pp, multi_class="ovr", average="macro", labels=classes[present])
    except Exception:
        out["auroc"] = float("nan")
    return {k: float(v) for k, v in out.items()}


def ood_metrics(s_known, s_unknown):
    y = np.r_[np.zeros(len(s_known)), np.ones(len(s_unknown))]
    s = np.r_[s_known, s_unknown]
    thr = np.quantile(s_unknown, 0.05)                 # 95% of unknown records detected
    return dict(ood_auroc=float(roc_auc_score(y, s)), fpr95=float((s_known >= thr).mean()))


def selective(correct, conf):
    """Risk-coverage summary. correct: accepted-and-right indicator per record
    (unknown records are never correct); conf: higher = accept first."""
    o = np.argsort(-conf, kind="stable"); c = correct[o].astype(float)
    n = len(c); risk = 1 - np.cumsum(c) / np.arange(1, n + 1)
    return dict(aurc=float(risk.mean()), risk_at_80=float(risk[max(int(0.8 * n) - 1, 0)]),
                risk_at_90=float(risk[max(int(0.9 * n) - 1, 0)]), risk_full=float(risk[-1]))


def ecdf(ref):
    ref = np.sort(np.asarray(ref, float))
    return lambda x: np.searchsorted(ref, x, side="right") / max(len(ref), 1)


def margin_of(P):
    Ps = np.sort(P, 1)
    return Ps[:, -1] - (Ps[:, -2] if P.shape[1] > 1 else 0.0)


# ------------------------------------------------------------------ input-space unknown scores
class InputScorers:
    """k-NN distance, Mahalanobis and isolation-forest scores fitted on the fit set."""

    def __init__(self, Xf, yf, seed=0):
        self.nn = NearestNeighbors(n_neighbors=10, n_jobs=-1).fit(Xf)
        classes = np.unique(yf)
        self.means = np.stack([Xf[yf == c].mean(0) for c in classes])
        self.prec = LedoitWolf().fit(np.vstack([Xf[yf == c] - self.means[i] for i, c in enumerate(classes)])).precision_
        self.iso = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1).fit(Xf)

    def __call__(self, X):
        knn_d = self.nn.kneighbors(X)[0].mean(1)
        maha = np.min(np.stack([np.einsum("ij,jk,ik->i", X - m, self.prec, X - m) for m in self.means], 1), 1)
        return {"kNN-dist": knn_d, "Mahalanobis": maha, "IsoForest": -self.iso.score_samples(X)}


# ------------------------------------------------------------------ Theorem 1 constants
def thm1_constants(W, S_idx):
    """Multi-source BFS forest from the terminal set S on graph W (scipy CSR).
    Returns R (max path length), n_max (max load), K_W (max congestion/weight),
    plus root and parent arrays."""
    from collections import deque
    W = W.tocsr(); N = W.shape[0]
    parent = -np.ones(N, int); depth = -np.ones(N, int); root = -np.ones(N, int)
    q = deque()
    for s in S_idx:
        depth[s] = 0; root[s] = s; q.append(s)
    while q:
        v = q.popleft()
        for u in W.indices[W.indptr[v]:W.indptr[v + 1]]:
            if depth[u] < 0:
                depth[u] = depth[v] + 1; parent[u] = v; root[u] = root[v]; q.append(u)
    load = np.bincount(root[root >= 0], minlength=N)
    sub = np.ones(N)
    for v in np.argsort(-depth):
        if parent[v] >= 0:
            sub[parent[v]] += sub[v]
    ch = np.where(parent >= 0)[0]
    KW = float(np.max(sub[ch] / np.asarray(W[ch, parent[ch]]).ravel())) if len(ch) else 0.0
    return dict(R=int(depth.max()), n_max=int(load.max()), K_W=KW)


def dirichlet_energy(W, f):
    Wc = W.tocoo()
    return 0.5 * float(np.sum(Wc.data * (f[Wc.row] - f[Wc.col]) ** 2))
