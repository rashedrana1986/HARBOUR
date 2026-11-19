"""HARBOUR-Lite: Harmonic Boundary-Regulated learner (non-neural).

Each layer:
  1. builds a symmetric k-NN graph with self-tuning Gaussian weights,
  2. places anchors per class (k-means cells, medoid-like representative),
  3. solves graph potential problems with a Neumann (no-flux) data boundary:
       operator="screened":  (L + mu D) G_j = s_j ,  s_j = 1_{cell j}/|cell j|
       operator="poisson" :   L G_j = s_j - mean      (pure Neumann-Poisson, mu = 0)
  4. turns potentials into potential depths
       screened: d_j = log(top_j / G_j)          (Green-distance analogue)
       poisson : d_j = (top_j - G_j)/(top_j - median_j)
  5. applies the boundary hinge  psi(d) = d - lam * [d - rho]_+ .
The last layer gives class potentials u_c = sum_j alpha_j G_j.
Queries (and training points, leave-self-out) use a grounded extension whose
ground value is the potential at infinity (0 for screened, min G for poisson).

Additional features
  * semi-supervised fit: labels equal to -1 mark unlabelled points; they enter
    the graph but carry no source (used for the label-efficiency study),
  * combined reject rule: reject if depth score S is high OR class margin is small,
  * optional GPU acceleration (PyTorch) for k-NN search and the block-CG solver.
    It is used automatically when a CUDA GPU is present; set HARBOUR_GPU=0 to disable.
"""
import os
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans

FLOOR = 1e-12   # relative floor for screened potentials (solver precision)
WMIN = 1e-6     # floor on k-NN edge weights (keeps every node's degree away from 0)

try:
    import torch
    _CUDA = torch.cuda.is_available()
except Exception:            # torch not installed
    torch, _CUDA = None, False


def _use_gpu():
    flag = os.environ.get("HARBOUR_GPU", "auto")
    if flag == "0" or torch is None:
        return False
    if flag == "1":
        return True
    return _CUDA


def _torch_device():
    return torch.device("cuda") if _CUDA else torch.device("cpu")


# ---------------------------------------------------------------- k-NN ---
def _knn_torch(Zref, Zq, kk, chunk=4096):
    dev = _torch_device()
    R = torch.as_tensor(Zref, dtype=torch.float32, device=dev)
    rn = (R * R).sum(1)
    D_out, I_out = [], []
    for i in range(0, len(Zq), chunk):
        Q = torch.as_tensor(Zq[i:i + chunk], dtype=torch.float32, device=dev)
        d2 = (Q * Q).sum(1, keepdim=True) - 2 * Q @ R.T + rn[None, :]
        val, ind = torch.topk(d2, kk, dim=1, largest=False)
        D_out.append(val.clamp(min=0).sqrt().cpu().numpy().astype(float)); I_out.append(ind.cpu().numpy())
    return np.vstack(D_out), np.vstack(I_out)


def knn(Zref, Zq, k, exclude_self=False):
    """k nearest neighbours of Zq in Zref. If exclude_self, Zq is Zref and
    each point's own index is removed (robust to duplicate rows)."""
    kk = k + (1 if exclude_self else 0)
    if _use_gpu() and len(Zref) * len(Zq) > 2e7:
        dist, idx = _knn_torch(np.asarray(Zref), np.asarray(Zq), kk)
    else:
        nn = NearestNeighbors(n_neighbors=kk, n_jobs=-1).fit(Zref)
        dist, idx = nn.kneighbors(Zq)
    if exclude_self:
        selfmask = idx == np.arange(Zq.shape[0])[:, None]
        dist = np.where(selfmask, np.inf, dist)
        order = np.argsort(dist, axis=1, kind="stable")[:, :k]
        dist = np.take_along_axis(dist, order, 1)
        idx = np.take_along_axis(idx, order, 1)
    return dist, idx


# ---------------------------------------------------------------- graph ---
class Graph:
    def __init__(self, Z, k=10, sigma_floor_frac=0.01):
        self.Z = np.ascontiguousarray(Z, dtype=float)
        self.k = k
        N = Z.shape[0]
        dist, idx = knn(self.Z, self.Z, k, exclude_self=True)
        sigma = dist[:, -1].copy()
        pos = sigma[sigma > 0]
        floor = sigma_floor_frac * (np.median(pos) if pos.size else 1.0)
        sigma = np.maximum(sigma, floor + 1e-12)
        rows = np.repeat(np.arange(N), k)
        cols = idx.ravel()
        w = np.exp(-dist.ravel() ** 2 / (sigma[rows] * sigma[cols]))
        w = np.maximum(w, WMIN)      # graph edges only; query extension weights are not floored
        W = sp.csr_matrix((w, (rows, cols)), shape=(N, N))
        W = W.maximum(W.T).tocsr()
        ncomp, lab = connected_components(W, directed=False)
        self.n_components_initial = int(ncomp)
        if ncomp > 1:
            W = self._connect(W, lab, ncomp, sigma)
        self.W = W.tocsr()
        self.sigma = sigma
        self.sigma_bar = float(np.median(sigma))
        self.deg = np.asarray(self.W.sum(1)).ravel()
        self.L = (sp.diags(self.deg) - self.W).tocsr()
        self._nn = None

    def _connect(self, W, lab, ncomp, sigma):
        """Join every small component to the largest one by its closest pair."""
        sizes = np.bincount(lab)
        giant = int(np.argmax(sizes))
        gidx = np.where(lab == giant)[0]
        nn = NearestNeighbors(n_neighbors=1, n_jobs=-1).fit(self.Z[gidx])
        medw = float(np.median(W.data))
        r, c, v = [], [], []
        for comp in range(ncomp):
            if comp == giant:
                continue
            cidx = np.where(lab == comp)[0]
            d, j = nn.kneighbors(self.Z[cidx])
            t = int(np.argmin(d[:, 0]))
            a, b = cidx[t], gidx[j[t, 0]]
            wt = max(np.exp(-d[t, 0] ** 2 / (sigma[a] * sigma[b])), 1e-3 * medw)
            r += [a, b]; c += [b, a]; v += [wt, wt]
        A = sp.csr_matrix((v, (r, c)), shape=W.shape)
        return (W + A).tocsr()

    # -- solvers
    def solve_poisson(self, S):
        """Exact mean-zero solution of L U = S (small graphs). One node is grounded;
        for a consistent system this only shifts the solution by a constant."""
        N = self.L.shape[0]
        r = int(np.argmax(self.L.diagonal()))
        keep = np.r_[0:r, r + 1:N]
        Lr = self.L[keep][:, keep].tocsc()
        U = np.zeros((N, S.shape[1]))
        U[keep] = splu(Lr).solve(np.ascontiguousarray(S[keep]))
        U -= U.mean(0)
        self.last_residual = float(np.abs(self.L @ U - S).max())
        return U

    def solve_screened(self, S, mu, tol=1e-12, maxiter=5000):
        """Solutions of (L + mu D) U = S. With y = D^{1/2} U the system becomes
        ((1+mu) I - D^{-1/2} W D^{-1/2}) y = D^{-1/2} S, whose eigenvalues lie in
        [mu, 2+mu]; block conjugate gradients converge at a known rate."""
        dh = 1.0 / np.sqrt(self.deg)
        Wn = (sp.diags(dh) @ self.W @ sp.diags(dh)).tocsr()
        B = S * dh[:, None]
        if _use_gpu() and len(B) > 20000:
            Y, self.cg_iters = _block_cg_torch(Wn, B, mu, tol, maxiter)
        else:
            Y, self.cg_iters = _block_cg_numpy(Wn, B, mu, tol, maxiter)
        U = Y * dh[:, None]
        A = (self.L + mu * sp.diags(self.deg)).tocsr()
        self.last_residual = float(np.abs(A @ U - S).max() / (np.abs(S).max() + 1e-300))
        return U

    def solve_diag(self, S, extra, tol=1e-12, maxiter=5000):
        """Solutions of (L + diag(extra)) U = S for extra >= 0 (not all zero)."""
        dh = 1.0 / np.sqrt(self.deg)
        Wn = (sp.diags(dh) @ self.W @ sp.diags(dh)).tocsr()
        diag = 1.0 + np.asarray(extra, float) / self.deg
        B = np.atleast_2d(S.T).T * dh[:, None]
        Y = B / diag[:, None]
        R = B - (diag[:, None] * Y - Wn @ Y); P = R.copy(); rs = (R * R).sum(0); b2 = (B * B).sum(0) + 1e-300
        for it in range(maxiter):
            if not np.all(np.isfinite(rs)):
                raise FloatingPointError("non-finite residual in block CG")
            if np.all(rs <= tol ** 2 * b2):
                break
            AP = diag[:, None] * P - Wn @ P
            al = rs / np.maximum((P * AP).sum(0), 1e-300)
            Y += P * al; R -= AP * al
            rn = (R * R).sum(0); P = R + P * (rn / np.maximum(rs, 1e-300)); rs = rn
        return Y * dh[:, None]

    def ext_weights(self, Zq, exclude_self=False):
        """Fixed-bandwidth Gaussian weights from queries to training points.
        The bandwidth depends on training points only, so weights decay to 0
        for far queries."""
        dist, idx = knn(self.Z, Zq, self.k, exclude_self)
        w = np.exp(-dist ** 2 / (self.sigma[idx] * self.sigma_bar))
        return w, idx, dist


def _block_cg_numpy(Wn, B, mu, tol, maxiter):
    Y = B / (1.0 + mu)
    R = B - ((1.0 + mu) * Y - Wn @ Y)
    P = R.copy(); rs = (R * R).sum(0); b2 = (B * B).sum(0) + 1e-300
    it = 0
    for it in range(maxiter):
        if not np.all(np.isfinite(rs)):
            raise FloatingPointError("non-finite residual in block CG")
        if np.all(rs <= tol ** 2 * b2):
            break
        AP = (1.0 + mu) * P - Wn @ P
        alpha = rs / np.maximum((P * AP).sum(0), 1e-300)
        Y += P * alpha; R -= AP * alpha
        rs_new = (R * R).sum(0)
        P = R + P * (rs_new / np.maximum(rs, 1e-300)); rs = rs_new
    return Y, it


def _block_cg_torch(Wn, B, mu, tol, maxiter):
    dev = _torch_device()
    Wc = Wn.tocsr()
    Wt = torch.sparse_csr_tensor(torch.as_tensor(Wc.indptr, dtype=torch.int64), torch.as_tensor(Wc.indices, dtype=torch.int64),
                                 torch.as_tensor(Wc.data, dtype=torch.float64), size=Wc.shape).to(dev)
    Bt = torch.as_tensor(B, dtype=torch.float64, device=dev)
    Y = Bt / (1.0 + mu)
    R = Bt - ((1.0 + mu) * Y - Wt @ Y)
    P = R.clone(); rs = (R * R).sum(0); b2 = (Bt * Bt).sum(0) + 1e-300
    it = 0
    for it in range(maxiter):
        if not torch.isfinite(rs).all():
            raise FloatingPointError("non-finite residual in block CG")
        if bool((rs <= tol ** 2 * b2).all()):
            break
        AP = (1.0 + mu) * P - Wt @ P
        alpha = rs / (P * AP).sum(0).clamp(min=1e-300)
        Y += P * alpha; R -= AP * alpha
        rs_new = (R * R).sum(0)
        P = R + P * (rs_new / rs.clamp(min=1e-300)); rs = rs_new
    return Y.cpu().numpy(), it


def extend(U, w, idx, w0, uinf):
    """Grounded extension u(x) = (sum_i w(x,i) U_i + w0 uinf) / (sum_i w + w0).
    With w0 = 0 (naive extension) an all-zero weight row falls back to a plain mean."""
    if w0 == 0:
        w = np.where(w.sum(1, keepdims=True) > 0, w, 1.0)
    num = np.einsum("qk,qkm->qm", w, U[idx]) + w0 * uinf[None, :]
    den = w.sum(1, keepdims=True) + w0
    return num / den


def hinge(D, rho, lam):
    return D - lam * np.maximum(D - rho, 0.0)


def _ecdf(ref):
    ref = np.sort(np.asarray(ref, float))
    return lambda x: np.searchsorted(ref, x, side="right") / max(len(ref), 1)


# ---------------------------------------------------------------- model ---
class HARBOUR:
    def __init__(self, n_layers=1, k=10, anchors_per_class=8, min_cell=15,
                 operator="screened", mu=1.0, q_region=0.95, q_hinge=0.90,
                 lam=0.5, c0=0.05, source="cell", grounded=True, prior=0.0,
                 reject_coverage=0.975, random_state=0):
        self.n_layers = n_layers
        self.k = k
        self.anchors_per_class = anchors_per_class
        self.min_cell = min_cell
        self.operator = operator
        self.mu = mu
        self.q_region = q_region
        self.q_hinge = q_hinge
        self.lam = lam
        self.c0 = c0
        self.source = source            # "cell" or "point"
        self.grounded = grounded
        self.prior = prior              # 0: class-balanced decisions; 1: add log class prior to logits
        self.reject_coverage = reject_coverage
        self.random_state = random_state

    # -- anchors and sources (labelled points only)
    def _anchors(self, Z, yi):
        anchors, cells, acls = [], [], []
        for ci in range(len(self.classes_)):
            idx = np.where(yi == ci)[0]
            if len(idx) == 0:
                continue
            m = int(min(self.anchors_per_class, max(1, len(idx) // self.min_cell)))
            if m == 1:
                lab = np.zeros(len(idx), int)
            else:
                lab = KMeans(m, n_init=3, random_state=self.random_state).fit(Z[idx]).labels_
            for j in range(m):
                mem = idx[lab == j]
                if len(mem) == 0:
                    continue
                cen = Z[mem].mean(0)
                a = mem[int(np.argmin(((Z[mem] - cen) ** 2).sum(1)))]
                anchors.append(int(a)); cells.append(mem); acls.append(ci)
        return np.array(anchors), cells, np.array(acls)

    def _sources(self, N, anchors, cells):
        S = np.zeros((N, len(anchors)))
        for j, (a, mem) in enumerate(zip(anchors, cells)):
            if self.source == "cell":
                S[mem, j] = 1.0 / len(mem)
            else:
                S[a, j] = 1.0
        if self.operator == "poisson":
            S -= 1.0 / N
        return S

    def _class_min(self, D, acls):
        out = np.full((len(D), len(self.classes_)), np.inf)
        for ci in range(len(self.classes_)):
            if np.any(acls == ci):
                out[:, ci] = D[:, acls == ci].min(1)
        return out

    def _depth(self, Lyr, U):
        if self.operator == "screened":
            return np.log(Lyr["top"] / np.maximum(U, FLOOR * Lyr["top"]))
        return (Lyr["top"] - U) / Lyr["scale"]

    def _layer_query(self, Lyr, Zq, exclude_self=False):
        w, idx, dist = Lyr["G"].ext_weights(Zq, exclude_self)
        Uq = extend(Lyr["U"], w, idx, Lyr["w0"], Lyr["uinf"])
        return Uq, self._depth(Lyr, Uq), w.sum(1)

    def _logits(self, U, A):
        u = U @ A
        if self.operator == "screened":
            z = np.log(np.maximum(u, FLOOR * self.u_top_))
        else:
            z = u / self.u_scale_
        return z + self.prior * self.log_prior_[None, :], u

    # -- fit
    def fit(self, Xfit, yfit, Xcal, ycal):
        """yfit may contain -1 for unlabelled points (graph only, no source)."""
        yfit = np.asarray(yfit)
        lab = yfit != -1 if yfit.dtype.kind in "iuf" else np.ones(len(yfit), bool)
        self.classes_ = np.unique(yfit[lab])
        yi = np.full(len(yfit), -1)
        yi[lab] = np.searchsorted(self.classes_, yfit[lab])
        okc = np.isin(ycal, self.classes_)
        Xcal, ycal = np.asarray(Xcal, float)[okc], np.asarray(ycal)[okc]
        yvi = np.searchsorted(self.classes_, ycal)
        cnt = np.bincount(yi[lab], minlength=len(self.classes_))
        self.log_prior_ = np.log(np.maximum(cnt, 1) / cnt.sum())
        Z, Zv = np.asarray(Xfit, float), Xcal
        N = Z.shape[0]
        self.layers = []
        for ell in range(self.n_layers):
            G = Graph(Z, self.k)
            anchors, cells, acls = self._anchors(Z, yi)
            S = self._sources(N, anchors, cells)
            if self.operator == "screened":
                U = G.solve_screened(S, self.mu)
                uinf = np.zeros(U.shape[1])
            else:
                U = G.solve_poisson(S) if N <= 6000 else G.solve_screened(S, 1e-4, tol=1e-8, maxiter=20000)
                U -= U.mean(0)
                uinf = U.min(0)
            Lyr = dict(G=G, U=U, anchors=anchors, cells=cells, acls=acls, uinf=uinf,
                       residual=G.last_residual, n_comp=G.n_components_initial)
            w, idx, _ = G.ext_weights(Z, exclude_self=True)
            Lyr["w0"] = self.c0 * float(np.median(w.sum(1))) if self.grounded else 0.0
            Utr = extend(U, w, idx, Lyr["w0"], uinf)
            Lyr["top"] = Utr.max(0)
            Lyr["scale"] = np.maximum(Lyr["top"] - np.median(Utr, 0), 1e-12)
            Dtr = self._depth(Lyr, Utr)
            Lyr["rho_a"] = np.array([np.quantile(Dtr[cells[j], j], self.q_hinge) for j in range(len(anchors))])
            Uv, Dv, _ = self._layer_query(Lyr, Zv)
            Dcv = self._class_min(Dv, acls)
            rho = []
            for ci in range(len(self.classes_)):
                col = Dcv[:, ci]
                ref = col[yvi == ci] if np.any(yvi == ci) else col
                ref = ref[np.isfinite(ref)]
                rho.append(np.quantile(ref, self.q_region) if ref.size else 1.0)
            Lyr["rho_c"] = np.maximum(np.array(rho), 1e-9)
            A = np.zeros((len(anchors), len(self.classes_)))
            for j, mem in enumerate(cells):
                A[j, acls[j]] = len(mem) / cnt[acls[j]]
            Lyr["alpha"] = A
            self.layers.append(Lyr)
            Z = hinge(Dtr, Lyr["rho_a"], self.lam)
            Zv = hinge(Dv, Lyr["rho_a"], self.lam)
        last = self.layers[-1]
        utr = Utr @ last["alpha"]
        self.u_top_ = float(utr.max())
        self.u_scale_ = float(np.std(utr)) + 1e-12
        zv, _ = self._logits(Uv, last["alpha"])
        best = (np.inf, 1.0)
        for tau in np.logspace(-3, 2, 80):
            z = zv / tau
            z = z - z.max(1, keepdims=True)
            lp = z - np.log(np.exp(z).sum(1, keepdims=True))
            nll = -lp[np.arange(len(yvi)), yvi].mean()
            if nll < best[0]:
                best = (nll, tau)
        self.tau_ = best[1]
        # reject rule calibrated on the calibration split
        sv = self.score(Xcal)
        q = self.reject_coverage
        self.theta_S_ = float(np.quantile(sv["S"], q))
        self.theta_margin_ = float(np.quantile(sv["margin"], 1 - q))
        self._F_S, self._F_m = _ecdf(sv["S"]), _ecdf(sv["margin"])
        return self

    # -- inference
    def score(self, X):
        Z = np.asarray(X, float)
        E = np.zeros(len(Z)); S = np.zeros(len(Z))
        for Lyr in self.layers:
            Uq, Dq, ws = self._layer_query(Lyr, Z)
            rel = self._class_min(Dq, Lyr["acls"]) / Lyr["rho_c"][None, :]
            E += np.maximum(rel - 1.0, 0.0).min(1)
            S += rel.min(1)
            Z = hinge(Dq, Lyr["rho_a"], self.lam)
        z, u = self._logits(Uq, self.layers[-1]["alpha"])
        z = z / self.tau_
        z = z - z.max(1, keepdims=True)
        P = np.exp(z); P /= P.sum(1, keepdims=True)
        Ps = np.sort(P, 1)
        margin = Ps[:, -1] - (Ps[:, -2] if P.shape[1] > 1 else 0.0)
        out = dict(P=P, u=u, E=E, S=S, margin=margin, Uq=Uq, rel_last=rel)
        if hasattr(self, "_F_S"):
            # combined unknown score in [0,1]: the larger of the two calibrated tail levels
            out["C"] = np.maximum(self._F_S(S), 1.0 - self._F_m(margin))
            out["reject"] = (S > self.theta_S_) | (margin < self.theta_margin_)
        return out

    def predict_proba(self, X):
        return self.score(X)["P"]

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]

    def attributions(self, X):
        """Exact anchor Shapley values of the class potential u_c(x) for the
        predicted class: phi_j = alpha_j G_j(x); they sum to u_c(x)."""
        out = self.score(X)
        c = out["P"].argmax(1)
        A = self.layers[-1]["alpha"]
        phi = out["Uq"] * A[:, c].T
        return dict(phi=phi, pred=c, u=out["u"][np.arange(len(c)), c],
                    anchors=self.layers[-1]["anchors"], acls=self.layers[-1]["acls"],
                    cells=self.layers[-1]["cells"])


# ======================================= HARBOUR rejection layer (final model) ---
def _tail_p(ref_sorted, x, upper=True):
    """Calibrated p-value from a sorted calibration sample (add-one smoothing).
    upper=True: large values are unusual; upper=False: small values are unusual."""
    n = len(ref_sorted)
    if upper:
        k = n - np.searchsorted(ref_sorted, x, side="left")      # calibration values >= x
    else:
        k = np.searchsorted(ref_sorted, x, side="right")         # calibration values <= x
    return (k + 1.0) / (n + 1.0)


class HARBOUR2(HARBOUR):
    """HARBOUR with the escape-probability rejection layer (the model described in the article).
    The class HARBOUR above has the same classifier with the earlier depth-based rejection rule.
      e(x) = w0 / (W(x) + w0)   escape probability: the harmonic measure of the exterior ground
                                for a walk started at x when the training nodes and the ground
                                are both absorbing (W(x) = kernel mass of x on the training set)
      g(x) = z_(1) - z_(2)      logit gap taken before the temperature
    Both are turned into calibrated p-values on the calibration split and combined by `rule`:
      "max": 1 - min(p_e, p_g)  (default; chosen on the synthetic suite)   "fisher": -2 [log p_e + log p_g]
    The temperature is fitted with label smoothing so it cannot collapse on separable data."""

    RULES = ("fisher", "max")

    def __init__(self, rule="max", label_smoothing=0.01, reject_coverage=0.95, n_layers=1, **kw):
        super().__init__(n_layers=n_layers, reject_coverage=reject_coverage, **kw)
        self.rule = rule
        self.label_smoothing = label_smoothing

    def fit(self, Xfit, yfit, Xcal, ycal):
        super().fit(Xfit, yfit, Xcal, ycal)
        okc = np.isin(ycal, self.classes_)
        Xc = np.asarray(Xcal, float)[okc]; yvi = np.searchsorted(self.classes_, np.asarray(ycal)[okc])
        L0 = self.layers[0]
        self.w0_esc_ = L0["w0"] if L0["w0"] > 0 else self.c0 * float(np.median(L0["G"].deg))
        # temperature with label smoothing (floor against collapse)
        z = self._raw_logits(Xc)
        C = z.shape[1]; eps = self.label_smoothing
        T = np.full((len(yvi), C), eps / C); T[np.arange(len(yvi)), yvi] += 1 - eps
        best = (np.inf, 1.0)
        for tau in np.logspace(-3, 2, 120):
            q = z / tau; q = q - q.max(1, keepdims=True)
            lp = q - np.log(np.exp(q).sum(1, keepdims=True))
            nll = -(T * lp).sum(1).mean()
            if nll < best[0]:
                best = (nll, tau)
        self.tau_ = best[1]
        st = self._stats(Xc)
        self.cal_e_, self.cal_g_ = np.sort(st["e"]), np.sort(st["gap"])
        Rc = self._combine(st)
        self.theta_R_ = {r: float(np.quantile(Rc[r], self.reject_coverage)) for r in self.RULES}
        return self

    def _raw_logits(self, X):
        Z = np.asarray(X, float)
        for Lyr in self.layers:
            Uq, Dq, _ = self._layer_query(Lyr, Z)
            Z = hinge(Dq, Lyr["rho_a"], self.lam)
        z, _ = self._logits(Uq, self.layers[-1]["alpha"])
        return z

    def _stats(self, X):
        X = np.asarray(X, float)
        w, idx, _ = self.layers[0]["G"].ext_weights(X)
        W = w.sum(1)
        e = self.w0_esc_ / (W + self.w0_esc_)
        z = self._raw_logits(X)
        zs = np.sort(z, 1)
        gap = zs[:, -1] - (zs[:, -2] if z.shape[1] > 1 else 0.0)
        return dict(e=e, gap=gap, W=W)

    def _combine(self, st):
        pe = _tail_p(self.cal_e_, st["e"], upper=True)
        pg = _tail_p(self.cal_g_, st["gap"], upper=False)
        return {"fisher": -2 * (np.log(pe) + np.log(pg)), "max": 1 - np.minimum(pe, pg)}

    def score(self, X):
        out = super().score(X)
        if not hasattr(self, "cal_g_"):          # called by the parent fit before calibration
            return out
        st = self._stats(X)
        R = self._combine(st)
        out.update(e=st["e"], gap=st["gap"], R_all=R, R=R[self.rule],
                   reject=R[self.rule] > self.theta_R_[self.rule])
        return out
