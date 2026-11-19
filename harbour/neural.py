"""Neural baselines for tabular data (PyTorch).

MLP, ResNet and FT-Transformer follow Gorishniy et al. (2021), "Revisiting Deep
Learning Models for Tabular Data", NeurIPS. All inputs are the preprocessed
numeric matrix (one-hot columns included), so FT-Transformer embeds every
column as a numeric token. Early stopping uses the calibration split.
Unknown-class scores: maximum softmax probability (MSP) and the energy score
(Liu et al., 2020).
"""
import os, time, copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if os.environ.get("HARBOUR_TPU") == "1":          # optional, experimental
        try:
            import torch_xla.core.xla_model as xm
            return xm.xla_device()
        except Exception:
            pass
    return torch.device("cpu")


# ------------------------------------------------------------------ networks
class MLPNet(nn.Module):
    def __init__(self, d_in, n_out, width=256, depth=3, dropout=0.1):
        super().__init__()
        layers, d = [], d_in
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.ReLU(), nn.Dropout(dropout)]
            d = width
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(d, n_out)

    def forward(self, x):
        return self.head(self.body(x))


class ResBlock(nn.Module):
    def __init__(self, d, d_hidden, dropout):
        super().__init__()
        self.norm = nn.BatchNorm1d(d)
        self.lin1 = nn.Linear(d, d_hidden)
        self.lin2 = nn.Linear(d_hidden, d)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x):
        z = self.drop1(F.relu(self.lin1(self.norm(x))))
        return x + self.drop2(self.lin2(z))


class ResNetNet(nn.Module):
    def __init__(self, d_in, n_out, d=256, n_blocks=3, dropout=0.1):
        super().__init__()
        self.inp = nn.Linear(d_in, d)
        self.blocks = nn.Sequential(*[ResBlock(d, 2 * d, dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.BatchNorm1d(d), nn.ReLU(), nn.Linear(d, n_out))

    def forward(self, x):
        return self.head(self.blocks(self.inp(x)))


class FTTransformerNet(nn.Module):
    """Feature tokenizer (one linear embedding per column) + [CLS] + pre-norm
    Transformer encoder; prediction from the [CLS] token."""

    def __init__(self, d_in, n_out, d_token=64, n_layers=3, n_heads=8, dropout=0.1):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(d_in, d_token) / np.sqrt(d_token))
        self.bias = nn.Parameter(torch.zeros(d_in, d_token))
        self.cls = nn.Parameter(torch.randn(1, 1, d_token) / np.sqrt(d_token))
        layer = nn.TransformerEncoderLayer(d_token, n_heads, dim_feedforward=int(d_token * 4 / 3) * 2,
                                           dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d_token), nn.ReLU(), nn.Linear(d_token, n_out))

    def forward(self, x):
        tok = x.unsqueeze(-1) * self.weight + self.bias            # (B, d_in, d_token)
        tok = torch.cat([self.cls.expand(len(x), -1, -1), tok], 1)
        return self.head(self.encoder(tok)[:, 0])


ARCH = {"MLP": MLPNet, "ResNet": ResNetNet, "FT-Transformer": FTTransformerNet}


# ------------------------------------------------------------------ wrapper
class TorchTabular:
    """sklearn-like wrapper. fit(Xf, yf, Xcal, ycal) uses Xcal for early stopping."""

    def __init__(self, arch="MLP", lr=1e-3, weight_decay=1e-5, batch_size=512, max_epochs=200,
                 patience=16, balanced=False, random_state=0, max_minutes=None, **arch_kw):
        self.arch, self.lr, self.wd = arch, lr, weight_decay
        self.batch_size, self.max_epochs, self.patience = batch_size, max_epochs, patience
        self.balanced, self.random_state, self.arch_kw = balanced, random_state, arch_kw
        self.max_minutes = max_minutes if max_minutes is not None else float(os.environ.get("HARBOUR_NN_MAX_MIN", "20"))
        if arch == "FT-Transformer":
            self.batch_size = min(batch_size, 256)

    def fit(self, Xf, yf, Xcal, ycal):
        torch.manual_seed(self.random_state); np.random.seed(self.random_state)
        self.device = get_device()
        self.classes_ = np.unique(yf)
        yi = torch.as_tensor(np.searchsorted(self.classes_, yf), dtype=torch.long)
        ok = np.isin(ycal, self.classes_)
        yci = torch.as_tensor(np.searchsorted(self.classes_, ycal[ok]), dtype=torch.long)
        Xt = torch.as_tensor(np.asarray(Xf, np.float32)); Xc = torch.as_tensor(np.asarray(Xcal, np.float32)[ok])
        C = len(self.classes_)
        cw = None
        if self.balanced:
            cnt = torch.bincount(yi, minlength=C).float().clamp(min=1)
            cw = (len(yi) / (C * cnt)).to(self.device)
        self.net = ARCH[self.arch](Xt.shape[1], C, **self.arch_kw).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        best, best_state, bad = np.inf, None, 0
        g = torch.Generator().manual_seed(self.random_state)
        t0 = time.time(); self.epochs_ = 0
        for ep in range(self.max_epochs):
            self.net.train()
            perm = torch.randperm(len(Xt), generator=g)
            for i in range(0, len(Xt), self.batch_size):
                b = perm[i:i + self.batch_size]
                if len(b) < 2:
                    continue
                xb, yb = Xt[b].to(self.device), yi[b].to(self.device)
                loss = F.cross_entropy(self.net(xb), yb, weight=cw)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            vl = self._loss(Xc, yci, cw)
            self.epochs_ = ep + 1
            if vl < best - 1e-5:
                best, bad, best_state = vl, 0, copy.deepcopy(self.net.state_dict())
            else:
                bad += 1
            if bad >= self.patience or (time.time() - t0) > 60 * self.max_minutes:
                break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def _loss(self, X, y, cw):
        self.net.eval(); tot = 0.0
        for i in range(0, len(X), 4096):
            tot += F.cross_entropy(self.net(X[i:i + 4096].to(self.device)), y[i:i + 4096].to(self.device),
                                   weight=cw, reduction="sum").item()
        return tot / max(len(X), 1)

    @torch.no_grad()
    def logits(self, X):
        self.net.eval()
        X = torch.as_tensor(np.asarray(X, np.float32)); out = []
        for i in range(0, len(X), 4096):
            out.append(self.net(X[i:i + 4096].to(self.device)).float().cpu())
        return torch.cat(out).numpy()

    def predict_proba(self, X):
        z = self.logits(X); z = z - z.max(1, keepdims=True)
        p = np.exp(z); return p / p.sum(1, keepdims=True)

    def energy(self, X):
        """Energy OOD score (higher = more unusual): -logsumexp(logits)."""
        z = self.logits(X); m = z.max(1, keepdims=True)
        return -(m[:, 0] + np.log(np.exp(z - m).sum(1)))


class TabPFNWrapper:
    """Optional TabPFN baseline (pip install tabpfn). Uses at most 10,000 training
    records and 10 classes, as required by the model. Skipped when unavailable."""

    def __init__(self, random_state=0, max_train=10000):
        self.random_state, self.max_train = random_state, max_train

    def fit(self, Xf, yf, Xcal=None, ycal=None):
        from tabpfn import TabPFNClassifier
        self.classes_ = np.unique(yf)
        if len(self.classes_) > 10:
            raise ValueError("TabPFN supports at most 10 classes")
        idx = np.arange(len(yf))
        if len(idx) > self.max_train:
            from sklearn.model_selection import train_test_split
            idx, _ = train_test_split(idx, train_size=self.max_train, stratify=yf, random_state=self.random_state)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.m = TabPFNClassifier(device=dev, random_state=self.random_state)
        self.m.fit(np.asarray(Xf, np.float32)[idx], np.searchsorted(self.classes_, yf[idx]))
        return self

    def predict_proba(self, X):
        out = []
        for i in range(0, len(X), 2000):
            out.append(self.m.predict_proba(np.asarray(X[i:i + 2000], np.float32)))
        P = np.vstack(out)
        full = np.zeros((len(P), len(self.classes_)))   # keep columns aligned if a class was missing
        full[:, np.asarray(self.m.classes_, int)] = P
        return full
