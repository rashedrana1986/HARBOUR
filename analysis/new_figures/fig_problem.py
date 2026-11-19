import sys, numpy as np, matplotlib
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from harbour.core import HARBOUR2
from sklearn.neural_network import MLPClassifier
rng = np.random.default_rng(3)
C = np.array([[-2.2, 0.0], [1.6, 1.8], [1.6, -1.8]])
X = np.vstack([c + rng.normal(scale=[0.75, 0.55], size=(260, 2)) @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
               for c, a in zip(C, [0.3, -0.6, 0.6])]); y = np.repeat([0, 1, 2], 260)
p = rng.permutation(len(y)); X, y = X[p], y[p]
m = HARBOUR2(mu=1.0, random_state=0).fit(X[:600], y[:600], X[600:], y[600:])
mlp = MLPClassifier(hidden_layer_sizes=(64, 64), max_iter=2000, random_state=0).fit(X[:600], y[:600])
L = 14
g = np.linspace(-L, L, 301); GX, GY = np.meshgrid(g, g); Q = np.c_[GX.ravel(), GY.ravel()]
conf = mlp.predict_proba(Q).max(1).reshape(GX.shape)
rej = m.score(Q)["reject"].reshape(GX.shape)
# confidence along a ray from the data to far away
t = np.linspace(0, 8, 400); ray = np.c_[1.6 + t, 1.8 + 0.5 * t]
c_mlp = mlp.predict_proba(ray).max(1); s = m.score(ray); e = s["e"]; acc = ~s["reject"]
print("MLP conf at far end", c_mlp[-1].round(4), "share of grid where MLP conf>0.99", (conf > 0.99).mean().round(3))
print("HARBOUR accepted share of grid", (~rej).mean().round(3), "last accepted t", t[acc].max().round(2))
CC = ["#2a78d6", "#eb6834", "#1baf7a"]
fig, ax = plt.subplots(1, 3, figsize=(14, 4.3))
im = ax[0].imshow(conf, extent=[-L, L, -L, L], origin="lower", cmap="Greys", vmin=1/3, vmax=1)
ax[0].scatter(X[:600, 0], X[:600, 1], s=2, c=[CC[c] for c in y[:600]])
ax[0].set_title("(a) MLP: confidence of the predicted class", fontsize=10, loc="left")
plt.colorbar(im, ax=ax[0], fraction=0.046)
ax[1].imshow(np.where(rej, 0.85, 1.0), extent=[-L, L, -L, L], origin="lower", cmap="Greys_r", vmin=0, vmax=1)
ax[1].contour(GX, GY, rej.astype(float), levels=[0.5], colors="k", linewidths=0.8)
ax[1].scatter(X[:600, 0], X[:600, 1], s=2, c=[CC[c] for c in y[:600]])
ax[1].set_title("(b) HARBOUR: answers only inside the line", fontsize=10, loc="left")
for a in ax[:2]:
    a.plot(ray[:, 0], ray[:, 1], ls="--", c="#52514e", lw=0.8); a.set_xlim(-L, L); a.set_ylim(-L, L)
    a.set_xticks([]); a.set_yticks([])
d = np.sqrt(((ray[:, None, :] - X[None, :600, :]) ** 2).sum(-1)).min(1)
ax[2].plot(d, c_mlp, c="#52514e", lw=2.2, ls="--", label="MLP: confidence of predicted class")
ax[2].plot(d, e, c="#eb6834", label="HARBOUR: escape probability $e(x)$")
ax[2].fill_between(d, 0, 1, where=~acc, color="#d9d8d4", alpha=0.6, label="HARBOUR declines")
ax[2].set_xlabel("distance to the nearest training record"); ax[2].set_ylim(0, 1.05); ax[2].set_xlim(0, 6)
ax[2].set_title("(c) Along the dashed line", fontsize=10, loc="left"); ax[2].legend(fontsize=8, loc="center right", frameon=False)
for sp in ["top", "right"]: ax[2].spines[sp].set_visible(False)
plt.tight_layout(); plt.savefig("fig_problem.png", dpi=200); print("ok")
