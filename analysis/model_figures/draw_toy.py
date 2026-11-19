import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from sklearn.neighbors import NearestNeighbors
d = np.load("toy.npz"); X, y, GX, GY = d["X"], d["y"], d["GX"], d["GY"]
P, e, R, rej, u = d["P"], d["e"], d["R"], d["rej"], d["u"]
A, acls, phi = d["anchors"], d["acls"], d["phi"][0]
CC = ["#2a78d6", "#eb6834", "#1baf7a"]; INK = "#0b0b0b"; MUTED = "#52514e"; GRID = "#e4e3df"
plt.rcParams.update({"font.size": 9})
sh = GX.shape
fig, axes = plt.subplots(1, 4, figsize=(15, 4.2))
def frame(ax, t):
    ax.set_xlim(-5.2, 5.2); ax.set_ylim(-5.2, 5.2); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color("#c9c8c3")
    ax.set_title(t, loc="left", fontsize=9.5, color=INK)
# 1 graph + anchors
ax = axes[0]
nn = NearestNeighbors(n_neighbors=5).fit(X); _, I = nn.kneighbors(X)
for i in range(len(X)):
    for j in I[i, 1:]:
        ax.plot(X[[i, j], 0], X[[i, j], 1], color="#b9b8b2", lw=0.4, zorder=1)
ax.scatter(X[:, 0], X[:, 1], s=7, c=[CC[c] for c in y], zorder=2, lw=0)
ax.scatter(X[A, 0], X[A, 1], s=120, marker="*", c=[CC[c] for c in acls], edgecolor=INK, lw=0.7, zorder=3)
frame(ax, "1. Graph: each record joins its\n    nearest neighbours; stars = anchors")
# 2 potential field (light from anchors)
ax = axes[1]
lu = np.log(np.maximum(u, 1e-300)); top = lu.max(0, keepdims=True); rel = np.clip((lu - top + 9) / 9, 0, 1)
img = np.ones((len(lu), 3))
for c in range(3):
    col = np.array(to_rgb(CC[c])); img = img * (1 - rel[:, [c]] * 0.85) + col * rel[:, [c]] * 0.85 * 0 + 0
mix = np.zeros((len(lu), 3)); wsum = rel.sum(1, keepdims=True) + 1e-9
for c in range(3): mix += rel[:, [c]] * np.array(to_rgb(CC[c]))
mix /= wsum; inten = rel.max(1, keepdims=True)
img = 1 - inten * (1 - mix)
ax.imshow(img.reshape(*sh, 3), extent=(-5.2, 5.2, -5.2, 5.2), origin="lower")
ax.scatter(X[A, 0], X[A, 1], s=120, marker="*", c=[CC[c] for c in acls], edgecolor=INK, lw=0.7, zorder=3)
frame(ax, "2. Potentials: each anchor spreads\n    'light' along the graph")
# 3 decision regions + unknown zone
ax = axes[2]
pred = P.argmax(1); base = np.array([to_rgb(CC[c]) for c in pred]); base = 1 - 0.30 * (1 - base)
base[rej] = np.array(to_rgb("#d8d7d2"))
ax.imshow(base.reshape(*sh, 3), extent=(-5.2, 5.2, -5.2, 5.2), origin="lower")
ax.contour(GX, GY, pred.reshape(sh), levels=[0.5, 1.5], colors=INK, linewidths=0.8)
ax.scatter(X[:, 0], X[:, 1], s=5, c=[CC[c] for c in y], zorder=2, lw=0)
q = np.array([4.0, 0.2]); ax.scatter(*q, s=110, marker="X", color=INK, zorder=4)
ax.annotate("new record far away\n→ 'unknown'", q, (1.0, 3.9), fontsize=8, color=INK,
            arrowprops=dict(arrowstyle="->", color=INK, lw=0.8))
frame(ax, "3. Decision: brightest light wins;\n    grey = escape zone (reject)")
# 4 explanation
ax = axes[3]
ax.scatter(X[:, 0], X[:, 1], s=5, c=[CC[c] for c in y], alpha=0.35, lw=0)
x0 = np.array([0.3, 0.7]); share = phi / phi.sum(); top3 = np.argsort(-share)[:3]
for j in np.argsort(-share)[:6]:
    ax.plot([x0[0], X[A[j], 0]], [x0[1], X[A[j], 1]], color=CC[acls[j]], lw=0.6 + 9 * share[j], alpha=0.85, zorder=2)
ax.scatter(X[A, 0], X[A, 1], s=120, marker="*", c=[CC[c] for c in acls], edgecolor=INK, lw=0.7, zorder=3)
for j in top3:
    v = X[A[j]] - x0; v = v / (np.linalg.norm(v) + 1e-9)
    ax.annotate(f"{100*share[j]:.0f}%", X[A[j]] + 0.55 * v, ha="center", va="center", fontsize=8.5, color=INK, zorder=5,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
ax.scatter(*x0, s=110, marker="X", color=INK, zorder=4)
ax.annotate("query", x0, (x0[0]-0.6, x0[1]-2.6), fontsize=8, color=INK, arrowprops=dict(arrowstyle="->", color=INK, lw=0.8))
frame(ax, "4. Explanation: which anchors gave\n    the light (shares add up exactly)")
plt.tight_layout(); plt.savefig("harbour_in_data.png", dpi=200); print("ok", share[top3].round(3), acls[top3])
