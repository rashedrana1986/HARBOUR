import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
INK="#0b0b0b"; MUT="#52514e"; B="#2a78d6"; O="#eb6834"; G="#1baf7a"; Y="#eda100"; GR="#c9c8c3"
fig, ax = plt.subplots(figsize=(15, 7.2)); ax.set_xlim(0, 15); ax.set_ylim(0, 7.2); ax.axis("off")
rng = np.random.default_rng(1)
def box(x, y, w, h, title, body, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=GR, lw=1))
    ax.text(x + w/2, y + h - 0.22, title, ha="center", va="top", fontsize=9.5, weight="bold", color=INK)
    ax.text(x + w/2, y + 0.12, body, ha="center", va="bottom", fontsize=7.6, color=MUT, linespacing=1.25)
def arrow(x1, x2, y):
    ax.add_patch(FancyArrowPatch((x1, y), (x2, y), arrowstyle="-|>", mutation_scale=12, color=MUT, lw=1.1))
# ---------- row 1: neural network
ax.text(0.15, 6.95, "Neural network (MLP)", fontsize=11.5, weight="bold", color=INK, va="top")
ax.text(0.15, 6.6, "knowledge is stored in many weights; learned by backpropagation; reasons are hidden",
        fontsize=8.5, color=MUT, va="top")
xs = [1.0, 3.3, 5.6, 7.9]; ns = [5, 7, 7, 3]; ys0 = 4.7
P = []
for x, n in zip(xs, ns):
    yy = ys0 + (np.arange(n) - (n-1)/2) * 0.32; P.append(yy)
for i in range(3):
    for a in P[i]:
        for b in P[i+1]: ax.plot([xs[i], xs[i+1]], [a, b], color=GR, lw=0.5, zorder=1)
for x, yy, c in zip(xs, P, [MUT, B, B, O]):
    ax.scatter([x]*len(yy), yy, s=90, color="white", edgecolor=c, lw=1.6, zorder=3)
for x, t in zip(xs, ["input\nfeatures", "hidden layer 1\n(neurons)", "hidden layer 2\n(neurons)", "output\n(softmax)"]):
    ax.text(x, 3.35, t, ha="center", va="top", fontsize=8, color=MUT)
ax.text(10.2, 4.75, "→  class + confidence\n\n•  no built-in 'I don't know'\n•  explanation needs SHAP/LIME\n    (approximate, slow)",
        fontsize=8.8, color=INK, va="center")
ax.plot([0.15, 14.85], [2.75, 2.75], color=GR, lw=0.8, ls="--")
# ---------- row 2: HARBOUR
ax.text(0.15, 2.6, "HARBOUR (non-neural, geometric)", fontsize=11.5, weight="bold", color=INK, va="top")
ax.text(0.15, 2.25, "knowledge is stored in the training records themselves; learned by solving one linear system; reasons are exact",
        fontsize=8.5, color=MUT, va="top")
W, H, Y0 = 2.18, 1.9, 0.05; X0 = [0.15, 2.6, 5.05, 7.5, 9.95, 12.4]
cards = [("1. Input", "a new record x\n(features of a patient,\na network flow, a field)", "#f6f6f4"),
         ("2. Graph", "every training record is a\nnode, joined to its k\nnearest neighbours", "#eef4fb"),
         ("3. Anchors", "a few cluster centres per\nclass become 'light\nsources' (stars)", "#eef4fb"),
         ("4. Potentials", "light spreads over the\ngraph: (L + μD) G = s\n(screened Neumann)", "#eef4fb"),
         ("5. Class scores", "u_c(x) = Σ_j α_j G_j(x)\nlight reaching x from the\nanchors of class c", "#eef4fb"),
         ("6. Output", "class = brightest light\n'unknown' if escape e(x)\nis high; exact reasons φ_j", "#fdf0e9")]
for x, (t, b, fc) in zip(X0, cards): box(x, Y0, W, H, t, b, fc)
for i in range(5): arrow(X0[i] + W + 0.02, X0[i+1] - 0.02, Y0 + H/2)
# mini glyphs
cx, cy = X0[1] + W/2, Y0 + 1.25
pts = np.c_[rng.normal(cx, 0.35, 14), rng.normal(cy, 0.12, 14)]
for i in range(14):
    d = np.argsort(((pts - pts[i])**2).sum(1))[1:3]
    for j in d: ax.plot(*pts[[i, j]].T, color=GR, lw=0.6)
ax.scatter(*pts.T, s=10, color=B, zorder=3)
cx = X0[2] + W/2
for k, c in enumerate([B, O, G]): ax.scatter(cx - 0.45 + 0.45*k, cy, s=140, marker="*", color=c, edgecolor=INK, lw=0.6)
cx = X0[3] + W/2
cyp = cy - 0.06
for r, a in zip([0.30, 0.21, 0.13, 0.06], [0.15, 0.3, 0.5, 0.9]):
    ax.add_patch(plt.Circle((cx, cyp), r, color=O, alpha=a, lw=0))
cx = X0[4] + W/2
for k, (c, h) in enumerate(zip([B, O, G], [0.18, 0.4, 0.1])):
    ax.add_patch(plt.Rectangle((cx - 0.4 + 0.3*k, cy - 0.2), 0.2, h, color=c))
cx = X0[5] + W/2
ax.text(cx, cy, "orange  ✓   or   unknown ?", ha="center", va="center", fontsize=8.5, color=INK, weight="bold")
plt.savefig("harbour_vs_nn.png", dpi=200, bbox_inches="tight"); print("ok")
