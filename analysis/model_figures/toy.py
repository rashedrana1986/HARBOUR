import sys, numpy as np, matplotlib
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from harbour.core import HARBOUR2, knn
rng = np.random.default_rng(3)
C = np.array([[-2.2, 0.0], [1.6, 1.8], [1.6, -1.8]])
X = np.vstack([c + rng.normal(scale=[0.75, 0.55], size=(260, 2)) @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
               for c, a in zip(C, [0.3, -0.6, 0.6])]); y = np.repeat([0, 1, 2], 260)
p = rng.permutation(len(y)); X, y = X[p], y[p]
m = HARBOUR2(mu=1.0, random_state=0).fit(X[:600], y[:600], X[600:], y[600:])
Xf, yf = X[:600], y[:600]
g = np.linspace(-5.2, 5.2, 260); GX, GY = np.meshgrid(g, g); Q = np.c_[GX.ravel(), GY.ravel()]
out = m.score(Q); P = out["P"]; e = out["e"]; R = out["R"]; rej = out["reject"]
att = m.attributions(np.array([[0.3, 0.7]]))
L = m.layers[-1]
print({k: (np.shape(v) if hasattr(v, "shape") else type(v)) for k, v in L.items()})
print("anchors", np.shape(att["anchors"]), "phi", att["phi"].shape, "pred", att["pred"], "reject frac", rej.mean())
np.savez("toy.npz", X=Xf, y=yf, GX=GX, GY=GY, P=P, e=e, R=R, rej=rej, u=out["u"],
         anchors=np.asarray(att["anchors"]), acls=np.asarray(att["acls"]), phi=att["phi"], theta=m.theta_R_[m.rule])
