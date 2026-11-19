"""Synthetic suite that fixes the combination rule of the rejection layer before any real-data evaluation.

Five kinds of unknown class, 3 or 6 known classes, 2/10/50 dimensions, 3 seeds (90 runs).
Known classes: unit-variance Gaussians whose centres lie on a circle in the first two
coordinates; any further coordinates are pure noise. Kinds of unknown cluster:
  gap      : centre of the circle, classes well separated (radius 5)
  overlap  : centre of the circle, classes overlapping (radius 2)
  far      : far outside the data (distance 12 from the origin)
  edge     : next to one class, 3 sd outward (radius 4)
  partial  : a copy of class 0 shifted by 5 sd in a single coordinate (radius 4)
Pre-registered selection criterion: the rule with the highest mean AUROC wins; if the two
means differ by less than 0.005, the rule with the higher worst-case AUROC wins.
Usage: python scripts/synthetic_suite.py [--out results_r2]
"""
import os, sys, json, argparse, warnings
import numpy as np
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from harbour.core import HARBOUR2
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

KINDS = {"gap": 5.0, "overlap": 2.0, "far": 3.0, "edge": 4.0, "partial": 4.0}


def scenario(kind, d, K, seed, n_fit=300, n_cal=80, n_test=150, n_unk=300):
    r = np.random.default_rng(seed)
    R = KINDS[kind]
    ang = 2 * np.pi * np.arange(K) / K
    C = np.zeros((K, d)); C[:, 0], C[:, 1] = R * np.cos(ang), R * np.sin(ang)
    def draw(c, n, sd=1.0):
        return c + sd * r.normal(size=(n, d))
    parts = {s: [draw(C[k], n) for k in range(K)] for s, n in (("fit", n_fit), ("cal", n_cal), ("test", n_test))}
    if kind in ("gap", "overlap"):
        U = draw(np.zeros(d), n_unk, 0.6)
    elif kind == "far":
        c = np.zeros(d); c[0], c[1] = 12 * np.cos(np.pi / K), 12 * np.sin(np.pi / K); U = draw(c, n_unk)
    elif kind == "edge":
        U = draw(C[0] * (R + 3.0) / R, n_unk, 0.6)
    else:  # partial: shift a single coordinate (a noise coordinate if one exists)
        c = C[0].copy(); j = 2 if d > 2 else 1; c[j] += 5.0; U = draw(c, n_unk)
    lab = lambda s: np.repeat(np.arange(K), len(parts[s][0]))
    return (np.vstack(parts["fit"]), lab("fit"), np.vstack(parts["cal"]), lab("cal"),
            np.vstack(parts["test"]), lab("test"), U)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=os.path.join(ROOT, "results_r2"))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    rows = []
    for kind in KINDS:
        for d in (2, 10, 50):
            for K in (3, 6):
                for seed in (0, 1, 2):
                    Xf, yf, Xc, yc, Xt, yt, U = scenario(kind, d, K, seed)
                    m = HARBOUR2(mu=1.0).fit(Xf, yf, Xc, yc)
                    sk, su = m.score(Xt), m.score(U)
                    lab = np.r_[np.zeros(len(Xt)), np.ones(len(U))]
                    auc = lambda a_, b_: float(roc_auc_score(lab, np.r_[a_, b_]))
                    nn = NearestNeighbors(n_neighbors=10).fit(Xf)
                    row = dict(kind=kind, d=d, K=K, seed=seed, acc=float((m.predict(Xt) == yt).mean()),
                               S=auc(sk["S"], su["S"]), e=auc(sk["e"], su["e"]), gap=auc(-sk["gap"], -su["gap"]),
                               fisher=auc(sk["R_all"]["fisher"], su["R_all"]["fisher"]),
                               max=auc(sk["R_all"]["max"], su["R_all"]["max"]),
                               knn_dist=auc(nn.kneighbors(Xt)[0].mean(1), nn.kneighbors(U)[0].mean(1)),
                               false_reject=float(sk["reject"].mean()), detect=float(su["reject"].mean()))
                    rows.append(row)
                    print(f"{kind:8s} d={d:2d} K={K} s={seed} | S {row['S']:.3f} e {row['e']:.3f} gap {row['gap']:.3f} "
                          f"fisher {row['fisher']:.3f} max {row['max']:.3f} kNN {row['knn_dist']:.3f}", flush=True)
    import pandas as pd
    D = pd.DataFrame(rows)
    cols = ["S", "e", "gap", "fisher", "max", "knn_dist", "false_reject", "detect"]
    by_kind = D.groupby("kind")[cols].mean().round(3)
    means = D[["fisher", "max"]].mean(); worst = D.groupby(["kind", "d", "K"])[["fisher", "max"]].mean().min()
    if abs(means["fisher"] - means["max"]) >= 0.005:
        chosen = means.idxmax()
    else:
        chosen = worst.idxmax()
    summary = dict(chosen_rule=chosen, mean_auroc=means.round(4).to_dict(), worst_case_auroc=worst.round(4).to_dict(),
                   overall=D[cols].mean().round(4).to_dict(), by_kind=by_kind.to_dict())
    D.to_csv(os.path.join(a.out, "synthetic_suite_runs.csv"), index=False)
    json.dump(summary, open(os.path.join(a.out, "synthetic_suite_summary.json"), "w"), indent=1)
    print("\nMean AUROC by kind of unknown:\n", by_kind.to_string())
    print("\nOverall:", summary["overall"])
    print(f"\nChosen rule: {chosen}  (mean {summary['mean_auroc']}, worst case {summary['worst_case_auroc']})")


if __name__ == "__main__":
    main()
