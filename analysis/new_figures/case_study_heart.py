import os, sys, numpy as np, pandas as pd
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
from harbour.datasets import load_heart, Prep
from harbour.core import HARBOUR2
from sklearn.model_selection import train_test_split
d=load_heart(); X,y=d["sites"]["Cleveland"]
idx=np.arange(len(y)); tr,te=train_test_split(idx,test_size=0.3,stratify=y,random_state=0)
fi,ca=train_test_split(tr,test_size=0.2,stratify=y[tr],random_state=0)
p=Prep().fit(X.iloc[fi],d["cat"])
Zf,Zc,Zt=[p.transform(X.iloc[i]) for i in (fi,ca,te)]
m=HARBOUR2(mu=0.1,prior=0.0).fit(Zf,y[fi],Zc,y[ca])
out=m.score(Zt); A=m.attributions(Zt)
pred=A["pred"]; acc=(m.classes_[pred]==y[te]).mean()
print("n_fit",len(fi),"n_cal",len(ca),"n_test",len(te),"acc",round(acc,3),"rejected",out["reject"].mean())
cells=A["cells"]; acls=A["acls"]; anchors=A["anchors"]
Xf=X.iloc[fi].reset_index(drop=True)
print("cells per class", np.bincount(acls), [len(c) for c in cells])
def summ(mem):
    s=Xf.iloc[mem]
    return dict(n=len(mem),age=round(s.age.mean(),1),male=round((s.sex.astype(str)=="Male").mean(),2),
      cp=s.cp.astype(str).value_counts(normalize=True).round(2).to_dict(),exang=round((s.exang.astype(str)=="Yes").mean(),2),
      oldpeak=round(s.oldpeak.mean(),2),thalach=round(s.thalach.mean(),1),chol=round(s.chol.mean(),1),trestbps=round(s.trestbps.mean(),1))
print("value sets:", {c:sorted(Xf[c].astype(str).unique()) for c in ["sex","cp","exang","fbs","restecg"]})
# candidate patients: correct, accepted, positive class, top share large
phi=A["phi"]; share=phi/phi.sum(1,keepdims=True)
for i in range(len(te)):
    c=pred[i]; mask=acls==c
    sh=share[i][mask]; order=np.argsort(-sh)
    ok=(m.classes_[c]==y[te][i]) and not out["reject"][i]
    if ok and c==1:
        print(i, "true",y[te][i],"P",out["P"][i].round(3),"e",round(out["e"][i],4),"R",round(out["R"][i],3),"top shares",sh[order][:3].round(3))


def rec(r):
    return {k:(r[k] if not isinstance(r[k],float) else round(r[k],1)) for k in ["age","sex","cp","trestbps","chol","fbs","restecg","thalach","exang","oldpeak"]}
for i in [33]:
    c=pred[i]; mask=np.where(acls==c)[0]; sh=share[i][mask]; order=np.argsort(-sh)
    print("\nPATIENT", i, rec(X.iloc[te[i]]), "true", y[te][i])
    print("P",out["P"][i].round(3),"e",round(out["e"][i],4),"gap",round(out["gap"][i],3),"R",round(out["R"][i],3),"theta",round(m.theta_R_["max"],3))
    print("all shares predicted class:", sorted(sh.round(3),reverse=True), "sum phi", phi[i][mask].sum(), "u", A["u"][i])
    for r_,j in enumerate(mask[order][:3]):
        print(f" cell rank{r_+1} share {share[i][j]:.3f} anchor:", rec(Xf.iloc[anchors[j]] if False else X.iloc[fi[anchors[j]]]))
        print("   summary:", summ(cells[j]))
    # other class score
    print(" competing class potential share u0/u1:", out["u"][i])
rej=np.where(out["reject"])[0]
for i in rej:
    st_pe=(len(m.cal_e_)-np.searchsorted(m.cal_e_,out["e"][i],side="left")+1)/(len(m.cal_e_)+1)
    st_pg=(np.searchsorted(m.cal_g_,out["gap"][i],side="right")+1)/(len(m.cal_g_)+1)
    print("REJ",i,rec(X.iloc[te[i]]),"true",y[te][i],"pred",pred[i],"P",out["P"][i].round(3),"e",round(out["e"][i],3),"p_e",round(st_pe,3),"p_g",round(st_pg,3))
print("cal e quantiles", np.quantile(m.cal_e_,[0.5,0.95,1]).round(3))
print("test e median", np.median(out["e"]).round(3))
i=33; c=pred[i]; mask=np.where(acls==c)[0]; sh=share[i][mask]; order=np.argsort(-sh)
for j in mask[order][:3]:
    s=Xf.iloc[cells[j]]
    print("ecg hyp share", round((s.restecg.astype(str)=="probable/definite hypertrophy").mean(),2), "n", len(cells[j]), "age sd", round(s.age.std(),1))
print("n rejected", out["reject"].sum(), "wrong among rejected", ((m.classes_[pred]!=y[te]) & out["reject"]).sum(), "error accepted", ((m.classes_[pred]!=y[te]) & ~out["reject"]).sum()/ (~out["reject"]).sum())
