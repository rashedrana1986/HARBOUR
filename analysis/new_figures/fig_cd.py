import re, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import friedmanchisquare, rankdata
t = open(sys.argv[1] if len(sys.argv) > 1 else "out/tables/e1_f1_sd.tex").read()
hdr = ["HARBOUR","Poisson-type","Log. regression","k-NN","Random forest","XGBoost","MLP","ResNet","FT-Transformer"]
rows=[]
for l in t.split("\n"):
    if l.count("&")==9 and not l.startswith("Dataset"):
        rows.append([float(x) for x in re.findall(r"(\d\.\d{3})\}?\\,", l)])
M=np.array(rows); print(M.shape)
R=np.array([rankdata(-r) for r in M]); mr=R.mean(0)
print("from 3-dec table", dict(zip(hdr,mr.round(2))))
# mean ranks from the full-precision results (as reported in the text)
mr=np.array([5.83,7.50,5.83,6.17,4.17,2.83,3.67,4.17,4.83])
print(dict(zip(hdr,mr.round(2)))); print("friedman p", friedmanchisquare(*M.T).pvalue.round(3))
k,N=len(hdr),len(M); cd=3.102*np.sqrt(k*(k+1)/(6*N)); print("CD",round(cd,2))
order=np.argsort(mr)
fig,ax=plt.subplots(figsize=(8,2.6)); ax.set_xlim(1,k); ax.set_ylim(0,1); ax.axis("off")
ax.plot([1,k],[0.8,0.8],c="k",lw=1)
for i in range(1,k+1): ax.plot([i,i],[0.8,0.83],c="k",lw=1); ax.text(i,0.87,str(i),ha="center",fontsize=8)
half=(k+1)//2
for n,j in enumerate(order):
    left=n<half; y=0.65-0.1*(n if left else n-half)
    x=mr[j]; xt=0.6 if left else k+0.4
    ax.plot([x,x],[0.8,y],c="k",lw=0.8); ax.plot([x,xt+ (0.25 if left else -0.25)],[y,y],c="k",lw=0.8)
    ax.text(xt,y,f"{hdr[j]} ({x:.2f})",ha="right" if left else "left",va="center",fontsize=8,
            color="#eb6834" if hdr[j]=="HARBOUR" else "k")
ax.plot([1,1+cd],[0.97,0.97],c="k",lw=1.5); ax.text(1+cd/2,1.0,f"CD = {cd:.2f}",ha="center",fontsize=8)
ax.plot([mr.min(),mr.max()],[0.76,0.76],c="k",lw=3)
plt.savefig("fig_cd.png",dpi=200,bbox_inches="tight"); print("ok")
