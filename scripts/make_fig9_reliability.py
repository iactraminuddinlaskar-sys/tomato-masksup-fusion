# Reproduces figures of the paper from the files in results/ (600 dpi).
import os
HERE=os.path.dirname(os.path.abspath(__file__))
RES=os.path.join(HERE,"..","results")
OUT=os.path.join(HERE,"..","figures")
os.makedirs(OUT,exist_ok=True)
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R=RES+"/"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.spines.top":False,"axes.spines.right":False})
V=["image_only","image_cbam","image_cbam_masksup","fusion_cbam","fusion_cbam_masksup"]
L=["Image only","Image + CBAM","Image + CBAM (mask-sup.)","Fusion + CBAM","This study"]
C=["#8C8C8C","#4C72B0","#55A868","#DD8452","#C44E52"]; LS=["-","-","-","-","-"]; LW=[1,1,1,1,1.8]
D={v:pd.read_csv(R+f"predictions/oof_{v}.csv") for v in V}
f,axs=plt.subplots(1,3,figsize=(7.2,2.6))
cov=np.linspace(0.05,1,96)
for v,l,c,w in zip(V,L,C,LW):
    accs=[]
    for s,g in D[v].groupby("seed"):
        o=np.argsort(-g.msp.values); corr=(g.y_true.values==g.y_pred.values)[o]
        n=len(corr); accs.append([corr[:max(1,int(round(k*n)))].mean() for k in cov])
    axs[0].plot(cov*100,np.mean(accs,0)*100,color=c,lw=w,label=l)
axs[0].set_xlabel("Coverage (%)"); axs[0].set_ylabel("Accuracy on answered images (%)"); axs[0].set_ylim(90,100.3)
axs[0].set_title("(a) Accuracy–coverage",fontsize=8.5)
bins=np.linspace(0,1,16)
for ax,col,t in [(axs[1],"msp","(b) Before temperature scaling"),(axs[2],"ts_msp","(c) After temperature scaling")]:
    ax.plot([0,1],[0,1],ls="--",lw=0.8,color="k")
    for v,l,c,w in [(V[0],L[0],C[0],1.3),(V[4],L[4],C[4],1.8)]:
        d=D[v]; conf=d[col].values; corr=(d.y_true==d.y_pred).values
        idx=np.clip(np.digitize(conf,bins)-1,0,14); xs,ys=[],[]
        for b in range(15):
            m=idx==b
            if m.sum()>=15: xs.append(conf[m].mean()); ys.append(corr[m].mean())
        ax.plot(xs,ys,marker="o",ms=2.5,color=c,lw=w)
    ax.set_xlim(0.3,1.0); ax.set_ylim(0.3,1.0); ax.set_aspect("equal")
    ax.set_xlabel("Confidence (MSP)"); ax.set_title(t,fontsize=8.5)
axs[1].set_ylabel("Observed accuracy")
h,l=axs[0].get_legend_handles_labels()
f.legend(h,l,ncol=5,frameon=False,loc="upper center",fontsize=7)
f.tight_layout(rect=(0,0,1,0.9)); f.savefig(os.path.join(OUT,"fig9_reliability.png"),dpi=600)
