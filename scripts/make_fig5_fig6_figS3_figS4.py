# Reproduces figures of the paper from the files in results/ (600 dpi).

import os
HERE=os.path.dirname(os.path.abspath(__file__))
RES=os.path.join(HERE,"..","results")
OUT=os.path.join(HERE,"..","figures")
os.makedirs(OUT,exist_ok=True)
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
R=RES+"/"
DPI=600
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.spines.top":False,"axes.spines.right":False})
V=["image_only","image_cbam","image_cbam_masksup","fusion_cbam","fusion_cbam_masksup"]
L={"image_only":"Image only","image_cbam":"Image +\nCBAM","image_cbam_masksup":"Image + CBAM\n(mask-sup.)",
   "fusion_cbam":"Fusion +\nCBAM","fusion_cbam_masksup":"This study"}
CL=["early_blight","healthy","late_blight","leaf_miner"]; CN=["Early blight","Healthy","Late blight","Leaf miner"]

# ---- Fig 5
ps=pd.read_csv(R+"tables/per_seed_metrics.csv"); ps=ps[ps.variant.isin(V)]
g=ps.groupby("variant")[["accuracy","macro_f1"]].agg(["mean","std"]).loc[V]*100
f,ax=plt.subplots(figsize=(6.3,3.0)); x=np.arange(len(V)); w=0.36
for i,(m,lab,c) in enumerate([("accuracy","Accuracy","#4C72B0"),("macro_f1","Macro-F1","#DD8452")]):
    mu,sd=g[(m,"mean")].values,g[(m,"std")].values
    ax.bar(x+(i-.5)*w,mu,w,yerr=sd,capsize=2.5,color=c,label=lab,error_kw=dict(lw=0.8))
    for xi,v,e in zip(x+(i-.5)*w,mu,sd): ax.text(xi,v+e+0.12,f"{v:.1f}",ha="center",va="bottom",fontsize=6.5)
ax.set_xticks(x); ax.set_xticklabels([L[v] for v in V]); ax.set_ylim(85,96.5); ax.set_ylabel("Score (%)")
ax.legend(frameon=False,ncol=2,loc="upper left")
f.tight_layout(); f.savefig(os.path.join(OUT,"figS3_main_performance.png"),dpi=DPI); plt.close(f)
print(g.round(2))

# ---- Fig 6
M=["image_only","image_cbam_masksup","fusion_cbam","fusion_cbam_masksup"]
T=["(a) Image only","(b) Image + CBAM (mask-sup.)","(c) Fusion + CBAM","(d) This study"]
f,axs=plt.subplots(1,4,figsize=(7.2,2.25))
for ax,m,t in zip(axs,M,T):
    d=pd.read_csv(R+f"predictions/oof_{m}.csv")
    cm=np.zeros((4,4))
    for a,b in zip(d.y_true,d.y_pred): cm[a,b]+=1
    cm=cm/cm.sum(1,keepdims=True)
    ax.imshow(cm,cmap="Blues",vmin=0,vmax=1)
    for i in range(4):
        for j in range(4): ax.text(j,i,f"{cm[i,j]:.2f}",ha="center",va="center",fontsize=6.5,color="white" if cm[i,j]>.5 else "black")
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(CN,rotation=40,ha="right",fontsize=6.5); ax.set_yticklabels(CN if m==M[0] else [],fontsize=6.5)
    ax.set_title(t,fontsize=7.5); ax.set_xlabel("Predicted",fontsize=7)
    for s in ax.spines.values(): s.set_visible(True)
    print(m,np.round(np.diag(cm),3))
axs[0].set_ylabel("True",fontsize=7)
f.tight_layout(); f.savefig(os.path.join(OUT,"fig5_confusion_matrices.png"),dpi=DPI); plt.close(f)

# ---- Fig 7: re-compose panels from the run's figure, dropping the oracle columns
im=Image.open(R+"run_figures/attention_examples.jpg").convert("RGB")
cx=[(104,603),(664,1163),(1223,1722),(1782,2281),(2341,2840),(2900,3399),(3460,3959)]
ry=[(216,714),(759,1257),(1302,1800),(1845,2343),(2388,2886),(2931,3429),(3474,3972),(4017,4515)]
heads=["Image","Leaf mask","Image only\n(Grad-CAM)","Image + CBAM\n(CBAM)","Image + CBAM\nmask-sup. (CBAM)","Fusion + CBAM\n(CBAM)","This study\n(CBAM)"]
rl=["Early blight","Early blight","Healthy","Healthy","Late blight","Late blight","Leaf miner","Leaf miner"]
f,axs=plt.subplots(8,7,figsize=(7.2,8.6),gridspec_kw=dict(wspace=0.04,hspace=0.04))
for i,(y0,y1) in enumerate(ry):
    for j,(x0,x1) in enumerate(cx):
        ax=axs[i,j]; ax.imshow(im.crop((x0,y0,x1,y1)),interpolation="lanczos"); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(False)
        if i==0: ax.set_title(heads[j],fontsize=6.5)
        if j==0: ax.set_ylabel(rl[i],fontsize=7)
f.subplots_adjust(left=0.04,right=0.995,top=0.955,bottom=0.005)
f.savefig(os.path.join(OUT,"fig6_attention_examples.jpg"),dpi=DPI,pil_kwargs={"quality":95}); plt.close(f)

# ---- Fig 8
D=pd.read_csv(R+"tables/D_attention_localisation.csv"); D["variant"]=D.variant.str.replace(" (proposed)","",regex=False)
def ms(s): a,b=s.split("±"); return float(a),float(b)
f,axs=plt.subplots(1,2,figsize=(7.2,2.9),sharey=True)
for ax,col,ref,rl_,t in [(axs[0],"share inside leaf",0.521,"Uniform map (0.52)","(a) Attention share inside the leaf"),
                         (axs[1],"pixel AUROC",0.5,"No separation (0.5)","(b) Pixel AUROC against the leaf mask")]:
    for k,(mp,lab,c) in enumerate([("cbam","CBAM attention map","#4C72B0"),("gradcam","Grad-CAM (final layer)","#DD8452")]):
        for i,v in enumerate(V):
            r=D[(D.variant==v)&(D["map"]==mp)]
            if len(r):
                mu,sd=ms(r[col].iloc[0]); ax.bar(i+(k-.5)*0.38,mu,0.38,yerr=sd,capsize=2,color=c,label=lab if i==3 else None,error_kw=dict(lw=0.8))
    ax.axhline(ref,ls="--",lw=0.8,color="k",label=rl_)
    ax.set_xticks(range(5)); ax.set_xticklabels([L[v] for v in V],fontsize=6.8); ax.set_ylim(0,1.0); ax.set_title(t,fontsize=8.5)
axs[0].set_ylabel("Value")
h1,l1=axs[0].get_legend_handles_labels(); h2,l2=axs[1].get_legend_handles_labels()
f.legend(h1[1:]+[h1[0],h2[0]],l1[1:]+[l1[0],l2[0]],ncol=4,frameon=False,fontsize=7,loc="upper center")
f.tight_layout(rect=(0,0,1,0.92)); f.savefig(os.path.join(OUT,"figS4_attention_localisation.png"),dpi=DPI); plt.close(f)
