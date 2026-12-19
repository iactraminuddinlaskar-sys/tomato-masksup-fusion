# Reproduces figures of the paper from the files in results/ (600 dpi).
import os
HERE=os.path.dirname(os.path.abspath(__file__))
RES=os.path.join(HERE,"..","results")
OUT=os.path.join(HERE,"..","figures")
os.makedirs(OUT,exist_ok=True)
import re, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"font.family":"DejaVu Sans"})
e=pd.read_csv(os.path.join(RES,"tables","E_background_shortcut.csv"))
e["v"]=e.variant.str.replace(r" .*","",regex=True)
def ms(s):
    m=re.match(r"\s*([-+\d.]+)\s*±\s*([-+\d.]+)",str(s)); return (float(m.group(1)),float(m.group(2))) if m else (float(s),0.0)
P=["clean","leaf_only_black","leaf_only_mean","background_only","background_swap"]
PL=["Original image","Leaf on black","Leaf on grey","Background only","Background swap"]
C=["#4C72B0","#55A868","#8172B3","#C44E52","#DD8452"]
LAB={"image_only":"Image only","image_cbam":"Image +\nCBAM","image_cbam_masksup":"Image + CBAM\n(mask-sup.)","fusion_cbam":"Fusion +\nCBAM","fusion_cbam_masksup":"This study"}
left=[("image_only","none"),("image_cbam","none"),("image_cbam_masksup","none"),("fusion_cbam","active"),("fusion_cbam_masksup","active")]
right=[("fusion_cbam","ablated"),("fusion_cbam_masksup","ablated")]
f,axs=plt.subplots(1,2,figsize=(7.4,3.4),gridspec_kw={"width_ratios":[5,2.4]},sharey=True)
w=0.16
for ax,rows,title in ((axs[0],left,"(a) Image-only models and fusion models with sensors on"),(axs[1],right,"(b) Fusion models, sensors off")):
    for i,(p,pl) in enumerate(zip(P,PL)):
        vals=[ms(e[(e.v==v)&(e.sensors==s)][p].iloc[0]) for v,s in rows]
        ax.bar(np.arange(len(rows))+(i-2)*w,[a*100 for a,_ in vals],w,yerr=[b*100 for _,b in vals],capsize=1.5,color=C[i],label=pl,edgecolor="white",linewidth=0.4)
    ax.axhline(25,ls="--",lw=0.8,color="k",label="Chance (25%)")
    ax.set_xticks(range(len(rows))); ax.set_xticklabels([LAB[v] for v,_ in rows],fontsize=7.5)
    ax.set_title(title,fontsize=8.5); ax.set_ylim(0,100)
axs[0].set_ylabel("Accuracy (%)"); h,l=axs[0].get_legend_handles_labels()
f.legend(h,l,frameon=False,fontsize=7.5,ncol=6,loc="upper center",columnspacing=1.0,handlelength=1.6,bbox_to_anchor=(0.5,1.0))
f.tight_layout(rect=(0,0,1,0.92)); f.savefig(os.path.join(OUT,"fig7_background_shortcut.png"),dpi=600)
print("ok")
