# Reproduces figures of the paper from the files in results/ (600 dpi).
import os
HERE=os.path.dirname(os.path.abspath(__file__))
RES=os.path.join(HERE,"..","results")
OUT=os.path.join(HERE,"..","figures")
os.makedirs(OUT,exist_ok=True)
import re, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R=RES
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"font.family":"DejaVu Sans"})
g=pd.read_csv(f"{R}/tables/G_sensor_perturbations.csv"); a2=pd.read_csv(f"{R}/tables/A2_fold_level_mean_sd.csv")
img={"fusion_cbam_masksup":"image_cbam_masksup","fusion_cbam":"image_cbam"}
conds=[("clean","Real sensors"),("missing_modality","Sensors off"),("temporal_shuffle","Time steps shuffled"),("mean_imputed","Sensors set to mean"),("shuffled_context","Sensors from another sample")]
cols=["#C44E52","0.45","#8172B3","#937860","#4C72B0"]
f,axs=plt.subplots(1,2,figsize=(7.4,3.4),gridspec_kw={"width_ratios":[1.25,1]})
ax=axs[0]
for i,fu in enumerate(["fusion_cbam_masksup","fusion_cbam"]):
    base=float(a2[a2.variant.str.startswith(img[fu])]["accuracy"].iloc[0].split("±")[0])*100
    ax.bar(i*7,base,0.85,color="#55A868",label="Image-only model" if i==0 else None)
    for k,(p,l) in enumerate(conds):
        v=g[(g.variant==fu)&(g.perturbation==p)]["accuracy"].iloc[0]*100
        ax.bar(i*7+1+k,v,0.85,color=cols[k],label=l if i==0 else None)
ax.set_xticks([3,10]); ax.set_xticklabels(["This study\n(mask-supervised CBAM)","Fusion + CBAM"],fontsize=8)
ax.set_ylim(85,97.5); ax.set_ylabel("Accuracy (%)"); ax.set_title("(a) Accuracy under sensor perturbations",fontsize=9)
ax.legend(frameon=False,fontsize=6.5,ncol=2,loc="upper right")
ax=axs[1]
def ci(t): return [float(x) for x in re.match(r"([-+\d.]+) \[([-+\d.]+), ([-+\d.]+)\]",t).groups()]
j=pd.read_csv(f"{R}/tables/J_sensor_gain_real_vs_controls.csv")
for i,fu in enumerate(["fusion_cbam_masksup","fusion_cbam"]):
    r=j[j["fusion vs image model"].str.startswith(fu+" ")].iloc[0]
    for k,(c,l,col) in enumerate([("mean Δ real sensors [95% CI]","Real sensors","#C44E52"),("sensors OFF","Sensors off","0.45"),("SHUFFLED sensors","Sensors from another sample","#4C72B0")]):
        m,lo,hi=ci(r[c]); ax.errorbar(i+(k-1)*0.22,m,yerr=[[m-lo],[hi-m]],fmt="o",ms=4.5,capsize=2.5,color=col,label=l if i==0 else None)
ax.axhline(0,lw=0.8,color="k"); ax.set_xticks([0,1]); ax.set_xticklabels(["This study","Fusion + CBAM"],fontsize=8); ax.set_xlim(-0.6,1.6)
ax.set_ylabel("Δ log P(true class) vs matched\nimage-only model (nats, 95% CI)"); ax.set_ylim(-0.2,0.25)
ax.legend(frameon=False,fontsize=6.3,loc="upper right",ncol=1,handletextpad=0.3); ax.set_title("(b) Probability of the true class",fontsize=9)
f.tight_layout(); f.savefig(os.path.join(OUT,"fig8_sensor_contribution.png"),dpi=600)
