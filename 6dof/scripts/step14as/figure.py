"""Regenerate the radius-only ablation figure after running step14as.archived."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from step14a.assets import read
from . import NAME

ROOT = Path(__file__).resolve().parents[2]


def draw():
    stats = read(ROOT/"results"/NAME/"radius_ablation"/"radius_results.json")["scores"]
    dest = ROOT/"figures"/NAME/"radius_ablation"
    dest.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.size":9, "axes.spines.right":False, "axes.spines.top":False,
                         "axes.edgecolor":"#aeb8c3", "axes.labelcolor":"#24394a",
                         "text.color":"#172a39", "xtick.color":"#344456", "ytick.color":"#344456",
                         "pdf.fonttype":42})
    fig,(ax,bx) = plt.subplots(1,2,figsize=(9.2,4.0),gridspec_kw={"width_ratios":[1,1.48]})
    fig.subplots_adjust(left=.078,right=.986,top=.765,bottom=.19,wspace=.30)
    fig.text(.022,.934,"Trajectory scale from the VGGT camera radius",weight="bold",size=13)
    fig.text(.022,.88,"Replica  /  office_2      ·      15 frames per trajectory      ·      Scale only, no pose correction",size=9)
    methods = ["B0","B0-S","B0-R"]
    palette = ["#8c99a8","#d38037","#006c75"]
    for panel,label in zip((ax,bx),("a    TRAIN  /  leave one out","b    VAL  /  frozen predictions")):
        panel.set_title(label,loc="left",size=10,fontweight="bold",pad=10)
        panel.set_axisbelow(True)
        panel.grid(axis="y",color="#e0e7ed",lw=.6)
        panel.tick_params(length=0,pad=5)
        panel.set_ylabel("Position RMSE (mm)")
    ax.set_ylim(0,1350)
    for i,m in enumerate(methods):
        s = stats["TRAIN"][m]
        values = list(s["per_path_mm"].values())
        ax.scatter(i+np.linspace(-.15,.15,len(values)), sorted(values),s=13,linewidth=0,
                   alpha=.6,c=palette[i])
        ax.plot([i-.24,i+.24],[s["pooled_mm"]]*2,lw=3,c=palette[i])
        ax.text(i,1220,f'{s["pooled_mm"]:.1f}',ha="center",color=palette[i],weight="bold")
    ax.set_xticks([0,1,2],["B0*","B0-S","B0-R"])
    ax.set_yticks(np.arange(0,1201,300))
    x = np.arange(4)
    for j,m in enumerate(methods):
        val = stats["VAL"][m]
        v = [*val["per_path_mm"].values(),val["pooled_mm"]]
        bars = bx.bar(x+(j-1)*.25,v,width=.218,color=palette[j])
        bx.bar_label(bars,fmt="%.0f",fontsize=7.3,padding=2)
    bx.set_xticks(x,["traj_006","traj_008","traj_013","Pooled"])
    bx.set_ylim(0,1690)
    bx.set_yticks(np.arange(0,1501,300))
    bx.axvline(2.5,color="#b3bfca",ls="--",lw=.7)
    fig.text(.022,.066,"B0* assumes 1 m per native unit.   B0-S uses a shared scale.   B0-R learns one scale per path from the camera radius.",size=8.3)
    fig.text(.022,.022,"Dots show individual TRAIN trajectories. Horizontal marks and bold values show pooled TRAIN RMSE.",size=8.3)
    for ext in ("pdf","png"):
        fig.savefig(dest/f"radius_ablation.{ext}",dpi=300,bbox_inches="tight",metadata={"Creator":"Step14A-S"})
    plt.close(fig)


if __name__ == "__main__":
    draw()
