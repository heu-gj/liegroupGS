"""Offline TRAIN diagnostics of frozen input geometry; never imported by inference or training."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np

from .paths import read, sha, write, split, train_ids, R
from .sim3 import fit, pose_metrics
from .vggt_views import raw_pair, save, INK, AMBER, BLUE, GREEN


def reference():
    spec = split()
    capture = Path(spec["root"]) / "transforms.json"
    assert sha(capture) == spec["transforms_sha256"]
    data = read(capture)
    frames = [row for row in data["frames"] if row["split"] == "train"]
    np.testing.assert_array_equal(train_ids(), [f["frame_id"] for f in frames])
    return np.array(data["K"]), np.array([f["T_c2w"] for f in frames]), frames


def intrinsic_error(K, truth):
    v = np.array([K[:,0,0],K[:,1,1],K[:,0,2],K[:,1,2]]).T
    gt = truth[[0,1,0,1],[0,1,2,2]]
    fov = lambda x: np.degrees(2*np.arctan(np.array([80,60])/x[..., :2]))
    values = np.column_stack((v, fov(v)))
    err = values - np.r_[gt, fov(gt)]
    return {key:dict(mean=float(np.mean(x)),bias=float(e.mean()),mae=float(np.abs(e).mean()),
                     rmse=float(np.sqrt(np.mean(e**2)))) for key,x,e in
            zip(("fx","fy","cx","cy","fov_x_deg","fov_y_deg"),values.T,err.T,strict=True)}


def cameras(axes, data, gt, track_ids, report, colors):
    pts = np.concatenate([gt] + list(data.values()))[:,:3,3]
    for j, ((key,c),ax,col) in enumerate(zip(data.items(),axes,colors,strict=True)):
        for t in np.unique(track_ids):
            ind = np.where(track_ids==t)[0]
            for p, color in ((gt,INK),(c,col)):
                x, z = p[ind,0,3], -p[ind,2,3]
                ax.plot(x,z,c=color,lw=1,alpha=.86)
                ax.scatter(x,z,fc=color,s=2,lw=0,alpha=.75)
                ax.scatter(x[:1],z[:1],fc="white",ec=color,s=11,lw=.8,zorder=4)
        ax.set_title(key + f"    ATE {report[key]['pose']['ate']:.3f} m",weight="bold",color=col,pad=3)
        ax.set_aspect("equal")
        ax.set(xlim=(pts[:,0].min()-.23,pts[:,0].max()+.23),ylim=(-pts[:,2].max()-.23,-pts[:,2].min()+.23),
               xlabel="X (m)")
        ax.grid(alpha=.35,lw=.4)
        ax.tick_params(labelsize=7,length=2,pad=1.5)
        if j==0:
            ax.set_ylabel("−Z (m)")
        else:
            ax.set_yticklabels([])


def main():
    if not (R / "E2-F_fit.json").is_file():
        raise RuntimeError("Run after the E2-F endpoint has been frozen")
    out, models, _ = raw_pair()
    models["E2"] = out
    k, gt, frames = reference()
    tracks = np.array([r["trajectory_id"] for r in frames])
    data, report = {}, {}
    for key, source in models.items():
        p = source["c2w"]
        sim = fit(p[:,:3,3], gt[:,:3,3])
        data[key] = sim.poses(p)
        report[key] = dict(TRAIN_GT_fit=sim.as_dict(), pose=pose_metrics(data[key],gt,tracks),
                           intrinsics=intrinsic_error(source["K"],k))
    write(R / "vggt_camera_diagnostic.json",report)
    fig, axs = plt.subplots(1,3,figsize=(7.2,2.95))
    fig.subplots_adjust(top=.77,bottom=.16,left=.064,right=.994,wspace=.08)
    fig.text(.062,.985,"TRAIN camera centres after a single scene similarity",va="top",weight="bold",fontsize=10.5)
    fig.text(.062,.891,"Dark lines show ground truth. Coloured lines show estimates. Open circles mark path starts.",
             fontsize=8,va="top")
    cameras(axs,data,gt,tracks,report,[AMBER,BLUE,GREEN])
    save(fig,"04_cameras")

    fig,axs=plt.subplots(1,2,figsize=(7.2,2.63))
    fig.subplots_adjust(top=.763,bottom=.192,left=.076,right=.985,wspace=.225)
    fig.text(.07,.985,"Focal-length errors across all 210 TRAIN frames",va="top",weight="bold",fontsize=10.5)
    fig.text(.07,.885,f"Known focal length {k[0,0]:.2f} px at 160 × 120   /   Horizontal and vertical estimates shown separately",
             fontsize=7.9,va="top")
    bins = np.arange(-6,103,3)
    for j,ax in enumerate(axs):
        for name,tag,c in (("A0","Per-path",AMBER),("E2","Joint",GREEN)):
            err = models[name]["K"][:,j,j]-k[j,j]
            assert bins[0] <= err.min() and err.max() < bins[-1]
            values,edges=np.histogram(err,bins=bins)
            ax.stairs(values,edges,lw=1.4,fill=False,color=c,label=tag+f"   mean {err.mean():+.2f}")
            ax.stairs(values,edges,fill=True,color=c,alpha=.12)
        ax.axvline(0,c=INK,lw=.8,ls="--")
        ax.set(xlabel=("Horizontal" if j==0 else "Vertical")+" focal error (px)",xlim=(-6,102),ylabel="Frames")
        ax.legend(loc="upper right",frameon=False,fontsize=7.2)
        ax.grid(axis="y",lw=.4,alpha=.35)
    save(fig,"06_focal")


if __name__ == "__main__":
    main()
