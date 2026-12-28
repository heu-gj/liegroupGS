"""Direct RGB point maps, depth backprojection and confidence. TRAIN predictions only."""
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
import numpy as np

from step14a.assets import read, write, sha
from .paths import D, W, R, FIG, train_ids
from .sim3 import Similarity


BLUE, GREEN, AMBER, INK = "#22669E", "#007B72", "#B64B2B", "#203244"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.8,
                     "figure.titlesize": 11, "pdf.fonttype": 42, "axes.titleweight": "medium",
                     "axes.edgecolor": "#9FABB5", "axes.labelcolor": INK, "text.color": INK,
                     "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": .6})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"vggt_{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=.06)
    plt.close(fig)


def diagram():
    fig, ax = plt.subplots(figsize=(7.2, 2.32))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    def box(center, width, label, color):
        x, y = center
        ax.add_patch(patches.FancyBboxPatch((x-width/2, y-.118), width, .236,
                     boxstyle="round,pad=.008,rounding_size=.013", lw=.8, facecolor=color+"0C", edgecolor=color))
        ax.text(x, y, label, va="center", ha="center", color=color, linespacing=1.45, fontsize=8.4)
    def arrow(x, xx, y, color):
        ax.annotate("", xy=(xx,y), xytext=(x,y), arrowprops=dict(arrowstyle="-|>", lw=.9, color=color))
    ax.text(.005,.965,"A    Independent inference and visual registration", weight="bold", color=AMBER, fontsize=9)
    ax.text(.005,.455,"B    One scene with shared attention", weight="bold", color=GREEN, fontsize=9)
    for y, color, labels in ((.748, AMBER, ["14 paths\n15 frames each","14 VGGT runs\n14 local frames",
                                            "RGB matching\nRegister paths","Registered cloud\nA0 or B0"]),
                              (.235, GREEN, ["210 TRAIN frames\nOriginal order","1 VGGT run\n24 global layers",
                                             "Camera + depth\nShared scale","Joint cloud\nE2 / E3-a"])):
        for x, label in zip([.103,.365,.628,.893],labels):
            box((x,y),.184,label,color)
        for x in [.203,.465,.729]:
            arrow(x,x+.058,y,color)
    ax.text(.5,.012,"Frozen VGGT-1B   /   Same TRAIN images   /   No validation views, known poses or depth inputs",
            ha="center", fontsize=8, color=INK)
    save(fig, "01_pipeline")


def raw_pair():
    f = W / "vggt_low.npz"
    assert sha(f) == read(R / "vggt_low.json")["files"][f.name]
    out = dict(np.load(f))
    old = {key: dict(np.load(D / (key + ".npz"))) for key in ("vision", "cloud", "scene")}
    s, v = old["scene"], old["vision"]
    np.testing.assert_array_equal(s["ids"], out["ids"])
    np.testing.assert_array_equal(train_ids(), out["ids"])
    np.testing.assert_array_equal(s["rgb"], out["rgb"])
    old_d = v["depth"].reshape(out["depth"].shape)
    models = {}
    for key in ("A", "B"):
        depth = old_d * np.repeat(old["cloud"][key + "_factors"], v["depth"].shape[1])[:, None, None]
        models[key + "0"] = dict(c2w=s[key + "0"], K=s["K"], depth=depth, rgb=s["rgb"])
    return out, models, v["names"]


def lift(z):
    h, w = z["depth"].shape[1:]
    y, x = np.mgrid[:h,:w]
    px = np.stack([x+.5,y+.5,np.ones_like(x)], axis=-1).reshape(-1,3)
    p = z["c2w"]
    return np.stack([px @ (pose[:3,:3] @ np.linalg.inv(k)).T * d.reshape(-1,1) + pose[:3,3]
                     for pose,k,d in zip(p,z["K"],z["depth"],strict=True)]).astype(np.float32)


def normalize(x):
    return x / np.linalg.norm(x)


def visual_gauge(model, reference):
    """Display only. Common optical frame and a deterministic, nonmetric depth convention."""
    p, q = model["c2w"], reference["c2w"]
    up = normalize((-q[:,:3,1]).mean(0))
    right = normalize(np.cross(q[0,:3,2], up))
    forward = np.cross(up, right)
    # The display uses [right, up, back], a proper right-handed basis.
    view = np.stack([right, up, -forward]) @ q[0,:3,:3]
    r = view @ p[0,:3,:3].T
    scale = 2 / np.median(model["depth"])
    return Similarity(scale, r, -scale * r @ p[0,:3,3])


def project(points, rgb, center, width, direction, up, size=718):
    """Orthographic point renderer. A two-pixel footprint and frontmost z-buffer, no mesh or inpainting."""
    view = normalize(np.array(direction, float))
    right = normalize(np.cross(up, view))
    vertical = np.cross(view, right)
    M = np.stack([right, -vertical, view]).astype('f')
    q = (np.asarray(points,dtype='f') - center.astype('f')) @ M.T
    pix = np.floor(q[:,:2] * (size/width) + size/2).astype(np.int32)
    inside = (pix.min(axis=1) >= 0) & (pix.max(axis=1) < size-1)
    xy = pix[inside]
    z = q[inside,2]
    colors = rgb[inside]
    idx = xy[:,0] + size * xy[:,1]
    canvas = np.full((size*size,3), [244,246,247], dtype=np.uint8)
    buf = np.full(size*size,-np.inf,dtype=np.float32)
    for o in (0,1,size,size+1):
        np.maximum.at(buf,idx+o,z)
    for o in (0,1,size,size+1):
        mask = z == buf[idx+o]
        canvas[idx[mask]+o] = colors[mask]
    return canvas.reshape(size,size,3), float(inside.mean())


VIEWS = [("Top", [0,1,0],[0,0,-1]), ("Side", [0,0,1],[0,1,0]),
         ("Oblique", [.90,.72,.63],[0,1,0])]


def gallery(name, clouds, center, width, title, subtitle, report, cut=False):
    fig, axes = plt.subplots(len(clouds), len(VIEWS), figsize=(7.2,2.32*len(clouds)+.65),
                             squeeze=False)
    fig.subplots_adjust(top=1-.52/fig.get_figheight(),bottom=.018, left=.051, right=.998, wspace=.024,hspace=.03)
    fig.text(.05,1-.014/fig.get_figheight(),title,va="top",weight="bold",fontsize=10.75)
    fig.text(.05,1-.229/fig.get_figheight(),subtitle,va="top",fontsize=7.8)
    report[name] = {}
    for i, (label, (cloud, rgb)) in enumerate(clouds.items()):
        if cut:
            keep = cloud[:,1] <= center[1]+.45
            cloud, rgb = cloud[keep], rgb[keep]
        report[name][label] = dict(points=len(cloud))
        for j,(kind,eye,up) in enumerate(VIEWS):
            img, inside = project(cloud, rgb, center, width, eye, up)
            report[name][label][kind+"_in_frame"] = inside
            ax = axes[i,j]
            ax.imshow(img)
            ax.set(xticks=[],yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if i == 0:
                ax.set_title(kind, pad=3)
            if j == 0:
                ax.set_ylabel(label, fontsize=8.7, weight="bold")
            if j == len(VIEWS)-1 and i == len(clouds)-1:
                x = 0.90 * img.shape[1]; y = 0.93 * img.shape[0]
                ax.plot([x-img.shape[1]/width,x],[y,y],lw=1.55,color=INK)
                ax.text(x-img.shape[1]/width/2,y-10,"1 unit",fontsize=7,ha="center",va="bottom",color=INK,
                        bbox=dict(fc="white",ec="none",alpha=.8,pad=1))
    save(fig, name)


def confidence_figure(out, report):
    conf = [out[k].ravel() for k in ("depth_conf","world_points_conf")]
    fig, axes = plt.subplots(1,2,figsize=(7.2,2.25),layout="constrained")
    for x, ax, name, color in zip(conf,axes,["Depth head","Point head"],[BLUE,GREEN]):
        q = np.percentile(x,[0,10,25,50,75,90,100])
        residual = x.astype(float) - 1
        floor = float(np.mean(residual==0))
        bounds = np.r_[0., np.logspace(-7,0,8)]
        counts, _ = np.histogram(residual,bins=bounds)
        assert counts.sum() == len(x) and counts[0] == np.sum(residual==0)
        frac = counts*100/len(x)
        ax.bar(np.arange(len(counts)),frac,color=[AMBER]+[color]*(len(counts)-1),width=.78)
        ax.set_yscale("log")
        ax.set_ylim(1e-5,250)
        ax.set(title=name,xlabel="Score above 1  (decade lower bound)",ylabel="Pixels (%)")
        ax.set_xticks(np.arange(len(counts)), ["0"] + [f"$10^{{{i}}}$" for i in range(-7,0)],fontsize=7.2)
        ax.grid(axis="y",lw=.35,alpha=.35)
        ax.set_axisbelow(True)
        ax.text(.98,.96,f"At floor  {floor:.4%}\nMedian excess  {q[3]-1:.2g}",
                transform=ax.transAxes,va="top",ha="right",fontsize=7.6,
                bbox=dict(fc="white",alpha=.94,ec="none"))
        report[name] = dict(percentiles=[0,10,25,50,75,90,100], values=q.tolist(),fraction_at_floor=floor)
    save(fig,"07_confidence")


def depth_panel(out, names):
    by_track = np.array_split(np.arange(len(out["ids"])),len(names))
    fig = plt.figure(figsize=(7.2,6.2))
    gs = fig.add_gridspec(7, 7, width_ratios=[1,1,1,.42,1,1,1],wspace=.035,hspace=.055,
                          left=.053,right=.995,bottom=.112,top=.88)
    fig.text(.052,.985,"Joint inference across 210 TRAIN views",weight="bold",fontsize=11,va="top")
    fig.text(.052,.944,"Middle frame of each path   /   Shared 1st–99th percentile limits   /   Depth in VGGT units",
             fontsize=8,va="top")
    log_conf = np.log10(out["depth_conf"].astype(float)-1+1e-7)
    limits = np.percentile(out["depth"],[1,99]),np.percentile(log_conf,[1,99])
    for i,(name,idx) in enumerate(zip(names,by_track,strict=True)):
        j = idx[len(idx)//2]
        r, c = i%7, i//7*4
        for k,label in enumerate(["RGB","Depth","Confidence"]):
            ax = fig.add_subplot(gs[r,c+k])
            ax.set(xticks=[],yticks=[])
            for s in ax.spines.values():
                s.set_visible(False)
            if k == 0:
                ax.imshow(out["rgb"][j])
                ax.set_ylabel("T"+name[-3:], fontsize=7.8, labelpad=3)
            elif k==1:
                hd = ax.imshow(out["depth"][j],cmap="magma_r",vmin=limits[0][0],vmax=limits[0][1])
            else:
                hc = ax.imshow(log_conf[j],cmap="viridis",vmin=limits[1][0],vmax=limits[1][1])
            if r == 0:
                ax.set_title(label,pad=2)
    for obj, x, name in ((hd,.065,"Optical-axis depth"),(hc,.563,r"$\log_{10}$(confidence − 1 + $10^{-7}$)")):
        cb = fig.colorbar(obj, cax=fig.add_axes([x,.065,.408,.016]),orientation="horizontal")
        cb.set_label(name,labelpad=1)
        cb.ax.tick_params(labelsize=7,pad=1)
    save(fig,"07_depth")


def disagreement(out, lift_xyz):
    """Compare independent VGGT outputs in their original gauge. No alignment or GT."""
    rho = np.linalg.norm(out["world_points"].reshape(lift_xyz.shape)-lift_xyz,axis=2) / out["depth"].reshape(len(lift_xyz),-1)
    out_stats = {}
    for key in ["depth_conf", "world_points_conf"]:
        conf = out[key].reshape(rho.shape)
        q = np.percentile(conf,[25,75])
        out_stats[key] = {label:np.percentile(values,[50,90]).tolist() for label,values in
                          [("all",rho),("below_q25_inclusive",rho[conf<=q[0]]),("above_q75_inclusive",rho[conf>=q[1]])]}
    return out_stats


def camera_plot(cameras, names, title, subtitle, name, extent, units):
    track_colors = plt.cm.turbo(np.linspace(.05,.93,len(names)))
    fig, axes = plt.subplots(1,len(cameras),figsize=(7.2, 7.2/len(cameras)+.65))
    fig.subplots_adjust(left=.07,right=.992,top=.77,bottom=.18,wspace=.11)
    fig.text(.065,.985,title,va="top",weight="bold",fontsize=10.5)
    fig.text(.065,.904,subtitle,va="top",fontsize=7.6)
    for i, (ax, (label,p)) in enumerate(zip(axes,cameras.items())):
        centers = p[:,:3,3]
        for c, inds in zip(track_colors, np.array_split(np.arange(len(p)),len(names))):
            x,z = centers[inds,0],-centers[inds,2]
            ax.plot(x,z,lw=.9,color=c)
            ax.scatter(x,z,s=2.5,color=c,lw=0)
            ax.scatter(x[0],z[0],s=12,facecolor="white",edgecolor=c,lw=.95,zorder=3)
        ax.set_aspect("equal")
        ax.set(xlim=extent[0],ylim=extent[1],xlabel="X ("+units+")")
        ax.set_title(label,pad=3)
        if i == 0:
            ax.set_ylabel("−Z ("+units+")")
        else:
            ax.set_yticklabels([])
        ax.tick_params(pad=1.5, length=2, labelsize=7.2)
        ax.grid(lw=.4,alpha=.35)
    save(fig, name)


def direct():
    diagram()
    out, models, names = raw_pair()
    models["E2"] = out
    rgb = out["rgb"].reshape(-1,3)
    conf = out["depth_conf"].ravel()
    q = np.percentile(conf,[25,75])
    report = dict(cloud_source="All prediction pixels resampled at 160x120. No Gaussian training or GT.",
                  units="Each scene centered at first camera with its median TRAIN depth scaled to 2; "
                        "shared display up from negative mean global camera y axis.",
                  view="Orthographic, nearest visible pixel z-buffer. Oblique and side share the same units.")
    cameras = {}
    depths = {}
    for name, model in models.items():
        s = visual_gauge(model, out)
        cameras[name] = s.poses(model["c2w"])
        xyz = lift(model)
        if name == "E2":
            report["head_discrepancy_over_depth_p50_p90"] = disagreement(out,xyz)
        depths[name] = s.points(xyz.reshape(-1,3)).astype("f")
        report["gauge_" + name] = s.as_dict()
    head = s.points(out["world_points"].reshape(-1,3)).astype("f")
    camera_pts = np.vstack([p[:,:3,3] for p in cameras.values()])
    center = np.median(cameras["E2"][:,:3,3],axis=0)
    center[2] = -.5
    width = 10.0
    report.update(center=center.tolist(),width=width, cut_height=float(center[1]+.45))
    ext = np.stack([camera_pts[:,0],-camera_pts[:,2]],axis=-1)
    mid = (ext.min(0)+ext.max(0))*.5
    radius = np.ptp(ext,axis=0).max()*.55
    camera_plot(cameras, names, "TRAIN trajectories in first-camera coordinates",
                "Each path has one color; circles mark path starts. Median predicted depth = 2 for each scene.",
                "05_paths", np.stack([mid-radius,mid+radius],1), "units")
    common = "Identical orthographic views   /   One scene unit = half the median predicted depth"
    gallery("02_paths", {"A0   Visual scales":(depths["A0"],rgb),"B0   Radius scales":(depths["B0"],rgb)},
            center,width,"Depth backprojection after independent path inference",common,report)
    gallery("03_global", {"Point head":(head,rgb),"Depth + K":(depths["E2"],rgb)},
            center,width,"Joint inference without 3DGS",common,report)
    gallery("03_cutaway",{name:(p,rgb) for name,p in depths.items()},
            center,width,"Depth clouds with ceilings removed",
            "All methods use the same cut at 0.45 units above the median E2 camera height.",report,cut=True)
    x = depths["E2"]
    gallery("07_thresholds",{"Bottom threshold":(x[conf<=q[0]],rgb[conf<=q[0]]),
                             "Top threshold":(x[conf>=q[1]],rgb[conf>=q[1]])},
            center,width,"Depth confidence and reconstructed surfaces",
            f"All ties retained   /   Score = {q[0]:.0f} ({np.mean(conf<=q[0]):.1%}) versus ≥ {q[1]:.7f} ({np.mean(conf>=q[1]):.1%})",report)
    depth_panel(out,names)
    confidence_figure(out, report)
    write(R / "vggt_direct.json",report)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    direct()
