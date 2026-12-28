"""Offline-only depth diagnostics. The quantities here never feed camera or reconstruction optimisation."""
import csv
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .paths import D, DR, W, R, read, sha, write, split, train_ids
from .sim3 import fit
from .vggt_compare import reference
from .vggt_views import save, GREEN, BLUE, AMBER, INK, raw_pair


def table(path, rows):
    with (R / path).open("w", newline="") as f:
        csvfile = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        csvfile.writeheader()
        csvfile.writerows(rows)


def rays(k, h, w, offset):
    y, x = np.mgrid[:h,:w]
    return (np.stack([x + offset, y + offset, np.ones_like(x)], axis=-1)
            @ np.linalg.inv(k).T).astype(np.float32)


def depth_convention(cams, depth, k, tracks):
    """Check which interpretation minimizes adjacent-view discrepancy, without pose fitting."""
    ray = rays(k, *depth.shape[1:], .5)
    selected = np.flatnonzero(tracks[:-1] == tracks[1:])
    rel = np.linalg.inv(cams[selected+1]) @ cams[selected]
    report = {}
    for key, z in [("optical_z",depth),("range",depth / np.linalg.norm(ray,axis=-1))]:
        errors = []
        for i, t in zip(selected, rel):
            xyz = ray * z[i, ..., None]
            pred = xyz @ t[:3,:3].T + t[:3,3]
            screen = pred @ k.T
            pixels = (screen[...,:2] / np.maximum(screen[...,2:],1e-7) - .5).astype("f")
            obs = cv2.remap(z[i+1],pixels,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=-1)
            valid = (obs > 0) & (pred[...,2] > 0) & (z[i] > 0)
            errors.append(np.abs(pred[...,2][valid]-obs[valid]))
        err = np.concatenate(errors)
        report[key] = dict(pairs=len(selected), count=err.size, median_m=float(np.median(err)),
                           p90_m=float(np.quantile(err,.9)))
    assert report["optical_z"]["median_m"] < report["range"]["median_m"]
    return report


def stats(values):
    p50, p90 = np.percentile(values,[50,90])
    return dict(median=float(p50),p90=float(p90),mean=float(np.mean(values,dtype=float)))


def head_checks(method, files, ids):
    """No GT. Decode raw predictions at 518×392 with the VGGT integer pixel grid."""
    errs, proj, behind, floors, frame_ids, frames = [], [], 0, [0,0], [], []
    for path, checksum, paths_ids in files:
        if sha(path) != checksum:
            raise ValueError(f"wrong VGGT cache {path}")
        with np.load(path) as pred:
            ix = pred["ids"] if "ids" in pred else paths_ids
            if "depth_conf" in pred:
                floors[0] += int(np.sum(pred["depth_conf"]==1))
                floors[1] += int(np.sum(pred["world_points_conf"]==1))
            w2c, K = pred["w2c"],pred["K"]
            z, world = pred["depth"][...,0],pred["world_points"]
            assert z.shape == (len(ix),392,518)
            y, x = np.mgrid[:392,:518]
            for index,rt,k,d,pts in zip(ix,w2c,K,z,world,strict=True):
                # Both heads use native units in each individual forward. No GT
                # pose, scale or trajectory registration is needed for this test.
                cam = pts @ rt[:,:3].T + rt[:,3]
                delta = np.linalg.norm(cam - rays(k,392,518,0) * d[...,None], axis=2) / d
                uvw = cam @ k.T
                valid = uvw[...,2] > 0
                xy = uvw[valid,:2] / uvw[valid,2:]
                residual = np.hypot((xy[:,0]-x[valid]) * 160/518, (xy[:,1]-y[valid]) * 120/392)
                assert np.isfinite(delta).all() and np.isfinite(residual).all()
                errs.append(delta.ravel())
                proj.append(residual.astype("f"))
                behind += int(np.sum(~valid))
                frame_ids.append(int(index))
                frames.append(dict(method=method,id=int(index),points=delta.size,positive=int(valid.sum()),
                                   dist_over_z_median=float(np.median(delta)),px_160_median=float(np.median(residual))))
    np.testing.assert_array_equal(frame_ids,ids)
    err = np.concatenate(errs)
    projected = np.concatenate(proj)
    assert err.size == len(ids)*518*392 and projected.size+behind == err.size
    return dict(points=err.size,nonpositive_z=behind,point_distance_over_depth=stats(err),
                projected_residual_160px=stats(projected),
                confidence_floor_fraction=None if method=="paths" else
                    dict(depth=floors[0]/err.size,world_points=floors[1]/err.size)), frames


def head_diagnosis():
    ids = train_ids()
    old = read(DR / "input_manifest.json")["train"]
    parts = {"paths":[(Path(rec["cache"]), rec["sha256"], rec["frame_ids"]) for _,rec in sorted(old.items())]}
    for method, level in (("E2","low"),("E5a","high")):
        manifest = read(R / f"vggt_{level}.json")
        parts[method]=[(W / name,digest,None) for name,digest in sorted(manifest["files"].items())
                       if name.startswith(f"vggt_{level}_raw/part_")]
    info, rows = {}, []
    for method, files in parts.items():
        info[method], f = head_checks(method,files,ids)
        print("head", method, info[method], flush=True)
        rows.extend(f)
    write(R / "vggt_depth_head.json",info)
    table("vggt_depth_head_frames.csv",rows)
    return info


def depth_metrics(truth, est):
    diff = est - truth
    return dict(pixels=len(diff),abs_rel=float(np.mean(np.abs(diff)/truth)),
                rmse_m=float(np.sqrt(np.mean(diff**2))),mae_m=float(np.mean(np.abs(diff))),
                median_ratio=float(np.median(est/truth)),
                delta_1=float(np.mean(np.maximum(est/truth,truth/est)<1.25)))


def scene_diagnosis():
    low, models, _ = raw_pair()
    models["E2"] = low
    summary = read(R / "vggt_high.json")
    assert sha(W / "vggt_high160.npz")==summary["files"]["vggt_high160.npz"]
    with np.load(W / "vggt_high160.npz") as z:
        np.testing.assert_array_equal(z["ids"],low["ids"])
        models["E5a"] = dict(c2w=z["c2w"],depth=z["depth"])
    K, cams, frames = reference()
    tracks = np.array([f["trajectory_id"] for f in frames])
    ids = train_ids()
    source = Path(split()["root"])
    truth = []
    for f in frames:
        path = source/f["depth"]
        if sha(path) != f["depth_sha256"]:
            raise ValueError(path)
        truth.append(np.load(path))
    truth = np.stack(truth).astype(float)
    valid = np.isfinite(truth) & (truth > 0)
    assert valid.any(axis=(1,2)).all()
    meta = dict(grid="160x120",frames=len(ids),pixels=int(valid.sum()),
                excluded_nonpositive_or_nonfinite_reference=int((~valid).sum()),split="TRAIN",
                diagnostic="After freezing, optical z, positive reference pixels only. All estimates evaluated.",
                z_reference_check=depth_convention(cams,truth.astype("f"),K,tracks))
    print(meta,flush=True)
    unique = np.unique(tracks)
    with np.load(D / "vision.npz") as v:
        np.testing.assert_array_equal(ids, v["ids"].ravel())
        models["paths"] = dict(depth=v["depth"].reshape(truth.shape))
    framewise, summary_rows, by_track = [], [], []
    for method, model in models.items():
        z = model["depth"].astype(float)
        assert np.all(np.isfinite(z) & (z>0))
        scales = {"TRAIN_depth_single":np.full(len(ids),np.median(truth[valid]/z[valid]))}
        if method=="paths":
            # This separate depth-shape diagnostic does not estimate, transform or score any camera.
            per_path = np.empty(len(ids))
            for t in unique:
                idx = tracks==t
                selected = idx[:,None,None] & valid
                per_path[idx] = np.median(truth[selected]/z[selected])
            scales["TRAIN_depth_per_path_only"] = per_path
        else:
            transform = fit(model["c2w"][:,:3,3], cams[:,:3,3])
            scales["TRAIN_centres_P2"] = np.full(len(ids),transform.scale)
        for label, factors in scales.items():
            target = z * factors[:,None,None]
            row = dict(method=method,diagnostic=label,scales=len(np.unique(factors)),
                       scale_min=float(factors.min()),scale_max=float(factors.max()),
                       **depth_metrics(truth[valid], target[valid]))
            summary_rows.append(row)
            print(row,flush=True)
            for t in unique:
                select = (tracks == t)[:,None,None] & valid
                by_track.append(dict(method=method,diagnostic=label,track=t,scale=factors[tracks==t][0],
                                     **depth_metrics(truth[select],target[select])))
            for j,i in enumerate(ids):
                framewise.append(dict(method=method,diagnostic=label,track=tracks[j],id=int(i),scale=factors[j],
                                      **depth_metrics(truth[j,valid[j]],target[j,valid[j]])))
    write(R / "vggt_depth_protocol.json",meta)
    table("vggt_depth_scores.csv",summary_rows)
    table("vggt_depth_frames.csv",framewise)
    table("vggt_depth_tracks.csv",by_track)
    return summary_rows


def chart(summary, heads):
    labels = ["A0","B0","E2","E5a"]
    fig,axes=plt.subplots(1,2,figsize=(7.2,2.5))
    fig.subplots_adjust(left=.085,right=.983,top=.76,bottom=.16,wspace=.31)
    fig.text(.06,.985,"Depth and point-map diagnostics",weight="bold",fontsize=11,va="top")
    fig.text(.06,.875,"Left: one scale per scene, fitted on TRAIN. Right: consistency of raw VGGT heads without GT.",
             fontsize=7.8,va="top")
    ax=axes[0]
    x=np.arange(len(labels))
    lookup={(r["method"],r["diagnostic"]):r["abs_rel"]*100 for r in summary}
    for j,(key,color,name) in enumerate([("TRAIN_centres_P2",BLUE,"Camera centres"),("TRAIN_depth_single",GREEN,"Depth ratios")]):
        values = [lookup[label,key] for label in labels]
        ax.bar(x+(j-.5)*.36,values,.36,color=color,label=name)
    ax.set_xticks(x,labels)
    ax.set_ylabel("Depth AbsRel (%)")
    ax.set_ylim(0,1.38*max(lookup[l,k] for l in labels for k in ("TRAIN_centres_P2","TRAIN_depth_single")))
    ax.legend(loc="upper right",ncol=2,fontsize=7,frameon=False,columnspacing=.85,handlelength=1.2)
    ax=axes[1]
    for j,(stat,color,name) in enumerate([("median",BLUE,"Median"),("p90",AMBER,"90th percentile")]):
        values=[heads[m]["point_distance_over_depth"][stat]*100 for m in ("paths","E2","E5a")]
        ax.bar(x[:3]+(j-.5)*.36,values,.36,color=color,label=name)
    ax.set_xticks(x[:3],["Per-path","E2","E5a"])
    ax.set_ylabel("3D discrepancy / depth (%)")
    ax.set_ylim(0,1.35*max(heads[m]["point_distance_over_depth"]["p90"]*100 for m in heads))
    ax.legend(loc="upper right",ncol=2,fontsize=7,frameon=False,columnspacing=.85,handlelength=1.2)
    for ax in axes:
        ax.grid(axis="y",lw=.4,alpha=.35)
        ax.set_axisbelow(True)
    save(fig,"depth_diagnosis")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    if not all((R / f"{method}-F_fit.json").exists() for method in ("E2","E5a")):
        raise RuntimeError("Only after freezing the reconstruction baselines")
    chart(scene_diagnosis(),head_diagnosis())
