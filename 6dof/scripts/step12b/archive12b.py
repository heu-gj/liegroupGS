"""Summarize Step12B cells and render the requested paired figures."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.stats import spearmanr

from campaign import ROOT, CELLS, FIGURES, METHODS, MODES, OUTPUTS, PREVIOUS, RESULTS, read, write_json, sha

POSE = ("translation_rmse_m", "rotation_geodesic_rmse_deg", "translation_mae_m", "rotation_geodesic_mae_deg")
RENDER = ("PSNR", "SSIM", "LPIPS")
RGB = tuple("estimated_camera_"+k for k in RENDER)
KEYS = (*POSE,*RGB)
COLORS = dict(G1="#657485",D0="#BC7845",D1="#197986")
CONTRASTS = (("D1","D0"),("D1","G1"),("D0","G1"))


def table(name, rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    path=RESULTS/f"{name}.csv"
    temp=path.with_suffix(".tmp")
    with temp.open("w",newline="") as file:
        writer=csv.DictWriter(file,fields,lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def csv_rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def progress():
    rows=[]
    for scene,seed in CELLS:
        p=RESULTS/"cells"/scene/f"seed{seed}"
        done=p/"completion.json"
        methods=list(read(done)["groups"]) if done.is_file() else [m for m in METHODS if (p/m/"prior_active.json").is_file()]
        rows.append(dict(scene=scene,seed=seed,status="COMPLETE" if done.is_file() else "RUNNING" if p.exists() else "PENDING",
                    methods=",".join(methods)))
    return rows


def collect(cells):
    assets,calibration,training,poses,render,modes,receipts={ },[],[],[],[],[],[]
    for scene,seed in cells:
        part=Path(scene)/f"seed{seed}"
        path=RESULTS/"cells"/part
        local=OUTPUTS/"formal"/part
        complete=read(path/"completion.json")
        audit=read(path/"assets.json")
        cal=read(path/"calibration.json")
        coeff=cal["lambda_geo"]
        assets[f"{scene}/seed{seed}"]=audit
        if cal["validation_used"] or cal["initialization"]!=audit["initialization"]:
            raise ValueError("Invalid TRAIN calibration provenance")
        prefix=dict(scene=scene,seed=seed)
        photo=cal["photo_median_l2"]
        for term,w,norm in [("SE3",coeff,cal["geo"]),
                            *((label,cal["latent"][label]["lambda_latent"],cal["latent"][label]) for label in ("D0","D1"))]:
            ratio=w*norm["l2"]/photo
            if term!="SE3" and not np.isclose(ratio,.1,atol=1e-8,rtol=0):
                raise ValueError("Learned gradient ratio differs")
            calibration.append(dict(**prefix,term=term,lambda_locked=w,weighted_over_photo=ratio,photo_median_l2=photo,
                photo_translation_median_l2=np.median([p["translation_l2"] for p in cal["photo_pose_gradient"]]),
                photo_rotation_median_l2=np.median([p["rotation_l2"] for p in cal["photo_pose_gradient"]]),
                current_photo_camera_indices=" ".join(str(p["train_index"]) for p in cal["photo_pose_gradient"]),
                historical_photo_camera_indices=" ".join(map(str,cal["historical_photo_camera_indices"])),
                **{a:b for a,b in norm.items() if a!="lambda_latent"}))
        for method in METHODS:
            group=complete["groups"][method]
            p=path/method
            trained=group["training"]
            if trained["selected_step"]!=3000:
                raise ValueError("Final training step invalid")
            if method!="G1" or audit["G1"]["status"]!="REUSED":
                if sha(ROOT/trained["checkpoint"])!=trained["checkpoint_sha256"]:
                    raise ValueError("Training checkpoint hash mismatch")
            source="Step9 reused" if method=="G1" and audit["G1"]["status"]=="REUSED" else "Step12B fitted"
            records=[json.loads(line) for line in (p/"training.jsonl").read_text().splitlines()]
            assert records[0]["step"]==1 and records[-1]["step"]==3000
            training.extend(dict(**prefix,method=method,source=source,**r) for r in records)
            receipts.append(dict(**prefix,method=method,training_source=source,seconds=trained["seconds"], gpu=complete["gpu"],
                                 visible_index=complete["gpu_visible_index"] if source!="Step9 reused" else None,
                                 checkpoint_sha256=trained["checkpoint_sha256"]))
            for mode in MODES:
                checked=group["evaluations"][mode]
                receipt=p/checked["path"]
                pose_file=local/method/f"{mode}_estimated_cameras.pt"
                if sha(receipt)!=checked["evaluation_sha256"] or sha(pose_file)!=checked["pose_sha256"]:
                    raise ValueError("VAL archive hash differs")
                v=read(receipt)
                if v["val_steps"]!=300 or v["val_gt_used_in_loss"] or v["frozen_gaussian_sha256"] is None:
                    raise ValueError("VAL budget or access differs")
                if mode=="physical_only" or method=="G1":
                    assert v["latent_weight"] is None
                else:
                    assert v["latent_weight"]==cal["latent"][method]["lambda_latent"]
                fixed=audit["initialization"]
                if any(v[a]!=fixed[b] for a,b in (
                    ("val_initial_sha256","val_noisy_cameras"),("val_edge_sha256","val_edge_sha256"),("val_order_sha256","val_schedule"))):
                    raise ValueError("Paired VAL data differs")
                tag=dict(**prefix,method=method,mode=mode)
                score=v["pose_estimated"]
                poses.extend([dict(**tag,scope="ATE",track="ALL",offset=0,**score),
                              dict(**tag,scope="noisy_ATE",track="ALL",offset=0,**v["pose_initial"])])
                for track,scores in v["pose_by_trajectory"].items():
                    poses.append(dict(**tag,scope="ATE",track=track,offset=0,**scores["estimated"]))
                for row in v["rpe"]:
                    poses.append(dict(**tag,scope="RPE",**row))
                vals=dict(**tag,source=v["pose_source"],**score,val_seconds=v["seconds"])
                for row in v["rpe"]:
                    if row["track"]=="ALL":
                        vals.update({f"rpe{row['offset']}_{k}":row[k] for k in POSE})
                for screen in ("gt_camera","estimated_camera"):
                    meta=v["rendering"][screen]
                    assert meta["camera_mode"]==screen and len(meta["per_view"])==45
                    rgb=meta["mean"]
                    render.append(dict(**tag,camera=screen,**rgb))
                    vals.update({f"{screen}_{k}":rgb[k] for k in RENDER})
                modes.append(vals)
    return assets,calibration,training,poses,render,modes,receipts


def geometry(cells):
    known=set(cells)
    references=[]
    for s,k in cells:
        p=PREVIOUS/"cells"/s/f"seed{k}"/"evaluation.json"
        c=read(p)
        for row in c["predictions"]:
            if (row["scene"],row["seed"]) not in known or row["variant"]!="direct" or row["track"]!="ALL":
                continue
            m=row["method"]
            scales={v["split"]:v["rms"] for v in c["scales"] if v["method"]==m}
            ranks={v["split"]:v["effective_rank"] for v in c["ranks"] if v["method"]==m}
            jac={split:min(v["rank"] for v in c["jacobians"] if v["method"]==m and v["split"]==split)
                 for split in ("train","val")}
            references.append(dict(**row,**{f"{s}_latent_rms":scales[s] for s in scales},
                **{f"{s}_effective_rank":ranks[s] for s in ranks},**{f"{s}_jacobian_min_rank":jac[s] for s in jac}))
    return references


def comparison(rows):
    values={(r["scene"],r["seed"],r["mode"],r["method"]):r for r in rows}
    effects=[]
    for scene,seed in sorted({k[:2] for k in values}):
        for mode in MODES:
            for method,control in CONTRASTS:
                a,b=values[scene,seed,mode,method],values[scene,seed,mode,control]
                compare=[k for k in a if k in POSE or k.startswith(("rpe","estimated_camera_","gt_camera_"))]
                for key in compare:
                    sign=1 if key.endswith(("PSNR","SSIM")) else -1
                    effects.append(dict(scene=scene,seed=seed,mode=mode,method=method,control=control,metric=key,
                                        method_value=a[key],control_value=b[key],benefit=sign*(a[key]-b[key])))
    return effects


def aggregate(effects, field=None):
    keys=("mode","method","control","metric") if field is None else (field,"mode","method","control","metric")
    groups=defaultdict(list)
    for r in effects:
        groups[tuple(r[k] for k in keys)].append(r)
    out=[]
    for values,rows in groups.items():
        x=np.array([r["benefit"] for r in rows])
        out.append(dict(zip(keys,values),n=len(x),mean_benefit=float(x.mean()),median_benefit=float(np.median(x)),
                        mean_method_value=float(np.mean([r["method_value"] for r in rows])),
                        mean_control_value=float(np.mean([r["control_value"] for r in rows])),
                        min_benefit=float(x.min()),max_benefit=float(x.max()),
                        wins=int(sum(x>0)),losses=int(sum(x<0)),ties=int(sum(x==0))))
    return out


def support(cells,effects,geometry_refs):
    ix={(r["scene"],r["seed"],r["mode"],r["method"],r["control"],r["metric"]):r["benefit"] for r in effects}
    pred={(r["scene"],r["seed"],r["method"],r["k"]):r["raw_L2_rmse"] for r in geometry_refs}
    findings={}
    for method,control in CONTRASTS:
        pair={}
        for mode in MODES:
            v=np.array([[ix[s,seed,mode,method,control,key] for key in KEYS] for s,seed in cells])
            means=dict(zip(KEYS,v.mean(0).tolist()))
            win_pose=(v[:,:2]>0).all(1)
            win_render=(v[:,4:]>0).sum(1)>=2
            joint=int((win_pose&win_render).sum())
            correlations={}
            if (method,control)==("D1","D0") and len(cells)>2:
                geom=np.array([np.mean([100*(1-pred[s,k,method,h]/pred[s,k,control,h]) for h in (8,10)]) for s,k in cells])
                for col,key in enumerate(KEYS):
                    rho=spearmanr(geom,v[:,col]).statistic
                    correlations[key]=float(rho) if np.isfinite(rho) else None
            pair[mode]=dict(mean_favorable_change=means, n=len(cells), pose_joint_wins=int(win_pose.sum()),
                            rendering_majority_wins=int(win_render.sum()),joint_wins=joint,
                            stable=bool(joint>=5 and v[:,:2].mean(0).min()>0 and (v[:,4:].mean(0)>0).sum()>=2),
                            close=bool((abs(v[:,[0,1,4,5,6]].mean(0))<=np.array([.0001,.01,.05,.002,.002])).all()),
                            descriptive_spearman_vs_long_horizon_improvement=correlations)
        findings[f"{method}_vs_{control}"]=pair
    a,b=(findings["D1_vs_D0"][m] for m in MODES)
    case="A" if a["stable"] else "B" if b["stable"] else "C" if a["close"] and b["close"] else "D"
    return findings,case


def figures(available,modes,effects,training,refs):
    FIGURES.mkdir(parents=True,exist_ok=True)

    def save(fig,name):
        fig.savefig(FIGURES/f"{name}.png",dpi=165)
        plt.close(fig)

    ind={(r["scene"],r["seed"],r["mode"],r["method"]):r for r in modes}
    labels=[f"{s.replace('office_','O')}/{k}" for s,k in available]

    def grouped(fig,axes,cols):
        x=np.arange(len(available))
        for i,mode in enumerate(MODES):
            for j,(key,label) in enumerate(cols):
                ax=axes[i,j]
                for l,m in enumerate(METHODS):
                    v=[ind[s,k,mode,m][key]*(1000 if key=="translation_rmse_m" else 1) for s,k in available]
                    ax.bar(x+(l-1)*.25,v,width=.24,color=COLORS[m],label=m)
                ax.set(title=mode.replace("_"," "),ylabel=label,xticks=x,xticklabels=labels)
                ax.tick_params(axis="x",labelrotation=35)
        axes[0,0].legend(frameon=False,ncol=3,fontsize=8)

    fig,axes=plt.subplots(2,2,figsize=(10,6),layout="constrained")
    grouped(fig,axes,[(POSE[0],"Translation RMSE (mm)"),(POSE[1],"Rotation RMSE (°)")])
    save(fig,"pose_accuracy")
    fig,axes=plt.subplots(2,3,figsize=(12,6),layout="constrained")
    grouped(fig,axes,list(zip(RGB,("Estimated PSNR (dB)","Estimated SSIM","Estimated LPIPS"))))
    save(fig,"estimated_camera_rendering")

    fig,axes=plt.subplots(1,3,figsize=(10,3.6),layout="constrained")
    for j,(key,text) in enumerate(zip(("raw_L2_rmse","fixed_train_RMS_rmse","current_train_RMS_rmse"),
                                      ("Raw L2 RMSE","Historical RMS normalization","Current RMS normalization"))):
        for m in ("D0","D1"):
            vv=defaultdict(list)
            for r in refs:
                if r["method"]==m:
                    vv[r["k"]].append(r[key])
            xs=sorted(vv)
            axes[j].plot(xs,[np.mean(vv[x]) for x in xs],"o-",label=m,color=COLORS[m])
            axes[j].set(xlabel="VAL motion horizon",ylabel=text,xticks=xs)
    axes[0].legend(frameon=False)
    save(fig,"d0_d1_multistep_geometry")

    fig,axes=plt.subplots(1,3,figsize=(11,3.4),layout="constrained")
    for ax,key,y in zip(axes,("photometric_loss","translation_rmse_m","rotation_geodesic_rmse_deg"),
                       ("Photometric loss","TRAIN translation RMSE (mm)","TRAIN rotation RMSE (°)")):
        for m in METHODS:
            by=defaultdict(list)
            for r in training:
                if r["method"]==m:
                    by[r["step"]].append(r[key])
            xx=sorted(by)
            factor=1000 if key==POSE[0] else 1
            ax.plot(xx,[np.mean(by[x])*factor for x in xx],color=COLORS[m],label=m)
        ax.axvline(600,c="#999",lw=.8)
        ax.set(xlabel="3DGS iteration",ylabel=y)
    axes[0].legend(frameon=False)
    save(fig,"training_convergence")

    fig,axes=plt.subplots(1,3,figsize=(10.5,3.5),layout="constrained")
    for ax,key,label in zip(axes,(POSE[0],POSE[1],RGB[0]),("Translation RMSE (mm)","Rotation RMSE (°)","Estimated PSNR (dB)")):
        for j,m in enumerate(METHODS):
            factor=1000 if key==POSE[0] else 1
            v=[np.mean([ind[s,k,mode,m][key]*factor for s,k in available]) for mode in MODES]
            ax.plot([j-.10,j+.10],v,c=COLORS[m])
            ax.scatter(j-.10,v[0],color=COLORS[m],marker="o",label="Physical only" if j==0 else None)
            ax.scatter(j+.10,v[1],color=COLORS[m],marker="D",label="Prior active" if j==0 else None)
        ax.set(xticks=range(3),xticklabels=METHODS,ylabel=label)
    axes[0].legend(frameon=False,fontsize=8)
    save(fig,"physical_only_vs_prior_active")

    fig,axes=plt.subplots(2,3,figsize=(13,5.5),layout="constrained",sharey="col")
    for i,mode in enumerate(MODES):
        for j,(key,label) in enumerate(zip((POSE[0],POSE[1],RGB[0]),("Translation gain (mm)","Rotation gain (°)","PSNR gain (dB)"))):
            ax=axes[i,j]
            ix={(r["scene"],r["seed"]):r["benefit"] for r in effects if r["metric"]==key and r["mode"]==mode and
                r["method"]=="D1" and r["control"]=="D0"}
            v=[ix[s,k]*(1000 if key==POSE[0] else 1) for s,k in available]
            ax.bar(labels,v,color=[COLORS["D1"] if n>=0 else COLORS["D0"] for n in v],width=.66)
            ax.axhline(0,c="#666",lw=.6)
            ax.set(title=mode.replace("_"," "),ylabel=label)
            ax.tick_params(axis="x",labelrotation=35)
    fig.suptitle("D1 relative to D0 · positive favors D1")
    save(fig,"paired_gain_by_scene_and_seed")

    s,k=available[0]
    p=RESULTS/"cells"/s/f"seed{k}"
    fig,axes=plt.subplots(1,2,figsize=(9,4),layout="constrained")
    for ax,mode in zip(axes,MODES):
        for m in METHODS:
            tr=read(p/m/f"{mode}.json")["first_track"]
            if m=="G1":
                for name,c,ls in (("gt","#242529","-"),("noisy","#A5A5A9","--")):
                    v=np.array([a[name] for a in tr])
                    ax.plot(v[:,0],v[:,2],ls=ls,linewidth=1,color=c,label=name.upper())
            v=np.array([a["estimate"] for a in tr])
            ax.plot(v[:,0],v[:,2],linewidth=1,color=COLORS[m],label=m)
        ax.set(title=f"{s}/seed{k} · {mode}",xlabel="World X (m)",ylabel="World Z (m)",aspect="equal")
    axes[0].legend(frameon=False,ncol=2,fontsize=8)
    save(fig,"example_camera_trajectory")

    if k==401:
        fig,axes=plt.subplots(3,4,figsize=(10,5.65),layout="constrained")
        entries=[("physical_only","gt_camera"),("physical_only","estimated_camera"),("prior_active","estimated_camera")]
        for i,(mode,cam) in enumerate(entries):
            for j,m in enumerate(METHODS):
                pic=OUTPUTS/"formal"/s/f"seed{k}"/m/mode/cam/"022_target_render.png"
                with Image.open(pic) as im:
                    w,h=im.size
                    axes[i,j+1].imshow(im.crop((w//2,0,w,h)))
                    if not j: axes[i,0].imshow(im.crop((0,0,w//2,h)))
                if not i: axes[i,j+1].set_title(m)
            axes[i,0].set_ylabel(f"{mode.replace('_',' ')}\n{cam.replace('_',' ')}",fontsize=8)
        axes[0,0].set_title("VAL reference RGB")
        for ax in axes.flat:
            ax.set(xticks=[],yticks=[])
            ax.spines[:].set_visible(False)
        save(fig,"example_rendering")


def diagnosis(cells, assets, cal, assessment, case, refs, scene_stats):
    n=len(cells)
    complete=n==9
    n_reuse=sum(v["G1"]["status"]=="REUSED" for v in assets.values())
    lines=["# Step12B D1 DeepLie 下游 3DGS 验证","",
           f"完成 {n}/9 个场景–种子单元。G1 历史训练复用 {n_reuse}/{n} 个单元。"
           "D0、D1 从同一 Step9 初始 Gaussians、噪声相机、观测边和图像序列独立训练 3000 步。"
           "两种模型参数均冻结，位姿端保留梯度。冻结的模型权重以外，训练损失形式相同。","",
           "Physical-only VAL 使用统一的光度和物理优化器。Prior-active VAL 加入各组训练前标定的先验。"
           "G1 复用已核验的 Physical-only 位姿，并另外执行同目标的 300 步 Prior-active 对照。"
           "两种模式分别报告 GT 相机与估计相机渲染。",""]
    g=[r["weighted_over_photo"] for r in cal if r["term"]=="SE3"]
    lines.append(f"历史 λ_geo 保持不变。历史标定用另一套相机抽样；在实际固定 TRAIN 图像序列的前八个不同相机上，"
                 f"本轮测得的物理梯度比例范围为 {min(g):.2%}–{max(g):.2%}。D0/D1 的学习式权重分别重新标定到 10%。"
                 "按最终步取 checkpoint，VAL 仅用于评分。")
    lines.extend(["", "## 配对结果", "",
                  "正收益表示 D1 误差更低或渲染分数更好。表中是逐实验单元配对差的等权平均。", "",
                  "| 模式 | 对照 | 平移 RMSE 收益 (mm) | 旋转 RMSE 收益 (°) | 估计 PSNR 收益 (dB) | 估计 SSIM 收益 | 估计 LPIPS 收益 | 联合胜出 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for mode in MODES:
        for control in ("D0","G1"):
            row=assessment[f"D1_vs_{control}"][mode]
            v=row["mean_favorable_change"]
            lines.append(f"| {mode} | {control} | {v[POSE[0]]*1000:+.4f} | {v[POSE[1]]:+.5f} | "
                         f"{v[RGB[0]]:+.5f} | {v[RGB[1]]:+.6f} | {v[RGB[2]]:+.6f} | {row['joint_wins']}/{n} |")
    lines.extend(["","联合胜出要求平移和旋转 RMSE 均降低，且三个估计相机渲染指标中至少两个改善。"
                  "接近门槛为配对均值差在 0.1 mm、0.01°、0.05 dB、0.002 SSIM 和 0.002 LPIPS 内。九组共享三个场景，使用描述性比较。分场景和分种子统计见 CSV。","",
                  "## 表示能力与下游结果",""])
    ph, act = (assessment["D1_vs_D0"][m] for m in MODES)
    diff = {k:act["mean_favorable_change"][k]-ph["mean_favorable_change"][k] for k in KEYS}
    lines += [f"Prior-active 相对 Physical-only，D1 对 D0 的平均收益在平移、旋转和估计 PSNR 上分别变化 "
              f"{diff[POSE[0]]*1000:+.4f} mm、{diff[POSE[1]]:+.5f}°、{diff[RGB[0]]:+.5f} dB。"
              f"联合胜出由 {ph['joint_wins']}/{n} 变为 {act['joint_wins']}/{n}。",""]
    lines.extend(["| 场景 | 模式 | D1 对 D0 平移收益 (mm) | 旋转收益 (°) | PSNR 收益 (dB) |",
                  "|---|---|---:|---:|---:|"])
    indexed = {(r["scene"],r["mode"],r["metric"]):r["mean_benefit"]
               for r in scene_stats if r["method"]=="D1" and r["control"]=="D0"}
    for scene in sorted({s for s,_ in cells}):
        for mode in MODES:
            vals=[indexed[scene,mode,k] for k in (POSE[0],POSE[1],RGB[0])]
            lines.append(f"| {scene} | {mode} | {vals[0]*1000:+.4f} | {vals[1]:+.5f} | {vals[2]:+.5f} |")
    lines += [""]
    pred={(r["scene"],r["seed"],r["method"],r["k"]):r["raw_L2_rmse"] for r in refs}
    for h in (3,5,8,10):
        gains=[100*(1-pred[s,k,"D1",h]/pred[s,k,"D0",h]) for s,k in cells]
        lines.append(f"- k={h} 的 Step12A 原始 VAL 预测误差平均降低 {np.mean(gains):.2f}%。")
    lines.extend(["","预测收益与下游收益的 Spearman ρ 按评价模式记录于 decision.json，仅作描述。","",
                  "## 最终判断",""])
    if complete:
        verdict={"A":"D1 在 Physical-only VAL 的位姿和估计渲染取得稳定收益，可以继续作为论文下游方法候选。",
                 "B":"D1 的稳定优势出现在 Prior-active VAL。贡献应限定为验证位姿优化时直接施加的先验。",
                 "C":"D1 改善了 DeepLie 多步预测。两种下游模式的 D1 与 D0 总体接近，现有结果不足以主张下游收益。",
                 "D":"D1 改善了 DeepLie 多步预测。下游改善不稳定，保留 Step12A 的表示学习贡献。"}
        lines.append(f"**情况 {case}。** {verdict[case]}")
        lines.append("是否超过 G1 以同一联合标准分别判断。"
                     + " ".join(f"{m} {'通过' if assessment['D1_vs_G1'][m]['stable'] else '未通过'}。" for m in MODES))
        if case in ("C","D"):
            lines.append("D1 可作为表示学习结果保留。当前不将其定为主张改善 3DGS 的论文最终模型。")
    else:
        lines.append("阶段报告，正式判定待九组完成。")
    lines += ["", "原始模型和新增高斯 checkpoint 均保留在 A100。TEST 未访问。"
              "复现入口为 `6dof/scripts/step12b/campaign.py`，报告由 `archive12b.py` 汇总。", ""]
    (RESULTS/"diagnosis.md").write_text("\n".join(lines))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--through-scene",choices=("office_2","office_3","office_4"),required=True)
    args=p.parse_args()
    cells=[(s,k) for s,k in CELLS if s<=args.through_scene]
    if any(not (RESULTS/"cells"/s/f"seed{k}"/"completion.json").is_file() for s,k in cells):
        raise ValueError("Requested scene prefix is incomplete")
    assets,calibration,training,poses,render,modes,timing=collect(cells)
    refs=geometry(cells)
    effects=comparison(modes)
    stats,case=support(cells,effects,refs)
    for name,rows in dict(d0_d1_gradient_calibration=calibration,training_progress=progress(),training_metrics=training,
                          pose_metrics=poses,render_metrics=render,
                          physical_only_val=[r for r in modes if r["mode"]=="physical_only"],
                          prior_active_val=[r for r in modes if r["mode"]=="prior_active"],
                          multistep_geometry_reference=refs,paired_comparison=effects,scene_summary=aggregate(effects,"scene"),
                          seed_summary=aggregate(effects,"seed"),elapsed_by_method=timing).items():
        table(name,rows)
    write_json(RESULTS/"asset_hash_audit.json",assets)
    write_json(RESULTS/"decision.json",dict(status="COMPLETE" if len(cells)==9 else "IN_PROGRESS",case=case if len(cells)==9 else None,
               completed_cells=[dict(scene=s,seed=k) for s,k in cells], test_access=False, assessment=stats,
               G1_reused=sum(v["G1"]["status"]=="REUSED" for v in assets.values()),descriptive_only=True,automatic_followup=False))
    diagnosis(cells,assets,calibration,stats,case,refs,aggregate(effects,"scene"))
    figures(cells,modes,effects,training,refs)
    print(f"Archived {len(cells)} complete units",flush=True)


if __name__=="__main__":
    main()
