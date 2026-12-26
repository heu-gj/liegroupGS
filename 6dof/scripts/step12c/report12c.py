"""Aggregate only protocol-feasible Step12C cells and make research figures."""
import csv
import json
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from observations import RESULTS, FIGURES, OUTPUTS, HORIZONS, SCENES, METHODS, table, read, sha, write_json

T="translation_rmse_m"
R="rotation_geodesic_rmse_deg"
POSE=(T,R,"translation_mae_m","rotation_geodesic_mae_deg")
RENDER=("PSNR","SSIM","LPIPS")
COLORS=dict(P0="#64748A",P1="#AB773C",P2="#A75B53",P3="#127E85")
NAMES=dict(P0="Local SE3",P1="Long SE3",P2="D0 Long",P3="D1 Long")


def csv_rows(name):
    with (RESULTS/f"{name}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def collect(cells):
    result=defaultdict(list)
    assets={}
    for c in cells:
        s,k=c["scene"],c["seed"]
        prefix=dict(scene=s,seed=k)
        key=f"{s}/seed{k}"
        folder=OUTPUTS/"formal"/s/f"seed{k}"
        assets[key]=c["asset"]
        cal=c["calibration"]
        for m,entry in cal["methods"].items():
            factor=entry["weight"]
            fraction=entry["median_weighted"]/cal["photo_median"]
            if not np.isclose(fraction,.05,atol=1e-10,rtol=0):
                raise ValueError(f"Gradient budget differs for {key}/{m}")
            for row in entry["records"]:
                result["gradient_calibration"].append(dict(**prefix,method=m,weight=factor,
                    train_index=row["train_index"], frame_id=row["frame_id"], eligible_cameras=cal["eligible_cameras"],
                    ratio_of_medians=fraction,photo_median=cal["photo_median"], gradient_cosine=row["gradient_cosine"],
                    **{f"{term}_{axis}_norm":value for term in ("photo","unweighted","weighted") for axis,value in row[term].items()},
                    **{f"{name}_{j}":v for name in ("raw_gradient","photo_gradient","weighted_gradient") for j,v in enumerate(row[name])}))
        for method,m in c["methods"].items():
            p=folder/f"{method}_poses.pt"
            l=folder/f"{method}_optimization.jsonl"
            if sha(p)!=m["sha256"] or sha(l)!=m["log_sha256"]:
                raise ValueError("Pose or optimization log digest changed")
            rows=[json.loads(line) for line in l.read_text().splitlines()]
            assert len(rows)==m["updates"]==300 and m["frozen_gaussian"] and m["frozen_priors"]
            assert set(row["index"] for row in rows)==set(range(45))
            assert all(("long_loss" in row)==(method!="P0") for row in rows)
            result["optimization_metrics"].extend(dict(**prefix,method=method,seconds_total=m["elapsed"],**r) for r in rows)
        for name,r in (("pose_metrics",c["pose"]),("rpe_comparison",c["rpe"]),("rendering_metrics",c["render"]),
                       ("horizon_residual_comparison",c["horizon"])):
            result[name].extend(dict(**prefix,**row) for row in r)
    return assets,result


def comparisons(cells):
    records=[]
    for c in cells:
        prefix=dict(scene=c["scene"],seed=c["seed"])
        poses={r["method"]:r for r in c["pose"] if r["track"]=="ALL"}
        rpes={(r["method"],r["k"]):r for r in c["rpe"] if r["track"]=="ALL"}
        render={r["method"]:r for r in c["render"]}
        for method,control in [("P3","P2"),("P3","P1"),("P3","P0"),("P1","P0"),("P2","P0")]:
            for scope,k,a,b,metrics in (("pose",0,poses[method],poses[control],POSE),
                   *(("RPE",k,rpes[method,k],rpes[control,k],POSE) for k in (1,3,*HORIZONS)),
                    ("estimated_render",0,render[method],render[control],RENDER)):
                for metric in metrics:
                    x,y=a[metric],b[metric]
                    benefit=(x-y) if metric in ("PSNR","SSIM") else y-x
                    records.append(dict(**prefix,method=method,control=control,scope=scope,k=k,metric=metric,
                                        value=x,control_value=y,benefit=benefit,
                                        relative_benefit_percent=100*benefit/abs(y) if y else None))
    return records


def aggregate(rows, by_scene):
    group=defaultdict(list)
    keys=("method","control","scope","k","metric")
    if by_scene:
        keys=("scene",*keys)
    for r in rows:
        group[tuple(r[k] for k in keys)].append(r)
    result=[]
    for k,rr in group.items():
        v=np.array([r["benefit"] for r in rr])
        result.append(dict(zip(keys,k),n=len(rr),mean_benefit=float(v.mean()),median_benefit=float(np.median(v)),
                           wins=int((v>0).sum()),losses=int((v<0).sum()),ties=int((v==0).sum()),
                           mean_value=float(np.mean([r["value"] for r in rr])),
                           mean_control_value=float(np.mean([r["control_value"] for r in rr])),
                           mean_relative_benefit_percent=float(np.mean([r["relative_benefit_percent"] for r in rr]))))
    return result


def assess(cells, records):
    out={}
    for control in ("P2","P1","P0"):
        selected=[r for r in records if r["method"]=="P3" and r["control"]==control]
        by=defaultdict(dict)
        for r in selected:
            by[r["scene"],r["seed"]][r["scope"],r["k"],r["metric"]]=r["benefit"]
        pose_wins=sum(b["pose",0,T]>0 and b["pose",0,R]>0 for b in by.values())
        render_wins=sum(sum(b["estimated_render",0,k]>0 for k in RENDER)>=2 for b in by.values())
        scene=aggregate(selected,True)
        scene_means={(r["scene"],r["metric"]):r["mean_benefit"] for r in scene if r["scope"]=="pose"}
        improved=[s for s in sorted({c["scene"] for c in cells}) if scene_means[s,T]>0 and scene_means[s,R]>0]
        sys=[dict(k=r["k"],metric=r["metric"],mean_relative_benefit_percent=r["mean_relative_benefit_percent"],
                  worsened_cells=r["losses"]) for r in aggregate(selected,False) if r["scope"]=="RPE" and r["k"] in HORIZONS
                    and r["metric"] in (T,R) and r["mean_relative_benefit_percent"]<-3 and r["losses"]>len(cells)/2]
        out[control]=dict(pose_joint_wins=pose_wins,render_joint_wins=render_wins,improved_scenes=improved,
                          systematic_rpe_degradation=sys,partial_observed_thresholds_met=pose_wins>=5 and render_wins>=5 and
                           len(improved)>=2 and not sys,full_success= len(cells)==9 and pose_wins>=5 and render_wins>=5 and
                           len(improved)>=2 and not sys)
    return out


def plots(cells,a,records):
    FIGURES.mkdir(parents=True,exist_ok=True)

    def save(fig,name):
        fig.savefig(FIGURES/f"{name}.png",dpi=165)
        plt.close(fig)

    quality=csv_rows("long_baseline_gt_diagnostic")
    fig,axes=plt.subplots(2,3,figsize=(11,6),layout="constrained")
    for s,axs in zip(SCENES,axes.T):
        for ax,key,label in zip(axs,("translation_error_m","rotation_error_deg"),("Translation error (mm)","Rotation error (°)")):
            for k in HORIZONS:
                v=[float(r[key])*(1000 if key.endswith("_m") else 1) for r in quality if r["scene"]==s and int(r["k"])==k]
                if v:
                    ax.boxplot(v,positions=[k],widths=.6,showfliers=True,medianprops={"color":"#157681"})
                ax.text(k,.97,str(len(v)),ha="center",va="top",transform=ax.get_xaxis_transform(),fontsize=8)
            ax.set(title=s,xlabel="Horizon · counts above",ylabel=label,xticks=HORIZONS,xlim=(4,11))
    save(fig,"rgbd_long_edge_quality")

    cells_key=[(c["scene"],c["seed"]) for c in cells]
    names=[f"{s.replace('office_','O')}/{k}" for s,k in cells_key]
    x=np.arange(len(names))
    fig,axes=plt.subplots(1,2,figsize=(10,3.7),layout="constrained")
    idx={(r["scene"],r["seed"],r["method"]):r for r in a["pose_metrics"] if r["track"]=="ALL"}
    for ax,key,label in zip(axes,(T,R),("Translation RMSE (mm)","Rotation RMSE (°)")):
        for i,m in enumerate(METHODS):
            ax.bar(x+(i-1.5)*.19,[idx[s,k,m][key]*(1000 if key==T else 1) for s,k in cells_key],
                width=.18,label=NAMES[m],color=COLORS[m])
        ax.set(ylabel=label,xticks=x,xticklabels=names)
    axes[0].legend(frameon=False,ncol=2,fontsize=8)
    save(fig,"pose_accuracy")

    fig,axes=plt.subplots(1,2,figsize=(9,3.5),layout="constrained")
    for ax,key,label in zip(axes,(T,R),("RPE translation RMSE (mm)","RPE rotation RMSE (°)")):
        for m in ("Noisy",*METHODS):
            rows=[r for r in a["rpe_comparison"] if r["track"]=="ALL" and r["method"]==m]
            yy=[np.mean([r[key] for r in rows if r["k"]==k])*(1000 if key==T else 1) for k in (1,3,*HORIZONS)]
            ax.plot((1,3,*HORIZONS),yy,"o-",label=NAMES.get(m,m),color=COLORS.get(m,"#999999"))
        ax.set(xlabel="Evaluation horizon",ylabel=label,xticks=(1,3,*HORIZONS))
    axes[0].legend(frameon=False,fontsize=8)
    save(fig,"rpe_by_horizon")

    fig,axes=plt.subplots(1,2,figsize=(10,3.7),layout="constrained")
    for j,s in enumerate(sorted({c["scene"] for c in cells})):
        ax=axes[j]
        for m in ("P2","P3"):
            rows=[r for r in a["horizon_residual_comparison"] if r["scene"]==s and r["factor"]==m and r["edges"]
                  and r["method"] in ("Noisy",m)]
            groups=[(k,phase,[r["loss"] for r in rows if r["k"]==k and r["stage"]==phase])
                    for k in HORIZONS for phase in ("initial","optimized")]
            for k in HORIZONS:
                n,f=[rr for h,_,rr in groups if h==k]
                if n and f:
                    pos=k+(-.15 if m=="P2" else .15)
                    ax.plot([pos-.05,pos+.05],[np.mean(n),np.mean(f)],"o-",color=COLORS[m],
                            label=NAMES[m] if k==5 else None)
        ax.set(title=s,xlabel="Observed horizon · noisy to optimized",ylabel="Normalized latent squared residual",xticks=HORIZONS)
    axes[0].legend(frameon=False)
    save(fig,"latent_long_residual")

    fig,axes=plt.subplots(1,2,figsize=(9.5,3.5),layout="constrained")
    for j,s in enumerate(sorted({c["scene"] for c in cells})):
        ax=axes[j]
        for i,m in enumerate(METHODS[1:]):
            rows=[r for r in a["gradient_calibration"] if r["scene"]==s and r["method"]==m]
            ax.boxplot([r["gradient_cosine"] for r in rows],positions=[i],widths=.45)
        ax.axhline(0,c="grey",lw=.7)
        ax.set(title=s,ylabel="TRAIN long factor vs photo gradient cosine",xticks=range(3),xticklabels=METHODS[1:])
    save(fig,"long_factor_gradient_contribution")

    fig,axes=plt.subplots(2,3,figsize=(12,6),sharex=True,layout="constrained")
    for ax,(scope,key,label) in zip(axes.flat,[("pose",T,"Translation gain (mm)"),("pose",R,"Rotation gain (°)"),
                            ("estimated_render","PSNR","PSNR gain (dB)"),("RPE",T,"k=10 RPE translation gain (mm)"),
                            ("RPE",R,"k=10 RPE rotation gain (°)"),("estimated_render","LPIPS","LPIPS gain")]):
        for i,control in enumerate(("P0","P1","P2")):
            lookup={(r["scene"],r["seed"]):r["benefit"] for r in records if r["method"]=="P3" and r["control"]==control
                    and r["metric"]==key and r["scope"]==scope and r["k"]==(10 if scope=="RPE" else 0)}
            ax.bar(x+(i-1)*.21,[lookup[k]*(1000 if key==T else 1) for k in cells_key],
                   width=.20,label=control,color=COLORS[control])
        ax.axhline(0,c="grey",lw=.7)
        ax.set(ylabel=label,xticks=x,xticklabels=names)
    axes[0,0].legend(frameon=False,fontsize=8)
    fig.suptitle("D1 long factor gain · office_4 insufficient VAL trajectory coverage")
    save(fig,"paired_improvements")

    fig,axes=plt.subplots(1,3,figsize=(10.7,3.7),layout="constrained")
    idx={(r["scene"],r["seed"],r["method"]):r for r in a["rendering_metrics"]}
    for ax,key in zip(axes,RENDER):
        for i,m in enumerate(("Noisy",*METHODS,"GT")):
            v=[idx[s,k,m][key] for s,k in cells_key]
            ax.scatter(i+np.linspace(-.14,.14,len(v)),v,c=COLORS.get(m,"#444444"),s=13)
            ax.plot([i-.2,i+.2],[np.mean(v)]*2,c=COLORS.get(m,"#444444"))
        ax.set(ylabel=key,xticks=range(6),xticklabels=("Noisy",*METHODS,"GT"))
    save(fig,"estimated_camera_rendering")

    first=cells[0]
    root=OUTPUTS/"formal"/first["scene"]/f"seed{first['seed']}"
    fig,axes=plt.subplots(1,6,figsize=(12,2.4),layout="constrained")
    for ax,m in zip(axes,("GT","Noisy",*METHODS)):
        path=root/f"{m}_examples"/"022_target_render.png"
        with Image.open(path) as im:
            w,h=im.size
            ax.imshow(im.crop((w//2,0,w,h)))
        ax.set_title(m)
        ax.set_axis_off()
    fig.suptitle(f"{first['scene']}/seed{first['seed']} · same fixed G1 Gaussian and VAL frame")
    save(fig,"sample_rendering_comparison")


def diagnose(cells, lock, a, records, gates):
    overall=aggregate(records,False)
    look={(r["method"],r["control"],r["scope"],r["k"],r["metric"]):r for r in overall}
    text=["# Step12C 直接 RGB-D 长基线位姿优化","",
          f"完成 {len(cells)}/9 个场景–种子单元。覆盖两个通过预定观测门槛的场景，共 {4*len(cells)} 次正式位姿估计。"
          "四组共用历史 Step9 G1 高斯和同一 VAL 噪声、观测、采样顺序。"
          "仅 VAL 相机做右局部 Adam 优化，每组 300 步。","",
          "## 独立长距离观测","",
          "| 场景 | TRAIN k=5/8/10 边数 | VAL k=5/8/10 边数 | VAL 轨迹覆盖 | 结论 |","|---|---:|---:|---:|---|"]
    for s in SCENES:
        r=lock["screen"][s]
        counts=[" / ".join(str(r[split]["by_horizon"][str(k)]["accepted"]) for k in HORIZONS) for split in ("train","val")]
        text.append(f"| {s} | {counts[0]} | {counts[1]} | {r['val']['covered_tracks']}/3 | {'执行' if r['feasible'] else '跳过'} |")
    text+=["","实际执行的 VAL 图中，office_2 只有 k=5 直接长边，office_3 新增 4 条 k=8。两场景均无通过筛选的直接 k=10 边。"
           "k=10 RPE 仍用真实第十帧间隔评价，能够度量长距离误差，不能检验 k=10 直接观测的作用。"
           "未放宽 PnP 阈值；不拼接局部边作为观测。","",
           "| 场景 | k | 条数 | 平移误差中位 / P90 (mm) | 旋转误差中位 / P90 (°) | 内点中位 | 重投影中位 (px) |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    quality=csv_rows("long_baseline_gt_diagnostic")
    for s in SCENES:
        for k in HORIZONS:
            rr=[r for r in quality if r["scene"]==s and int(r["k"])==k]
            if rr:
                t,r=(np.percentile([float(v[key])*factor for v in rr],[50,90]) for key,factor in
                       (("translation_error_m",1000),("rotation_error_deg",1)))
                inliers,pixel=(np.median([float(v[key]) for v in rr]) for key in ("inliers","reprojection_rmse_px"))
                text.append(f"| {s} | {k} | {len(rr)} | {t[0]:.1f} / {t[1]:.1f} | {r[0]:.2f} / {r[1]:.2f} | {inliers:g} | {pixel:.3f} |")
    text+=["","## 配对结果","",
           "正收益指 P3 误差下降或估计相机渲染改善。分场景与逐轨迹记录见 CSV。"
           "每种因子在 TRAIN 前八个有效相机上的加权梯度中位数均标定为光度的 5%。"
           "有效相机限定为至少与一条 TRAIN 长边相连。局部权重沿用历史锁定值。","",
           "| 对照 | 平移 RMSE 收益 (mm) | 旋转收益 (°) | PSNR (dB) | SSIM | LPIPS | 双位姿胜出 | 渲染至少两项胜出 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m in ("P2","P1","P0"):
        v=[look["P3",m,"pose",0,k]["mean_benefit"]*z for k,z in ((T,1000),(R,1))]
        v.extend(look["P3",m,"estimated_render",0,k]["mean_benefit"] for k in RENDER)
        row=gates[m]
        text.append(f"| {m} | "+" | ".join(f"{x:+.6f}" for x in v)+f" | {row['pose_joint_wins']}/{len(cells)} | "
                    f"{row['render_joint_wins']}/{len(cells)} |")
    text+=["","## 长时程指标与先验残差","",
           "下表的 RPE 使用真实相机轨迹的原始帧号跨度，包含没有直接观测边的相机。"
           "隐空间残差另外在固定的直接 RGB-D 边上评估，优化前后用同一观测。","",
           "| 对照 | k=5 平移/旋转收益 | k=8 平移/旋转收益 | k=10 平移/旋转收益 |",
           "|---|---:|---:|---:|"]
    for m in ("P2","P1","P0"):
        vs=[]
        for k in HORIZONS:
            t,r=(look["P3",m,"RPE",k,v]["mean_benefit"] for v in (T,R))
            vs.append(f"{t*1000:+.3f} mm / {r:+.4f}°")
        text.append(f"| {m} | "+" | ".join(vs)+" |")
    for k in (5,8):
        d=[r for r in a["horizon_residual_comparison"] if r["k"]==k and r["edges"]]
        vals=[]
        for m in ("P2","P3"):
            vals.extend(np.mean([r["loss"] for r in d if r["factor"]==m and r["method"]==tag]) for tag in ("Noisy",m))
        text.append(f"\nk={k} 的直接边归一化平方残差，D0 为 {vals[0]:.5f} → {vals[1]:.5f}，"
                    f"D1 为 {vals[2]:.5f} → {vals[3]:.5f}。终点各用自身方法估计。")
    text.extend(["","## 判断","",
                 "缺少 office_4 三个预注册单元，完整九组的成功标准无法确证。报告保留全部门槛内结果，并按原来的 5/9 和至少两个场景阈值记录表现。RPE 的系统性退化标记采用运行前锁定的规则，即平均误差上升超过 3% 且过半单元退化。"])
    if not any(r["partial_observed_thresholds_met"] for r in gates.values()):
        text.append("在可行单元内，P3 对各对照均未达到联合收益要求。"
                    "现有结果支持停止扩展当前的长距离 DeepLie 3DGS 优化方案。")
    else:
        text.append("至少一个对照满足已观测单元的部分标准。跨三场景结论仍待完整证据。")
    for m in ("P2","P1","P0"):
        row=gates[m]
        scenes=", ".join(row["improved_scenes"]) or "无"
        flagged=", ".join(f"k={e['k']} {e['metric']} {e['mean_relative_benefit_percent']:+.2f}%"
                          for e in row["systematic_rpe_degradation"]) or "无"
        text.append(f"- P3 对 {m} 的双位姿均值改善场景为 {scenes}。RPE 系统性退化标记为 {flagged}。")
    scope="GT 只用于复现历史噪声初值、渲染参考和事后评分。未重新训练先验或 Gaussian，未访问 TEST。"
    text.extend(["",scope,"","运行入口为 `observations.py`、`frozen_pose.py` 和 `report12c.py`。优化位姿和逐视角数据保留在服务器。",""])
    (RESULTS/"diagnosis.md").write_text("\n".join(text))


def main():
    cells=[read(p) for p in sorted((RESULTS/"cells").glob("*/*/result.json"))]
    lock=read(RESULTS/"protocol_lock.json")
    expected={(s,k) for s in SCENES if lock["screen"][s]["feasible"] for k in (401,502,603)}
    if {(c["scene"],c["seed"]) for c in cells}!=expected:
        raise ValueError("Wait for all preflight-feasible cells")
    assets,a=collect(cells)
    asset_audit=dict(prior_preflight=read(RESULTS/"frozen_prior_audit.json"),evaluated_assets=assets,
                     train_edge_sha256=lock["long_edge_sha256"]["train"],val_edge_sha256=lock["long_edge_sha256"]["val"])
    write_json(RESULTS/"asset_hash_audit.json",asset_audit)
    for name,rows in a.items():
        table(name,rows)
    records=comparisons(cells)
    table("paired_comparison",records)
    table("scene_summary",aggregate(records,True))
    gates=assess(cells,records)
    write_json(RESULTS/"decision.json",dict(status="COMPLETE_FEASIBLE_SUBSET" if len(cells)<9 else "COMPLETE",
        planned_cells=9,completed_cells=len(cells),formal_pose_fits=len(cells)*4,smoke_passed=read(RESULTS/"smoke_report.json")["passed"],
        skipped_scenes={s:lock["screen"][s]["val"] for s in SCENES if not lock["screen"][s]["feasible"]},
        full_nine_cell_success_established=any(r["full_success"] for r in gates.values()),comparison=gates,
        test_access=False,automatic_followup=False))
    diagnose(cells,lock,a,records,gates)
    plots(cells,a,records)
    print(f"Archived {len(cells)} feasible paired cells",flush=True)


if __name__=="__main__":
    main()
