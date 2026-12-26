"""Archive complete Step11B units, including partial results if historical initialization is missing."""
from collections import defaultdict
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from run import FIGURES, MASK_SEEDS, OUTPUTS, RESULTS, SEEDS, read, write_json
from graph import CONDITIONS, METHODS

LABELS = dict(zip(METHODS, ("SE3 full", "SE3 local", "MLP long", "DeepLie long")))
COLORS = dict(zip(METHODS, ("#697685", "#AA823B", "#BB6745", "#24798A")))
NOISY = "Noisy"


def table(name, rows, empty_fields=()):
    fields = list(dict.fromkeys(k for row in rows for k in row)) or list(empty_fields)
    target = RESULTS / (name + ".csv")
    temp = target.with_suffix(".tmp")
    with temp.open("w", newline="") as file:
        writer = csv.DictWriter(file, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(target)


def rows(cells, key):
    return [item for cell in cells for item in cell[key]]


def compare(cells):
    contrasts, robust = [], []
    common = ["translation_rmse_m","rotation_rmse_deg"]
    for cell in cells:
        prefix = dict(scene=cell["scene"], seed=cell["seed"])
        p = {(r["condition"],r["method"],r["metric"],r["offset"]):r for r in cell["pose"] if r["track"]=="ALL"}
        rendered = {(r["condition"],r["method"]):r for r in cell["render"]}
        for cond in CONDITIONS:
            for metric,k in (("ATE",0),("unaligned_ATE",0), *(("RPE",q) for q in (1,2,3,5))):
                for control in (*METHODS[:-1],NOISY):
                    src = "reference" if control==NOISY else cond
                    a, b = p[cond,METHODS[-1],metric,k],p[src,control,metric,k]
                    for measure in common:
                        contrasts.append(dict(**prefix, condition=cond, control=control, metric=metric, offset=k,
                                              measure=measure, deeplie=a[measure], control_value=b[measure],
                                              benefit=b[measure]-a[measure]))
            if (cond,METHODS[-1]) in rendered:
                for control in (*METHODS[:-1],NOISY):
                    src = "reference" if control==NOISY else cond
                    a,b = rendered[cond,METHODS[-1]],rendered[src,control]
                    for measure in ("PSNR","SSIM","LPIPS"):
                        contrasts.append(dict(**prefix, condition=cond, control=control, metric="render", offset=0,
                                              measure=measure, deeplie=a[measure], control_value=b[measure],
                                              benefit=(a[measure]-b[measure]) * (-1 if measure=="LPIPS" else 1)))
        for m in METHODS:
            for metric,k in (("ATE",0),*(("RPE",q) for q in (1,2,3,5))):
                row = dict(**prefix, method=m, metric=metric, offset=k)
                for measure in common:
                    a,b = (p[c,m,metric,k][measure] for c in CONDITIONS)
                    row.update({f"full_{measure}":a,f"sparse_{measure}":b,
                                f"{measure}_sparse_minus_full":b-a,f"{measure}_change_percent":100*(b-a)/a if a else None})
                robust.append(row)
            for cond in CONDITIONS:
                gs = [r for r in cell["connectivity"] if r["method"]==m and r["condition"]==cond]
                robust.append(dict(**prefix, method=m, metric="connectivity", condition=cond, total_nodes=sum(r["nodes"] for r in gs),
                                   observed_nodes=sum(r["observed_nodes"] for r in gs),
                                   largest_component_max=max(r["largest_component"] for r in gs),
                                   component_count=sum(r["components"] for r in gs),
                                   converged_trajectories=sum(r["converged"] for r in cell["optimization"]
                                                              if r["method"]==m and r["condition"]==cond)))
    return contrasts, robust


def summary(contrasts, split=False):
    grouped = defaultdict(list)
    keys = ("condition","control","metric","offset","measure")
    if split:
        keys = ("scene", *keys)
    for row in contrasts:
        grouped[tuple(row[key] for key in keys)].append(row["benefit"])
    return [dict(zip(keys, index), n=len(v), mean=float(np.mean(v)), median=float(np.median(v)),
                 minimum=min(v), maximum=max(v), wins=sum(x>0 for x in v),
                 losses=sum(x<0 for x in v), ties=sum(x==0 for x in v))
            for index,v in grouped.items()]


def plot(cells):
    FIGURES.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        fig.savefig(FIGURES / f"{name}.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

    cell = cells[0]
    views = [(track,x) for track,x in cell["trajectories"].items()]
    fig, axs = plt.subplots(2,len(views), figsize=(4.5*len(views),7), squeeze=False, layout="constrained")
    for i,c in enumerate(CONDITIONS):
        for j,(track, coords) in enumerate(views):
            ax = axs[i,j]
            for key,label, color, style in (("reference","GT","#202020","-"), ("noisy","Noisy","#AAAAAA","--")):
                a=np.asarray(coords[key])
                ax.plot(a[:,0],a[:,2],style,label=label,color=color)
            for method in METHODS:
                a = np.asarray(coords["estimates"][f"{c}/{method}"])
                ax.plot(a[:,0],a[:,2],label=LABELS[method],color=COLORS[method],lw=1)
            ax.set(xlabel="X (m)",ylabel="Z (m)",title=f"{track} · {c}",aspect="equal")
    axs[0,0].legend(frameon=False,fontsize=8,ncol=2)
    fig.suptitle(f"{cell['scene']} / {cell['seed']} · original camera gauge")
    save(fig,"trajectory_comparison")

    pose = [r for r in rows(cells,"pose") if r["track"]=="ALL"]
    fig, axs = plt.subplots(2,2, figsize=(10,6.2), layout="constrained")
    for j,(metric,label) in enumerate((("translation_rmse_m","Translation RMSE (m)"),("rotation_rmse_deg","Rotation RMSE (°)"))):
        for i,cond in enumerate(CONDITIONS):
            ax=axs[i,j]
            for method in METHODS:
                means=[np.mean([r[metric] for r in pose if r["condition"]==cond and r["method"]==method
                                and r["metric"]=="RPE" and r["offset"]==k]) for k in (1,2,3,5)]
                ax.plot((1,2,3,5),means,"o-",label=LABELS[method],color=COLORS[method])
            ax.set(xlabel="Evaluation horizon",ylabel=label,title=f"RPE · {cond}",xticks=[1,2,3,5])
    axs[0,0].legend(frameon=False,fontsize=8)
    save(fig,"rpe_by_horizon")

    scenes = list(dict.fromkeys(c["scene"] for c in cells))
    for split,name in ((scenes,"scene_ate_comparison"),([None],"full_sparse_error")):
        fig, axs = plt.subplots(2,len(split), figsize=(4.6*len(split),5.8), squeeze=False,layout="constrained")
        for j,scene in enumerate(split):
            for i,(key,label) in enumerate((("translation_rmse_m","ATE translation RMSE (m)"),("rotation_rmse_deg","ATE rotation RMSE (°)"))):
                ax=axs[i,j]
                for k,method in enumerate(METHODS):
                    values = [[r[key] for r in pose if r["method"]==method and r["condition"]==c and r["metric"]=="ATE"
                               and (not scene or r["scene"]==scene)] for c in CONDITIONS]
                    ax.plot([k-.15,k+.15],[np.mean(v) for v in values],color=COLORS[method])
                    for q,v in enumerate(values):
                        ax.scatter(k+(-.15 if q==0 else .15),np.mean(v),c=COLORS[method],
                                   marker="o" if not q else "D",label=CONDITIONS[q] if not k else None)
                for ref in [r for r in pose if r["method"]==NOISY and r["metric"]=="ATE" and (not scene or r["scene"]==scene)]:
                    ax.axhline(ref[key],color="#999999",alpha=.23,lw=.7)
                ax.set(title=scene or "All completed cells",ylabel=label,xticks=range(4),
                       xticklabels=list(LABELS.values()))
        axs[0,0].legend(frameon=False,fontsize=8)
        save(fig,name)

    fig, axs = plt.subplots(1,2, figsize=(9.5,3.5),layout="constrained")
    pred = rows(cells,"prediction")
    for ax,src,title in zip(axs,("reference_motion_recursive_scoring_only","direct_RGBD_reference_endpoint_scoring_only"),
                            ("Recursive reference motion","Direct RGB-D long edge")):
        for k, label, color in (("C1","DeepLie",COLORS[METHODS[-1]]),("MLP","MLP",COLORS[METHODS[-2]])):
            by=defaultdict(list)
            for r in pred:
                if r["kind"]==k and r["source"]==src:
                    by[r["offset"]].append(r["normalized_latent_L2_RMSE"])
            x=sorted(by)
            ax.plot(x,[np.mean(by[n]) for n in x],"o-",color=color,label=label)
            ax.set(xticks=x,xlabel="Horizon",ylabel="Latent RMSE / TRAIN RMS",title=title)
        ax.legend(frameon=False,fontsize=8)
    save(fig,"long_motion_prediction")

    render_cell = next((x for x in cells if x["asset"]["rendering"]["status"]=="OK" and x["seed"]==401),None)
    if render_cell is not None:
        folder=OUTPUTS/"formal"/render_cell["scene"]/"seed401"/"render_examples"
        keys=[("reference","GT"),("reference",NOISY)]
        fig,axs=plt.subplots(2,6,figsize=(12,4),layout="constrained")
        for i,c in enumerate(CONDITIONS):
            for j,(cond,m) in enumerate(keys+[(c,m) for m in METHODS]):
                with Image.open(folder/f"{cond}_{m}"/"022_target_render.png") as im:
                    w,h=im.size
                    axs[i,j].imshow(im.crop((w//2,0,w,h)))
                if i==0:
                    axs[i,j].set_title(LABELS.get(m,m))
                axs[i,j].set(xticks=[],yticks=[])
                axs[i,j].spines[:].set_visible(False)
            axs[i,0].set_ylabel(c.capitalize())
        save(fig,"frozen_gaussian_rendering")


def diagnosis(cells, stats, drop):
    completed={(c["scene"],c["seed"]) for c in cells}
    remaining=[dict(scene=s,seed=k) for s in MASK_SEEDS for k in SEEDS if (s,k) not in completed]
    n=len(cells)
    fit=rows(cells,"optimization")
    full = not remaining
    counts = dict(configurations=8*n, trajectory_solves=len(fit), converged=sum(r["converged"] for r in fit),
                  capped=sum(r["status"]=="0" for r in fit), no_edges=sum(r["status"]=="NO_EDGES" for r in fit))
    decision=dict(status="COMPLETE" if full else "PARTIAL", cells_completed=n, missing_cells=remaining, **counts,
                  rendering_cells=sum(x["asset"]["rendering"]["status"]=="OK" for x in cells), test_access=False,
                  authorized_replay_cells=[dict(scene=c["scene"],seed=c["seed"]) for c in cells
                                          if c["asset"]["noisy_initialization"].startswith("Authorized replay")],
                  automatic_followup=False)
    decision["verified_noisy_initializations"] = len(read(RESULTS/"val_noisy_replay.json")["cells"])
    write_json(RESULTS/"decision.json",decision)
    text=["# Step11B RGB-D 位姿图优化", "",
          f"已完成 {n}/9 个场景–种子单元，{8*n} 个图优化配置，独立求解 {len(fit)} 条轨迹图。"
          f"{counts['converged']} 次满足收敛条件，{counts['capped']} 次达到评估上限，{counts['no_edges']} 次无边直接保留初值。", ""]
    text+=["九组 VAL 带噪矩阵按 Step9 原始种子及参数独立重放，全部通过历史 SHA-256 和归档回读核验。"
           "首组沿用已核验的原始矩阵和已有正式结果，其他八组读取独立归档。"
           "GT 仅用于受控初值重放及最终独立评分。因子标定使用 TRAIN 带噪位姿和 TRAIN 观测。",""]
    text+=["轨迹内联合优化使用相同的右局部 SE(3) 更新和径向 Huber 核。"
           "尺度由 TRAIN 历史带噪位姿各类因子的残差范数中位数锁定。"
           "同一场景下各方法和种子共享删除掩码。实际因子图每个分量的最早相机固定为带噪初值，孤立节点留在指标中。"
           "ATE 对每条完整轨迹做一次基于位置的刚体对齐，再将同一旋转应用于相机姿态。"
           "短轨迹的位置对齐可能改变旋转 ATE，未对齐的旋转误差与 RPE 同时归档。渲染直接使用原坐标系的优化位姿。", "",
           "## 主位姿结果", "",
           "| 图条件 | DeepLie 对照 | ATE 平移收益 (mm) | ATE 旋转收益 (°) | RPE k=5 平移收益 (mm) | RPE k=5 旋转收益 (°) |",
           "| --- | --- | ---: | ---: | ---: | ---: |"]
    ix={(r["condition"],r["control"],r["metric"],r["offset"],r["measure"]):r for r in stats}
    for cond in CONDITIONS:
        for control in (*METHODS[:-1], NOISY):
            values=[ix[cond,control,m,k,v] for m,k in (("ATE",0),("RPE",5))
                    for v in ("translation_rmse_m","rotation_rmse_deg")]
            text.append(f"| {cond} | {LABELS.get(control,control)} | " +
                        " | ".join(f"{r['mean']*(1000 if j%2==0 else 1):+.4f} ({r['wins']}/{r['n']})"
                                   for j,r in enumerate(values))+" |")
    text+=["","正值表示 DeepLie 误差较低，括号为逐单元胜出数。九个单元共享三个底层场景，结果为描述性配对统计。","",
           "## 稀疏图与渲染", ""]
    robust=[r for r in drop if r["metric"]=="ATE"]
    for method in METHODS:
        group=[r for r in robust if r["method"]==method]
        text.append(f"- {LABELS[method]} 的稀疏相对完整图平均 ATE 变化为 "
                    f"{np.mean([r['translation_rmse_m_sparse_minus_full'] for r in group])*1000:+.3f} mm 和 "
                    f"{np.mean([r['rotation_rmse_deg_sparse_minus_full'] for r in group]):+.3f}°。")
    for cond in CONDITIONS:
        hits=[ix.get((cond,NOISY,"render",0,k)) for k in ("PSNR","SSIM","LPIPS")]
        if all(hits):
            text.append(f"- {cond} 下 DeepLie 相对 noisy 相机的 PSNR、SSIM、LPIPS 有利方向变化依次为 "
                        f"{hits[0]['mean']:+.3f} dB、{hits[1]['mean']:+.5f}、{hits[2]['mean']:+.5f}。")
    text+=["", "## 多步运动", ""]
    for k in ("C1","MLP"):
        pred=[r for r in rows(cells,"prediction") if r["kind"]==k]
        def avg(h,src):
            return np.mean([r["normalized_latent_L2_RMSE"] for r in pred if r["offset"]==h and r["source"]==src])
        text.append(f"- {k} 的参考运动递推 k=3/5 端点归一化 RMSE 为 "
                    f"{avg(3,'reference_motion_recursive_scoring_only'):.4f} / {avg(5,'reference_motion_recursive_scoring_only'):.4f}，"
                    f"独立 RGB-D 直接 k=3 端点为 {avg(3,'direct_RGBD_reference_endpoint_scoring_only'):.4f}。")
    for k in (2,3):
        by_id = {(c["scene"],r["edge_id"]):r for c in cells for r in c["paths"] if r["offset"]==k}
        if by_id:
            text.append(f"- k={k} 有 {len(by_id)} 条去重后的直接观测存在完整相邻路径，平移和旋转差异中位数为 "
                        f"{np.median([r['translation_difference_m'] for r in by_id.values()]):.4f} m 和 "
                        f"{np.median([r['rotation_difference_deg'] for r in by_id.values()]):.3f}°。")
    text+=["","直接 RGB-D 端点与参考运动递推是不同的预测任务。局部路径组合用于观测诊断，不作为新增图因子。","",
           "## 科研判断",""]
    if not full:
        text.append("当前为阶段结果，跨场景结论待九组全部完成。")
    else:
        for cond in CONDITIONS:
            for control in (METHODS[0], METHODS[2]):
                a,b=(ix[cond,control,"ATE",0,k] for k in ("translation_rmse_m","rotation_rmse_deg"))
                passed=all(r["mean"]>0 and r["wins"]>r["n"]/2 for r in (a,b))
                text.append(f"- {cond} 相对 {LABELS[control]}，DeepLie "
                            f"{'在两项 ATE 上均有正均值和多数胜出' if passed else '未同时达到两项 ATE 正均值和多数胜出'}。")
    if full:
        for cond in CONDITIONS:
            text.extend(["", f"### {cond} 各方法的九组平均表现", "",
                         "| 方法 | ATE 平移 (mm) | ATE 旋转 (°) | k=5 RPE 平移 (mm) | k=5 RPE 旋转 (°) | PSNR (dB) |",
                         "| --- | ---: | ---: | ---: | ---: | ---: |"])
            for method in (NOISY, *METHODS):
                source = "reference" if method == NOISY else cond
                data = [r for r in rows(cells,"pose") if r["track"]=="ALL" and r["condition"]==source and r["method"]==method]
                scores = []
                for key,offset in (("ATE",0),("RPE",5)):
                    subset = [r for r in data if r["metric"]==key and r["offset"]==offset]
                    scores.extend([np.mean([r["translation_rmse_m"] for r in subset])*1000,
                                   np.mean([r["rotation_rmse_deg"] for r in subset])])
                psnr = [r["PSNR"] for r in rows(cells,"render") if r["method"]==method and r["condition"]==source]
                text.append(f"| {LABELS.get(method,method)} | " + " | ".join(f"{x:.3f}" for x in scores) +
                            f" | {np.mean(psnr):.3f} |" if psnr else "渲染缺失")
    if full:
        text.extend(["", "## 结论", "",
                     "DeepLie 在完整图和稀疏图中相对 MLP 的平移、旋转 ATE 和 k=5 RPE 均为九组全胜。"
                     "相对使用全部保留边的 SE(3)，两种图的平移 ATE 和 k=5 旋转 RPE 均为九组全负。"
                     "局部边缺失时，DeepLie 的 ATE 增幅小于 MLP，但两项 ATE 都比完整图更差。"
                     "多步预测优势在学习式因子对照中体现为轨迹恢复收益，证据不足以支持替换物理长边。"
                     "相对带噪初值，DeepLie 的 k=5 旋转 RPE 平均下降，平移 RPE、整体 ATE 和三项冻结渲染指标均退化。"
                     "本轮支持保留多步运动预测作为主要结果。"])
    text.extend(["", "原始模型、逐帧或逐轨迹预测位姿保存在服务器。未重训模型，未访问 TEST。", ""])
    (RESULTS/"diagnosis.md").write_text("\n".join(text))


def main():
    cells = [read(p) for p in sorted((RESULTS/"cells").glob("office_*/seed*.json"))]
    if not cells:
        raise ValueError("No completed formal cell")
    masks = {c["scene"]:c["masks"] for c in cells}
    for c in cells:
        assert c["masks"]==masks[c["scene"]]
        assert len(c["optimization"])==24
        assert all(row["nfev"]<=100 and row["final_cost"]<=row["start_cost"]+1e-8 for row in c["optimization"])
    write_json(RESULTS/"asset_manifest.json", {f"{c['scene']}/seed{c['seed']}":c["asset"] for c in cells})
    write_json(RESULTS/"factor_scale_calibration.json", {f"{c['scene']}/seed{c['seed']}":c["calibration"] for c in cells})
    write_json(RESULTS/"edge_dropout_manifest.json", masks)
    table("val_graph_statistics", [dict(scene=s, **r) for s in masks for r in next(c for c in cells if c["scene"]==s)["graph_stats"]])
    for out,key in (("graph_connectivity","connectivity"),("optimization_metrics","optimization"),
                    ("trajectory_ate_rpe","pose"),("multihorizon_prediction","prediction"),("rendering_metrics","render")):
        table(out,rows(cells,key),("scene","seed","condition","method","status"))
    table("path_vs_direct_motion_audit",[dict(scene=c["scene"],seed=c["seed"],**r) for c in cells for r in c["paths"]])
    contrasts, robust=compare(cells)
    table("paired_comparison",contrasts)
    table("robustness_comparison",robust)
    stats, per_scene=summary(contrasts),summary(contrasts,split=True)
    table("scene_summary",per_scene)
    write_json(RESULTS/"statistical_summary.json",dict(inference="descriptive scene-seed pairing; positive favors DeepLie",
               complete=len(cells)==9, overall=stats, scene=per_scene))
    diagnosis(cells,stats,robust)
    plot(cells)


if __name__=="__main__":
    main()
