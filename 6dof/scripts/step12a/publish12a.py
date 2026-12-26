"""Build paired summaries, diagnostics and figures for Step12A."""
from collections import defaultdict
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from refine import CELLS, OUTPUTS, sha, FIGURES, HORIZONS, METHODS, RESULTS, SCENES, read, table, write_json
from assess import BASELINE, KINDS, SCORES

COLOR = {BASELINE:"#657080", "D0":"#B6743B", "D1":"#137883"}


def plot(cells, curves, pred, direction, ranks, jac, scales, pairs):
    FIGURES.mkdir(parents=True,exist_ok=True)

    def save(fig,name):
        fig.savefig(FIGURES/f"{name}.png",dpi=165)
        plt.close(fig)

    fig,axs=plt.subplots(1,3,figsize=(12,3.5),layout="constrained")
    for ax,metric,label in zip(axs,SCORES,("Raw latent L2 RMSE","RMSE / historical TRAIN RMS","RMSE / current TRAIN RMS")):
        for m in KINDS:
            vals=np.array([[r[metric] for r in pred if r["variant"]=="direct" and r["track"]=="ALL" and r["method"]==m
                            and r["k"]==k] for k in HORIZONS])
            ax.plot(HORIZONS,vals.mean(axis=1),"o-",label=m,color=COLOR[m])
            ax.fill_between(HORIZONS,vals.min(axis=1),vals.max(axis=1),color=COLOR[m],alpha=.10)
        ax.set(xlabel="Horizon k",ylabel=label,xticks=HORIZONS)
    axs[0].legend(frameon=False,fontsize=8)
    save(fig,"multistep_prediction")

    fig,axs=plt.subplots(1,3,figsize=(12,3.6),layout="constrained")
    for ax,k,lab in zip(axs,("loss","reconstruction","motion"),("Total training loss","Reconstruction","Motion objective")):
        for method in METHODS:
            b=defaultdict(list)
            for r in curves:
                if r["method"]==method:
                    ix=(int(r["step"])-5001)//50
                    b[ix].append(float(r[k]))
            ax.plot([5000+(i+1)*50 for i in sorted(b)],[np.mean(b[i]) for i in sorted(b)],color=COLOR[method],label=method)
        ax.set(xlabel="Checkpoint step",ylabel=lab,yscale="log")
    axs[0].legend(frameon=False)
    save(fig,"training_convergence")

    fig,axs=plt.subplots(1,2,figsize=(8.2,3.7),layout="constrained")
    for ax,split in zip(axs,("train","val")):
        for j,method in enumerate(KINDS):
            vals=[r["rms"] for r in scales if r["split"]==split and r["method"]==method]
            ax.scatter(j+np.linspace(-.13,.13,len(vals)),vals,color=COLOR[method],s=17)
            ax.plot([j-.18,j+.18],[np.mean(vals)]*2,c=COLOR[method],lw=1.3)
        ax.set(title=split.upper(),ylabel="Centered latent L2 RMS",xticks=range(3),xticklabels=KINDS)
    save(fig,"latent_scale")

    fig,axs=plt.subplots(1,2,figsize=(8.8,3.7),layout="constrained")
    for j,method in enumerate(KINDS):
        ranks_val=[r["effective_rank"] for r in ranks if r["split"]=="val" and r["method"]==method]
        axs[0].scatter(j+np.linspace(-.14,.14,len(ranks_val)),ranks_val,color=COLOR[method],s=17)
        vals=np.array([[r[f"sigma_{i}"] for i in range(1,7)] for r in jac if r["split"]=="val" and r["method"]==method])
        q1,median,q3=np.percentile(vals,[25,50,75],axis=0)
        axs[1].plot(range(1,7),median,"o-",color=COLOR[method],label=method)
        axs[1].fill_between(range(1,7),q1,q3,color=COLOR[method],alpha=.10)
    axs[0].set(xticks=range(len(KINDS)),xticklabels=KINDS,ylabel="VAL effective rank")
    axs[1].set(xlabel="Singular value index",ylabel="VAL pose Jacobian singular value",yscale="log",xticks=range(1,7))
    axs[1].legend(frameon=False,fontsize=8)
    save(fig,"rank_and_jacobian")

    fig,axs=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for ax,part in zip(axs,("translation","rotation")):
        names=[f"{part}_{a}_{sign}" for a in "XYZ" for sign in ("positive","negative")]
        for j,m in enumerate(METHODS):
            series=[[r[SCORES[1]] for r in direction if r["method"]==m and r["k"] in (8,10) and r["subset"]==name
                     and r["windows"] and r["orientation"]=="forward"] for name in names]
            y=[np.mean(v) if v else np.nan for v in series]
            ax.bar(np.arange(6)+(j-.5)*.32,y,width=.31,color=COLOR[m],label=m)
        ax.set(title=part.capitalize(),ylabel="Mean fixed-scale VAL RMSE (k=8,10)",
               xticks=range(6),xticklabels=["+X","−X","+Y","−Y","+Z","−Z"])
    axs[0].legend(frameon=False)
    save(fig,"motion_direction_sensitivity")

    fig,axs=plt.subplots(1,3,figsize=(10,3.5),layout="constrained")
    for ax,s in zip(axs,SCENES):
        for j,k in enumerate((8,10)):
            ys=[r["relative_benefit_percent"] for r in pairs if r["scene"]==s and r["k"]==k and r["metric"]==SCORES[0]]
            ax.bar(np.arange(3)+(j-.5)*.32,ys,width=.3,label=f"k={k}",color=["#57919D","#385D89"][j])
        ax.axhline(0,c="grey",lw=.7)
        ax.axhline(10,c="grey",lw=.7,ls="--")
        ax.set(title=s,xticks=range(3),xticklabels=["401","502","603"],xlabel="Seed",ylabel="D1 gain vs D0 (%)")
    axs[0].legend(frameon=False)
    save(fig,"paired_benefit_by_scene")


def finish(cells):
    all_rows=lambda k:[item for c in cells for item in c[k]]
    pred,directions,jac,ranks,scales=(all_rows(k) for k in ("predictions","directions","jacobians","ranks","scales"))
    for name,rows in (("multistep_prediction_comparison",pred),("directional_sensitivity",directions),
                      ("jacobian_comparison",jac),("effective_rank_comparison",ranks),
                      ("latent_scale_comparison",scales),("group_consistency",all_rows("consistency"))):
        table(RESULTS/f"{name}.csv",rows)
    curves=[]
    output_hashes=[]
    for cell in cells:
        s,k=cell["scene"],cell["seed"]
        for method in METHODS:
            receipt=read(RESULTS/"cells"/s/f"seed{k}"/f"{method}.json")
            hashes=receipt["checkpoints"]
            assert set(hashes)=={"6000","7000","8000"}
            for step,digest in hashes.items():
                path=OUTPUTS/"formal"/s/f"seed{k}"/f"{method}_step{step}.pt"
                if sha(path)!=digest:
                    raise ValueError(f"Continuation output hash mismatch: {path}")
                output_hashes.append(dict(scene=s,seed=k,method=method,step=int(step),sha256=digest))
            p=RESULTS/"cells"/s/f"seed{k}"/f"{method}_training.csv"
            with p.open(newline="") as file:
                raw=list(csv.DictReader(file))
            assert [int(r["step"]) for r in raw]==list(range(5001,8001))
            curves.extend(dict(scene=s,seed=k,method=method,**row) for row in raw)
    table(RESULTS/"training_curves.csv",curves)
    audit=read(RESULTS/"checkpoint_hash_audit.json")
    audit["verified_continuation_checkpoints"]=output_hashes
    write_json(RESULTS/"checkpoint_hash_audit.json",audit)
    index={(r["scene"],r["seed"],r["k"],r["method"]):r for r in pred if r["track"]=="ALL" and r["variant"]=="direct"}
    pairs=[]
    for s,k in CELLS:
        for horizon in HORIZONS:
            a,b,c=(index[s,k,horizon,method] for method in KINDS)
            for metric in SCORES:
                pairs.append(dict(scene=s,seed=k,k=horizon,metric=metric,historical_C1=a[metric],D0=b[metric],D1=c[metric],
                                  relative_benefit_percent=100*(b[metric]-c[metric])/b[metric], D1_wins=c[metric]<b[metric]))
    table(RESULTS/"paired_comparison.csv",pairs)
    by=defaultdict(list)
    for r in pairs:
        for key in ("ALL",r["scene"]):
            by[key,r["k"],r["metric"]].append(r["relative_benefit_percent"])
    results=[dict(scene=s,k=k,metric=m,mean_paired_gain_percent=float(np.mean(rows)),median_paired_gain_percent=float(np.median(rows)),
                  wins=sum(r>0 for r in rows),n=len(rows)) for (s,k,m),rows in by.items()]
    summary={(r["k"],r["metric"]):r for r in results if r["scene"]=="ALL"}
    def gain(k,m):
        return summary[k,m]["mean_paired_gain_percent"]
    winners={(r["scene"],r["seed"],r["k"]):r["D1_wins"] for r in pairs if r["metric"]==SCORES[0]}
    both=sum(winners[s,k,8] and winners[s,k,10] for s,k in CELLS)
    model_health={m:dict(min_jacobian_rank=min(r["rank"] for r in jac if r["method"]==m),
                         min_effective_rank=min(r["effective_rank"] for r in ranks if r["method"]==m),
                         min_covariance_trace=min(r["covariance_trace"] for r in ranks if r["method"]==m),
                         maximum_jacobian_fd_error=max(r["finite_difference_max_abs"] for r in jac if r["method"]==m)) for m in KINDS}
    gates=dict(long_mean_gain_at_least_10_percent=all(gain(k,SCORES[0])>=10 for k in (8,10)),
               short_mean_degradation_no_more_than_3_percent=all(gain(k,SCORES[0])>=-3 for k in (3,5)),
               joint_wins_at_least_7=both>=7,
               raw_and_fixed_agree=bool(all(np.isclose(gain(k,SCORES[0]),gain(k,SCORES[1]),rtol=1e-11,atol=1e-11)
                                            for k in HORIZONS)),
               full_rank_D1=model_health["D1"]["min_jacobian_rank"]==6,
               no_collapse_D1=model_health["D1"]["min_effective_rank"]>1.05 and model_health["D1"]["min_covariance_trace"]>=1e-4)
    report=dict(status="COMPLETE",paired_cells=len(cells),formal_updates=18*3000,smoke_passed=read(RESULTS/"smoke_report.json")["passed"],
                success=all(gates.values()), gates=gates,joint_k8_k10_wins=both,model_health=model_health,
                horizon_summary=results,test_access=False,automatic_followup=False)
    write_json(RESULTS/"decision.json",report)
    plot(cells,curves,pred,directions,ranks,jac,scales,pairs)
    diagnosis(report,summary,pred,ranks,jac,scales,directions,all_rows("consistency"))


def diagnosis(result,summary,pred,ranks,jac,scales,directions,consistency):
    text=["# Step12A DeepLie 长时程运动几何","",
          f"九组 C1 配对训练均已完成。D0 和 D1 从同一历史 step5000 模型及 Adam 状态各继续 3000 步。"
          f"判定为 **{'达到预设成功标准' if result['success'] else '未达到全部预设成功标准'}**。","",
          "D0 直接复用历史 C1 损失。D1 使用六个跨度各 16 个有效运动窗口，对各跨度的均值等权，"
          "运动总系数维持 1。两组共用 96 个相邻对计算重建、物理度量和方差底线。"
          "D1 以世界左相对运动直接预测端点，损失以每坐标均方定义，保持历史系数的单位。"
          "历史采样状态之后继续抽取共享短窗，长窗使用由同一场景与种子派生的独立随机流。"
          "固定最终 step8000，未按 VAL 调参或选择 checkpoint。","",
          "## VAL 多步预测","",
          "| k | C1 / D0 / D1 原始 L2 RMSE（九组均值） | D1 相对 D0 原始 / 固定尺度平均收益 | 当前尺度平均收益 | 原始误差胜出 |",
          "|---:|---:|---:|---:|---:|"]
    for k in HORIZONS:
        vals=[np.mean([r[SCORES[0]] for r in pred if r["method"]==m and r["k"]==k and r["track"]=="ALL"
                                                       and r["variant"]=="direct"]) for m in KINDS]
        y=[summary[k,key]["mean_paired_gain_percent"] for key in SCORES]
        text.append(f"| {k} | "+" / ".join(f"{v:.5f}" for v in vals)+f" | {y[0]:+.2f}% / {y[1]:+.2f}% | {y[2]:+.2f}% | {summary[k,SCORES[0]]['wins']}/9 |")
    text.extend(["", f"k=8 和 k=10 同时改善 **{result['joint_k8_k10_wins']}/9**。原始误差和固定尺度使用相同的逐组参考分母，"
                  "因此其配对相对收益应一致。当前尺度的结果单独列出。", "",
                 "| 场景 | k=3 收益 | k=5 收益 | k=8 收益 | k=10 收益 |",
                 "|---|---:|---:|---:|---:|"])
    scene={(r["scene"],r["k"],r["metric"]):r for r in result["horizon_summary"]}
    for s in SCENES:
        text.append(f"| {s} | "+" | ".join(f"{scene[s,k,SCORES[0]]['mean_paired_gain_percent']:+.2f}%" for k in (3,5,8,10))+" |")
    text += ["","## 隐空间健康与群一致性","",
             "| 方法 | TRAIN / VAL 中心化 RMS 均值 | TRAIN / VAL 有效秩均值 | 最小 Jacobian 秩 | VAL 条件数中位数 |",
             "|---|---:|---:|---:|---:|"]
    for m in KINDS:
        rms=[np.mean([r["rms"] for r in scales if r["method"]==m and r["split"]==s]) for s in ("train","val")]
        er=[np.mean([r["effective_rank"] for r in ranks if r["method"]==m and r["split"]==s]) for s in ("train","val")]
        cond=np.median([r["local_condition_number"] for r in jac if r["method"]==m and r["split"]=="val"])
        text.append(f"| {m} | {rms[0]:.4f} / {rms[1]:.4f} | {er[0]:.3f} / {er[1]:.3f} | "
                    f"{result['model_health'][m]['min_jacobian_rank']} | {cond:.2f} |")
    alg=max(r["max_L2"] for r in consistency if r["check"] in ("identity","group_composition","recursive_vs_direct"))
    text.extend(["",f"恒等、群组合和直接与递推计算的最大差为 {alg:.2g}。这些是结构及数值一致性检查，"
                  "长时程的端点学习精度由编码目标残差评估。","",
                 "## 运动方向",""])
    def direction_set(method,subset):
        return {(r["scene"],r["seed"],r["k"]):r[SCORES[1]] for r in directions if r["method"]==method
                and r["k"] in (8,10) and r["orientation"]=="forward" and r["windows"] and r["subset"]==subset}
    for subset in ("coupled_gt_0.05m_and_5deg",*(f"{p}_{a}_{sg}" for p in ("translation","rotation")
                                               for a in "XYZ" for sg in ("positive","negative"))):
        a,b=(direction_set(m,subset) for m in METHODS)
        common=a.keys() & b.keys()
        if common:
            avg=np.mean([100*(a[k]-b[k])/a[k] for k in common])
            text.append(f"- `{subset}` 的长时程固定尺度平均配对收益 {avg:+.2f}%，共 {len(common)} 个非空单元–跨度。")
    text.extend(["","方向按体坐标中绝对分量最大的平移或旋转轴及符号分组，样本数量见 CSV。"
                 "CSV 同时保留同一组真实窗口互换起终点的配对结果。部分轴和方向在正向长窗中没有占主导的样本，例如 Y 轴平移。分组统计为描述性结果。","",
                 "训练、六跨度预测、逐轨迹指标、协方差特征值和逐帧 Jacobian 奇异值均已归档。"
                 "本轮仅使用 TRAIN 和 VAL 位姿。Checkpoint 保留在 A100。"
                 "首个单元先在 GPU 2 完成 Smoke，正式任务按可用显存分布在三张同型号 A100 上，office_4/seed502 的 D0 在 GPU 1 完成，D1 在 GPU 2 执行。","",
                 "复现入口为 `6dof/scripts/step12a/refine.py`。通过原 Step6A 源目录和 Step9-2 工作区传入历史资产，依次运行 audit、smoke、formal。"
                 "`assess.py --tables` 使用相同路径复核并汇总全部固定最终 checkpoint。",""])
    (RESULTS/"diagnosis.md").write_text("\n".join(text))
