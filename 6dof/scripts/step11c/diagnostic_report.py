"""Summaries and figures for the observation and coordinate audit."""
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from audit import RESULTS, FIGURES, METHODS, CONDITIONS, MOTION, read, write_json, table, correlation

LABELS = dict(zip(METHODS, ("SE3 full", "SE3 local", "MLP long", "DeepLie long")))
COLORS = dict(zip(METHODS, ("#687687", "#946E2B", "#A65441", "#127984")))
T = "translation_rmse_m"
R = "rotation_rmse_deg"


def pairing(rows):
    grouped = defaultdict(dict)
    for r in rows:
        grouped[tuple(r[k] for k in ("scene","seed","condition","track","method"))][r["stage"]]=r
    effects=[]
    for (s,seed,c,tr,m), stages in grouped.items():
        n,o,g=(stages[x] for x in ("noisy","optimized","gt_reference"))
        pairs=dict(scene=s,seed=seed,condition=c,track=tr,method=m,
                   objective_noisy=n["objective"],objective_optimized=o["objective"],objective_gt=g["objective"])
        for k in ("ATE0_"+T,"ATE0_"+R,"unaligned_ATE0_"+T,"unaligned_ATE0_"+R,"RPE5_"+T,"RPE5_"+R,
                  "edge_gt_"+T,"edge_gt_"+R,"edge_obs_"+T,"edge_obs_"+R):
            if k in n:
                pairs["delta_"+k]=o[k]-n[k]
        effects.append(pairs)
    return effects


def group_metrics(effects, graph, component, rendered):
    topo={(r["scene"],r["seed"],r["condition"],r["track"],r["method"]):r for r in graph}
    key=lambda r:tuple(r[k] for k in ("scene","seed","condition","track","method"))
    result=[]
    for c in CONDITIONS:
        for m in METHODS:
            rows=[r for r in effects if r["condition"]==c and r["method"]==m]
            connected=[topo[key(r)] for r in rows]
            sub=[r for r in component if r["condition"]==c and r["method"]==m and r["stage"]=="optimized"]
            rp = {(key(r),r["scope"],r["offset"]):r for r in sub if r["metric"]=="RPE"}
            common=[]
            for r in rows:
                k=key(r)
                if (k,"largest_component",5) in rp:
                    common.append([rp[k,scope,5][T] for scope in ("whole_trajectory","largest_component","observed_nodes")])
            result.append(dict(condition=c,method=m,solves=len(rows), with_objective_decrease=sum(r["objective_optimized"]<r["objective_noisy"] for r in rows),
                optimized_below_gt_objective=sum(r["objective_optimized"]<r["objective_gt"] for r in rows),
                noisy_translation_ate_improvement_count=sum(r["delta_ATE0_"+T]<0 for r in rows),
                noisy_rotation_ate_improvement_count=sum(r["delta_ATE0_"+R]<0 for r in rows),
                **{k:float(np.mean([r[k] for r in rows])) for k in ("objective_noisy","objective_optimized","objective_gt",
                                                                        "delta_ATE0_"+T,"delta_ATE0_"+R,
                                                                        "delta_unaligned_ATE0_"+R,"delta_RPE5_"+T,"delta_RPE5_"+R)},
                mean_largest_fraction=float(np.mean([r["largest_component"]/r["nodes"] for r in connected])),
                mean_observed_fraction=float(np.mean([r["observed_fraction"] for r in connected])),
                mean_moved_nodes=float(np.mean([r["pose_changed_nodes"] for r in connected])),
                median_alignment_rotation_deg=float(np.median([r["optimized_alignment_rotation_deg"] for r in connected])),
                rho_largest_vs_delta_translation_ATE=correlation([r["largest_component"] for r in connected],
                                                               [r["delta_ATE0_"+T] for r in rows]),
                rho_largest_vs_delta_rotation_ATE=correlation([r["largest_component"] for r in connected],
                                                               [r["delta_ATE0_"+R] for r in rows]),
                matched_component_rpe5_trajectories=len(common),
                matched_component_rpe5_translation_means_m=np.mean(common,axis=0).tolist() if common else []))
    render=[]
    for c in CONDITIONS:
        for m in (METHODS[0],METHODS[-1]):
            rr=[r for r in rendered if r["condition"]==c and r["method"]==m]
            for metric in ("PSNR","SSIM","LPIPS"):
                v=np.array([r["change_vs_noisy_"+metric] for r in rr])
                good=(-v if metric=="LPIPS" else v)
                render.append(dict(condition=c,method=m,metric=metric,mean_delta=float(v.mean()),
                                   improvement_count=int((good>0).sum()),n=len(rr)))
    return result,render


def make_plots(edge, effects, graph, component):
    FIGURES.mkdir(parents=True,exist_ok=True)

    def save(fig,name):
        fig.savefig(FIGURES/(name+".png"),dpi=165)
        plt.close(fig)

    fig,axs=plt.subplots(1,2,figsize=(9,3.6),layout="constrained")
    for ax,key,label in zip(axs,("translation_m","rotation_deg"),("Translation-log norm (m)","Rotation (°)")):
        for s in ("office_2","office_3","office_4"):
            v=sorted(r[key] for r in edge if r["scene"]==s and r["condition"]=="full")
            ax.step(v,np.arange(1,len(v)+1)/len(v),where="post",label=s)
        ax.set(xlabel=label,ylabel="Fraction of unique VAL edges")
    axs[0].legend(frameon=False)
    save(fig,"observation_error_distribution")

    fig,axs=plt.subplots(2,3,figsize=(12,6.2),layout="constrained")
    for ax_col,s in zip(axs.T,("office_2","office_3","office_4")):
        for ax,key,label in zip(ax_col,("translation_m","rotation_deg"),("Translation-log norm (m)","Rotation (°)")):
            for offset in (1,2,3):
                v=[r[key] for r in edge if r["scene"]==s and r["condition"]=="full" and r["offset"]==offset]
                ax.boxplot(v,positions=[offset],widths=.52,showfliers=True,medianprops={"color":"#127984"})
            ax.set(title=s,xticks=[1,2,3],xlabel="Offset",ylabel=label)
    save(fig,"observation_error_by_offset")

    fig,axs=plt.subplots(2,2,figsize=(11,6.5),layout="constrained")
    for ax,key,lab in zip(axs.flat,("ATE0_"+T,"ATE0_"+R,"RPE5_"+T,"RPE5_"+R),
                         ("ATE translation (mm)","ATE rotation (°)","k=5 RPE translation (mm)","k=5 RPE rotation (°)")):
        for j,m in enumerate(METHODS):
            for k,c in enumerate(CONDITIONS):
                vals=[r["delta_"+key]*(1000 if key.endswith("_m") else 1) for r in effects
                      if r["method"]==m and r["condition"]==c]
                box=ax.boxplot(vals,positions=[j+(-.16 if k==0 else .16)],widths=.28,
                               patch_artist=True,medianprops={"color":"black"},showfliers=True)
                box["boxes"][0].set(facecolor=COLORS[m],alpha=.8 if k==0 else .35)
        ax.axhline(0,c="#777",lw=.8)
        ax.set(xticks=range(4),xticklabels=list(LABELS.values()),ylabel=lab,title="Optimized minus noisy")
    fig.text(.51,.002,"Solid fills · full graph     Light fills · sparse graph",ha="center",fontsize=9)
    save(fig,"optimization_before_after")

    fig,axs=plt.subplots(1,2,figsize=(9,3.6),layout="constrained")
    for ax,var,lab in zip(axs,("largest_component","isolated_nodes"),("Largest component nodes","Isolated nodes")):
        for c in CONDITIONS:
            for m,linestyle in ((METHODS[0],"-"),(METHODS[1],"--")):
                unique={(r["scene"],r["track"]):r[var] for r in graph if r["condition"]==c and r["method"]==m}
                ys=sorted(unique.values())
                ax.step(ys,np.arange(1,len(ys)+1)/len(ys),where="post",ls=linestyle,label=f"{c} · {LABELS[m]}")
        ax.set(xlabel=lab,ylabel="Fraction of unique trajectories")
    axs[0].legend(frameon=False,fontsize=8)
    save(fig,"connectivity_distribution")

    matches=defaultdict(dict)
    for r in component:
        if r["stage"]=="optimized" and r["metric"]=="RPE" and r["offset"]==5:
            matches[tuple(r[k] for k in ("condition","method","scene","seed","track"))][r["scope"]]=r
    fig,axs=plt.subplots(1,2,figsize=(9.8,4),layout="constrained")
    for ax,c in zip(axs,CONDITIONS):
        for j,m in enumerate(METHODS):
            matched=[r for k,r in matches.items() if k[:2]==(c,m) and "largest_component" in r]
            mean=[np.mean([r[v][T] for r in matched])*1000 for v in ("whole_trajectory","largest_component","observed_nodes")]
            ax.plot([0,1,2],mean,"o-",color=COLORS[m],label=LABELS[m])
        ax.set(xticks=[0,1,2],xticklabels=["Whole","Largest component","Observed"],ylabel="k=5 RPE translation (mm)",title=c)
    axs[0].legend(frameon=False,fontsize=8)
    save(fig,"largest_component_vs_whole")


def publish(c_ok,s_ok,checks,edge,stats,comparison,graph,component,rendered):
    effects=pairing(comparison)
    table("optimization_change",effects)
    groups,render=group_metrics(effects,graph,component,rendered)
    passed=c_ok and s_ok and all(checks[k]==0 for k in
             ("anchor_or_isolated_changes","topology_mismatches","factor_assignment_mismatches")) and all(checks[k]<1e-7 for k in
             ("historical_metric_max_abs","historical_cost_max_abs","render_result_max_abs"))
    overall={(r["condition"],r["offset"]):r for r in stats if r["scene"]==r["track"]=="ALL"}
    effects_se3=[e for e in effects if e["method"]==METHODS[0] and e["condition"]=="full"]
    enough_to_explain=all(e["objective_optimized"] < min(e["objective_noisy"], e["objective_gt"]) for e in effects_se3) and all(
        np.mean([e["delta_"+key] for e in effects_se3]) > 0 for key in ("edge_gt_"+T,"RPE5_"+T))
    case = "A" if not passed else "B" if enough_to_explain else "C"
    write_json(RESULTS/"decision.json",dict(case=case,coordinate_and_implementation_passed=passed,
               observation_quality_contributes=bool(enough_to_explain),
               diagnostic_rule="On the full physical graph, check whether the objective decreases below both the noisy and reference scores on every trajectory and whether mean reference-relative translation errors increase on observed edges and at RPE k=5. This is a retrospective diagnostic, never a filter.",
               recovered_history=checks, summary=groups, render=render, historical_solve_rerun=False, test_access=False))
    make_plots(edge,effects,graph,component)
    report(case,checks,edge,stats,overall,comparison,groups,render,graph,effects)


def report(case,checks,edge,stats,overall,comparison,groups,render,graph,effects):
    sy=read(RESULTS/"synthetic_graph_recovery.json")
    obs=overall["full",0]
    txt=["# Step11C 位姿图因子与坐标审计","",
         f"**判定 {case}。** "+
         ("坐标约定、求解和评分可复核，现有 RGB-D 观测质量不足以支撑继续扩大当前 PGO 实验。" if case=="B" else
          "坐标或实现检查未通过。" if case=="A" else "未发现明确的坐标、实现或观测判据异常。"),"",
         "## 坐标与实现","",
         "存储的是 OpenCV 相机到世界的 T_c2w。PnP 把 j 相机的三维点投到 i 图像，返回 i←j 坐标变换。"
         "因此 Z_ij = T_i⁻¹T_j。Step7 与 Step11B 都用 Log(Z_obs⁻¹ T_i⁻¹T_j)。DeepLie 按 Step9 取世界左作用 T_i Z_obs T_i⁻¹，"
         "MLP 使用右相对运动。位姿更新为 T @ Exp([ρ,φ])，ρ 为米制平移切量，φ 为弧度旋转切量。","",
         f"合成正、反向精确运动边的最大恢复误差分别为 "
         f"{sy['solver']['forward']['translation_max_m']:.2g} m / {sy['solver']['forward']['rotation_max_deg']:.2g}° 和 "
         f"{sy['solver']['reverse']['translation_max_m']:.2g} m / {sy['solver']['reverse']['rotation_max_deg']:.2g}°。"
         f"已知扰动的有符号残差最大偏差为 {sy['direction_max_error']:.2g}。"
         "合成 PnP 用两端像素投影验证方向，GT 精确边测试独立于真实观测。","",
         f"复算 {checks['poses_reproduced']} 条历史 ATE/RPE 记录，最大差为 {checks['historical_metric_max_abs']:.2g}。"
         f"初末目标函数最大差为 {checks['historical_cost_max_abs']:.2g}。固定 anchor 和孤立节点变动数 "
         f"{checks['anchor_or_isolated_changes']}，拓扑及长边因子分配不符数 "
         f"{checks['topology_mismatches']} / {checks['factor_assignment_mismatches']}。","",
         "## 真实 RGB-D 观测","",
         f"完整图使用 {obs['unique_edges']} 条独立 VAL 观测。以 Log(Z_gt⁻¹ Z_obs) 计，"
         f"平移和旋转误差中位数为 {obs['translation_m_median']*1000:.1f} mm / {obs['rotation_deg_median']:.2f}°，"
         f"P95 为 {obs['translation_m_p95']*1000:.1f} mm / {obs['rotation_deg_p95']:.2f}°。"
         f"反向对照中位数为 {obs['inverted_control_translation_m_median']*1000:.1f} mm / "
         f"{obs['inverted_control_rotation_deg_median']:.2f}°。此反向对照只用于诊断。","",
         "| offset | 边数 | 平移中位 / P95 (mm) | 旋转中位 / P95 (°) |","|---|---:|---:|---:|"]
    for k in (1,2,3):
        r=overall["full",k]
        txt.append(f"| {k} | {r['unique_edges']} | {r['translation_m_median']*1000:.1f} / {r['translation_m_p95']*1000:.1f} | "
                   f"{r['rotation_deg_median']:.2f} / {r['rotation_deg_p95']:.2f} |")
    scene_tracks=[x for x in stats if x["condition"]=="full" and x["track"]!="ALL" and x["offset"]==0]
    severe=sorted(scene_tracks,key=lambda x:x["translation_m_median"])[-3:][::-1]
    txt+=["","按每条轨迹的平移误差中位数排序，前三条为 "+"、".join(
          f"{r['scene']}/{r['track']}（{r['translation_m_median']*1000:.1f} mm，{r['unique_edges']} 边）" for r in severe)+"。"]
    full=[r for r in edge if r["condition"]=="full"]
    txt += ["", "横向和旋转分量的符号随场景变化。终点相机的 ρz 中位数在三场景均为正，"
            "其中 office_2 的方向偏差更突出。观测误差随 offset 的中位数上升，尾部并非严格单调。"]
    txt += ["","有符号分量按边终点相机坐标表达。下表用于检查跨场景方向是否一致，"
            "由于同轨迹边共享帧，比例只作描述性统计。","",
            "| 场景 | ρx / ρy / ρz 中位 (mm) | φx / φy / φz 中位 (°) |","|---|---:|---:|"]
    for scene in ("office_2","office_3","office_4"):
        rr=next(r for r in stats if r["scene"]==scene and r["condition"]=="full" and r["track"]=="ALL" and r["offset"]==0)
        sign=[rr[k+"_signed_median"]*(1000 if i<3 else 1) for i,k in enumerate(MOTION)]
        txt.append(f"| {scene} | "+" / ".join(f"{x:+.2f}" for x in sign[:3])+" | "+" / ".join(f"{x:+.2f}" for x in sign[3:])+" |")
    optimized_deeplie = [v for v in comparison if v["condition"]=="full" and v["method"]==METHODS[-1] and v["stage"]=="optimized"]
    phys = sum(v.get("SE3_huber_cost",0.) for v in optimized_deeplie)/sum(v["physical_edges"] for v in optimized_deeplie)
    latent = sum(v.get("C1_huber_cost",0.) for v in optimized_deeplie)/sum(v["latent_edges"] for v in optimized_deeplie)
    balance = f"DeepLie 完整图的最终稳健代价按边平均，物理块 {phys:.3f}、隐空间块 {latent:.3f}。"
    cov=correlation([r["reprojection_rmse_px"] for r in full],[r["translation_m"] for r in full])
    txt+=["",f"PnP 内点重投影 RMSE 与真实平移误差的 Spearman ρ 为 {cov:+.3f}。内点像素拟合分数单独不足以衡量真实运动误差。","",
          "## 目标函数、连通性和真实误差","",
          "| 方法 | 条件 | 目标下降 / 总数 | 最终目标低于 GT / 总数 | 平移 ATE 增量 (mm) | 旋转 ATE 增量 (°) | 最大分量比例 |",
          "|---|---|---:|---:|---:|---:|---:|"]
    for r in groups:
        txt.append(f"| {LABELS[r['method']]} | {r['condition']} | {r['with_objective_decrease']}/{r['solves']} | "
                   f"{r['optimized_below_gt_objective']}/{r['solves']} | {r['delta_ATE0_'+T]*1000:+.1f} | "
                   f"{r['delta_ATE0_'+R]:+.2f} | {r['mean_largest_fraction']:.1%} |")
    a=next(r for r in groups if r["condition"]=="full" and r["method"]==METHODS[0])
    b=next(r for r in groups if r["condition"]=="sparse" and r["method"]==METHODS[-1])
    v=[r for r in comparison if r["condition"]=="full" and r["method"]==METHODS[0]]
    def mean(stage,key):
        return np.mean([r[key] for r in v if r["stage"]==stage])
    txt+=["",f"完整 SE(3) 图平均目标由 {a['objective_noisy']:.3f} 降到 {a['objective_optimized']:.3f}，"
          f"GT 代入同一目标为 {a['objective_gt']:.3f}。在同一批观测边上，"
          f"平均平移残差相对 RGB-D 从 {mean('noisy','edge_obs_'+T)*1000:.1f} 降至 {mean('optimized','edge_obs_'+T)*1000:.1f} mm，"
          f"相对真实运动却从 {mean('noisy','edge_gt_'+T)*1000:.1f} 升至 {mean('optimized','edge_gt_'+T)*1000:.1f} mm。"
          "GT 评分位姿未受历史固定 anchor 约束，故 GT 目标是诊断参照。"
          "边尺度按 TRAIN 标定，CSV 保留各类因子的稳健代价和饱和比例，数值可用于判断因子贡献，"
          "无法由事后结果单独识别权重、拓扑或 anchor 的因果效应。" + balance,"",
          "下表按同一批有 k=5 配对的轨迹比较三个范围，使用原始时间索引。最大分量采用同一刚体对齐协议。","",
          "| 方法 | 条件 | 可配对轨迹 | k=5 平移 RPE 全轨迹 / 最大分量 / 有边节点 (mm) |",
          "|---|---|---:|---:|"]
    for r in groups:
        txt.append(f"| {LABELS[r['method']]} | {r['condition']} | {r['matched_component_rpe5_trajectories']} | "+
                   " / ".join(f"{x*1000:.1f}" for x in r["matched_component_rpe5_translation_means_m"])+" |")
    fully_connected=[r for r in graph if r["method"]==METHODS[0] and r["condition"]=="full" and r["components"]==1]
    connectivity={(r["scene"],r["seed"],r["track"]):r["components"] for r in graph
                  if r["method"]==METHODS[0] and r["condition"]=="full"}
    txt += ["", "| 完整 SE(3) 图的拓扑 | 轨迹–种子数 | 平移 ATE 平均变化 (mm) | k=5 平移 RPE 平均变化 (mm) | 观测端点真实平移 RMSE 平均变化 (mm) |",
            "|---|---:|---:|---:|---:|"]
    for complete, label in ((True,"连通"),(False,"不连通")):
        rr=[r for r in effects if r["method"]==METHODS[0] and r["condition"]=="full" and
            (connectivity[r["scene"],r["seed"],r["track"]]==1)==complete]
        txt.append(f"| {label} | {len(rr)} | " +
                   " | ".join(f"{np.mean([r['delta_'+key] for r in rr])*1000:+.1f}" for key in
                              ("ATE0_"+T,"RPE5_"+T,"edge_gt_"+T))+" |")
    txt += ["","以上是按现有图拓扑分组的关联。两组由不同的轨迹构成，分组差值不能当作连通性的净因果效应。"]
    txt+=["",f"完整 SE(3) 图覆盖全部 15 节点且连通的轨迹有 {len(fully_connected)//3}/9 条。"
          f"稀疏 DeepLie 最大分量均值覆盖 {b['mean_largest_fraction']:.1%} 的节点。"
          f"完整 SE(3) 的轨迹对齐旋转角中位数为 {a['median_alignment_rotation_deg']:.1f}°，"
          f"对齐后的旋转 ATE 平均增量为 {a['delta_ATE0_'+R]:+.2f}°，"
          f"未对齐增量为 {a['delta_unaligned_ATE0_'+R]:+.2f}°。短轨迹位置主轴造成的对齐敏感性需要结合未对齐指标和 RPE 解读。","",
          "## 冻结高斯渲染","",
          "| 方法 | 条件 | ΔPSNR (dB) | ΔSSIM | ΔLPIPS |","|---|---|---:|---:|---:|"]
    rd={(v["condition"],v["method"],v["metric"]):v for v in render}
    for c in CONDITIONS:
        for m in (METHODS[0],METHODS[-1]):
            txt.append(f"| {LABELS[m]} | {c} | " + " | ".join(
                 f"{rd[c,m,k]['mean_delta']:+.5f} ({rd[c,m,k]['improvement_count']}/9 改善)" for k in ("PSNR","SSIM","LPIPS"))+" |")
    txt+=["","渲染复核对照历史 CSV 和逐单元记录，沿用未对齐相机与各单元同一个冻结 G1 高斯。","",
          "## 决策",""]
    if case=="B":
        txt.append("停止扩展当前 PGO 方案。若继续探索，只检验 DeepLie 能否给物理长边提供可靠性评分，不用它替代物理运动边。")
    elif case=="C":
        txt.append("保留 DeepLie 多步运动表示结果，停止 PGO 扩展。")
    else:
        txt.append("先定位未通过的实现检查。")
    txt.append("本轮只有合成图运行求解器。真实数据上的 GT 仅用于事后诊断，历史图、权重和 checkpoint 原样保留，TEST 未访问。")
    (RESULTS/"diagnosis.md").write_text("\n".join(txt)+"\n")
