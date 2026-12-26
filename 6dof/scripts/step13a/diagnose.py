"""Write the final seven-scene scientific comparison from measured results."""
import argparse
from pathlib import Path
import statistics

from pose_metrics import METHODS, RPE_HORIZONS
from preflight import SCENES
from publish import csv_rows, write_json

LOCALIZATION = ("median_translation_cm", "median_rotation_deg")
ACCURACY = ("accuracy_5cm_5deg_pct", "accuracy_2cm_2deg_pct")
RENDER = ("PSNR", "SSIM", "LPIPS")
ATE = ("ATE_translation_rmse_m", "ATE_rotation_rmse_deg")


def mean(rows, key):
    return statistics.fmean(float(row[key]) for row in rows)


def comparison(poses, renders, trajectories, target, control):
    better, worse, mixed = [], [], []
    result = {}
    for key in LOCALIZATION + ACCURACY + ATE:
        result[key] = statistics.fmean(
            float(poses[s, target][key]) - float(poses[s, control][key]) for s in SCENES
        )
    for scene in SCENES:
        delta = [float(poses[scene, target][k]) - float(poses[scene, control][k])
                 for k in LOCALIZATION]
        group = better if all(x < 0 for x in delta) else worse if all(x > 0 for x in delta) else mixed
        group.append(scene)
    for k in RPE_HORIZONS:
        for units in ("translation_rmse_m", "rotation_rmse_deg"):
            key = f"RPE_k{k}_{units}"
            per_scene = []
            for scene in SCENES:
                rows = [row for row in trajectories if row["scene"] == scene and row.get(key)]
                x = mean([row for row in rows if row["method"] == target], key)
                y = mean([row for row in rows if row["method"] == control], key)
                per_scene.append(x - y)
            result[key] = statistics.fmean(per_scene)
    for key in RENDER:
        result[key] = statistics.fmean(
            float(renders[s, target][key]) - float(renders[s, control][key]) for s in SCENES
        )
    return {"candidate": target, "control": control, "both_localization_medians_improve": better,
            "both_localization_medians_worsen": worse, "mixed_or_tied": mixed, "macro_deltas": result}


def conclusion(comparison_row):
    delta = comparison_row["macro_deltas"]
    count = len(comparison_row["both_localization_medians_improve"])
    if all(delta[k] < 0 for k in LOCALIZATION) and count >= 4:
        return "两个定位中位数的场景宏平均均改善，且多数场景同步改善"
    if all(delta[k] < 0 for k in LOCALIZATION):
        return "两个定位中位数的场景宏平均均改善，跨场景同时改善的证据有限"
    if all(delta[k] >= 0 for k in LOCALIZATION):
        return "两个定位中位数的场景宏平均均未改善"
    return "平移和旋转的场景宏平均方向不一致"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    poses = {(r["scene"], r["method"]): r for r in csv_rows(out / "pose_metrics_by_scene.csv")}
    renders = {(r["scene"], r["method"]): r for r in csv_rows(out / "rendering_metrics.csv")}
    traj = csv_rows(out / "trajectory_ate_rpe.csv")
    priors = csv_rows(out / "prior_test_endpoint_metrics.csv")
    for scene in SCENES:
        for method in METHODS:
            if (scene, method) not in poses or (scene, method) not in renders:
                raise ValueError(f"Incomplete paired results: {scene}/{method}")
    by_method = {r["method"]: r for r in csv_rows(out / "pose_metrics_summary.csv")}
    pairs = {control: comparison(poses, renders, traj, "B4", control)
             for control in ("B1", "B2", "B3")}
    endpoint = {
        str(k): {metric: {
            method: mean([r for r in priors if int(r["k"]) == k and r["method"] == method], metric)
            for method in ("D0", "D1")
        } for metric in ("raw_L2_rmse", "normalized_by_train_latent_rms")} for k in (1, 2, 3, 5, 8, 10)
    }
    sign_support = {}
    for control, pair in pairs.items():
        d = pair["macro_deltas"]
        sign_support[control] = all(d[k] < 0 for k in LOCALIZATION) and len(
            pair["both_localization_medians_improve"]
        ) >= 4
    d1 = pairs["B1"]["macro_deltas"]
    rendering_improvements = sum((d1["PSNR"] > 0, d1["SSIM"] > 0, d1["LPIPS"] < 0))
    step13a_support = (
        all(sign_support.values()) and all(d1[k] >= 0 for k in ACCURACY)
        and any(d1[k] > 0 for k in ACCURACY) and all(d1[k] <= 0 for k in ATE)
        and rendering_improvements >= 2
    )
    frame_count = sum(int(poses[s, "B1"]["frames"]) for s in SCENES)
    pnp_successes = sum(int(row["pnp_successful_frames"])
                        for row in csv_rows(out / "gscpr_baseline_metrics.csv") if row["method"] == "B1")
    baseline = {"official_pipeline_completed": True, "scenes": len(SCENES), "frames": frame_count,
                "pnp_successful_frames": pnp_successes,
                "published_5cm_5deg_pct": 94.2, "published_2cm_2deg_pct": 76.5,
                "measured_5cm_5deg_pct": float(by_method["B1"]["accuracy_5cm_5deg_pct"]),
                "measured_2cm_2deg_pct": float(by_method["B1"]["accuracy_2cm_2deg_pct"])}
    write_json(out / "decision.json", {
        "status": "COMPLETE", "baseline": baseline, "comparisons_B4_minus_control": pairs,
        "frozen_prior_test_endpoint_macro": endpoint,
        "paper_application_support_under_this_protocol": step13a_support,
    })
    lines = [
        "# Step13A 7-Scenes GS-CPR 时序优化",
        "",
        f"官方 DFNet 和 GS-CPR 流程完成七个场景、{frame_count:,} 帧，PnP 成功 {pnp_successes:,} 帧。使用原始 TRAIN/TEST 划分、GS-CPR SfM PGT 坐标、作者发布的冻结 Scaffold-GS 和 MASt3R。参考位姿只用于最终评分和 PGT 相机渲染。正式结果采用固定终点，轨迹评分使用原始参考坐标系。",
        "",
        "每个场景用相同的配对随机初始化训练 D0 和 D1，各 5000 步。三种时序因子的权重只在 TRAIN 上标定，加权后的中位梯度范数对齐到一元观测梯度的 10%。正式时序优化逐序列执行，各用 300 步。GS-CPR 在 A100 上使用 PyTorch 2.5.1+cu121，DeepLie 使用原项目的 PyTorch 2.2.2+cu121。",
        "",
        "## 位姿精度",
        "",
        "| 方法 | 平移中位数/cm | 旋转中位数/° | 5cm/5°/% | 2cm/2°/% | ATE 平移/m | ATE 旋转/° |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m, label in zip(METHODS, ("B0 DFNet", "B1 GS-CPR", "B2 + SE(3)", "B3 + D0", "B4 + D1")):
        row = by_method[m]
        results = " | ".join(f"{float(row[k]):.4f}" for k in (*LOCALIZATION, *ACCURACY, *ATE))
        lines.append(f"| {label} | {results} |")
    lines.extend([
        "",
        f"本轮 B1 的两档准确率为 {baseline['measured_5cm_5deg_pct']:.2f}% 和 {baseline['measured_2cm_2deg_pct']:.2f}%。任务引用的公开结果为 94.2% 和 76.5%。表中数值由本轮逐帧输出计算，按七个场景等权汇总。",
        "",
        "## D1 与三组对照",
        "",
        "| 对照 | 平移中位数差/cm | 旋转中位数差/° | 5cm/5°差/百分点 | 2cm/2°差/百分点 | 平移旋转同时改善的场景 |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ])
    for control, row in pairs.items():
        d = row["macro_deltas"]
        better = "、".join(row["both_localization_medians_improve"]) or "无"
        lines.append(f"| {control} | {d[LOCALIZATION[0]]:+.5f} | {d[LOCALIZATION[1]]:+.5f} | "
                     f"{d[ACCURACY[0]]:+.3f} | {d[ACCURACY[1]]:+.3f} | {better} |")
    lines.extend(["", "差值统一为 B4 减去对照。", ""])
    for control, row in pairs.items():
        worse = "、".join(row["both_localization_medians_worsen"]) or "无"
        mixed = "、".join(row["mixed_or_tied"]) or "无"
        lines.append(f"- 相对 {control}，{conclusion(row)}。同步退化场景为 {worse}。方向混合或持平的场景为 {mixed}。")
    lines.extend([
        "",
        "## 轨迹和渲染",
        "",
        f"相对 B1，B4 的 ATE 差值为 {d1[ATE[0]]:+.5f} m 和 {d1[ATE[1]]:+.5f}°。"
        + "各跨度 RPE 的场景宏平均差值如下。",
        "",
        "| 帧跨度 | RPE 平移差/m | RPE 旋转差/° |",
        "| ---: | ---: | ---: |",
    ])
    for k in RPE_HORIZONS:
        lines.append(f"| {k} | {d1[f'RPE_k{k}_translation_rmse_m']:+.6f} | {d1[f'RPE_k{k}_rotation_rmse_deg']:+.6f} |")
    for control in ("B2", "B3"):
        d = pairs[control]["macro_deltas"]
        lines.extend(["", f"相对 {control}，B4 的 k=10 RPE 差值为 "
                      f"{d['RPE_k10_translation_rmse_m']:+.6f} m 和 "
                      f"{d['RPE_k10_rotation_rmse_deg']:+.6f}°。"])
    lines.extend([
        "",
        f"相同预定测试视角上，B4 相对 B1 的场景宏平均渲染差值为 PSNR {d1['PSNR']:+.4f} dB、SSIM {d1['SSIM']:+.5f}、LPIPS {d1['LPIPS']:+.5f}。每条测试序列按帧序位置等距选择五帧评估。PGT 相机渲染单独列在渲染表中。",
        "所有场景统一使用 FP64 计算原 11×11 高斯窗口 SSIM。Chess 已用存档的同批渲染图复核评分，以消除 FP32 局部方差计算导致的越界值。",
        "",
        "## 冻结先验和科研决策",
        "",
    ])
    for k in ("8", "10"):
        raw, normalized = endpoint[k]["raw_L2_rmse"], endpoint[k]["normalized_by_train_latent_rms"]
        lines.append(f"- k={k} 的 TEST 端点原始 RMSE，D0 为 {raw['D0']:.5f}，D1 为 {raw['D1']:.5f}。"
                     f"各自 TRAIN 尺度归一化后为 {normalized['D0']:.5f} 和 {normalized['D1']:.5f}。")
    if step13a_support:
        lines.extend(["", "七场景结果支持将此配置作为论文中的应用验证。结论限于固定种子、同场景 TRAIN PGT 先验和 DFNet 初始化协议。"])
    else:
        lines.extend(["", "本轮证据不足以将 GS-CPR + DeepLie 定为论文的主要下游改进方法。保留完整五组配对结果用于下游验证。"])
    lines.extend([
        "",
        "官方代码和数据来源参见 gscpr_commit_manifest.json。图中的查询图像和 PGT 轨迹是基于 Microsoft 7-Scenes 数据生成的对比图，按原许可用于非商业研究。"
        + "[Microsoft Research 数据许可](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/7-scenes-msr-la-dataset-7-scenes.rtf)。",
        "",
        "Microsoft 7-Scenes 引用 Shotton et al.，Scene Coordinate Regression Forests for Camera Relocalization in RGB-D Images，CVPR 2013。",
    ])
    (out / "diagnosis.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
