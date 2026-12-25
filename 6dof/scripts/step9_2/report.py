"""Summarize the completed cells, keeping estimates and oracle renders distinct."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from formal import FIGURES, METHODS, OUTPUTS, RESULTS, read
from plots import make_figures

POSE_KEYS = ("translation_rmse_m", "rotation_geodesic_rmse_deg", "translation_mae_m", "rotation_geodesic_mae_deg")
RENDER_KEYS = ("PSNR", "SSIM", "LPIPS")
MODES = ("gt_camera", "estimated_camera")
CONTRASTS = (("C1", "G1"), ("C1", "MLP"), ("MLP", "G1"))
PRIMARY = POSE_KEYS[:2]


def table(path, records):
    fields = list(dict.fromkeys(key for row in records for key in row))
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    temp.replace(path)


def json_file(path, value):
    import json
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def collect(cells):
    priors, calibration, pose, render, latent, efficiency = [], [], [], [], [], []
    values = {}
    complete = []
    for cell in cells:
        scene, seed = cell["scene"], cell["seed"]
        folder = RESULTS / scene / f"seed{seed}"
        if not (folder / "completion.json").is_file():
            continue
        if read(folder / "completion.json")["methods"] != list(METHODS):
            raise ValueError(f"Incomplete group manifest: {folder}")
        complete.append(cell)
        weight = read(folder / "calibration.json")
        for name, entry, factor in (("geo", weight["geo"], weight["lambda_geo"]),
                                    *[(method, weight["latent"][method], weight["latent"][method]["lambda_latent"])
                                      for method in ("C1", "MLP")]):
            calibration.append(dict(**cell, term=name, calibrated_weight=factor,
                                    gradient_fraction=factor * entry["l2"] / weight["photo_median_l2"],
                                    photo_gradient_median_l2=weight["photo_median_l2"],
                                    **{k: v for k, v in entry.items() if k != "lambda_latent"}))
        for method in ("C1", "MLP"):
            summary = read(folder / f"{method}_prior_summary.json")
            final = summary["curve"][-1]
            assert summary["steps"] == 5000 and len(summary["checkpoint_hashes"]) == 21
            efficiency.append(dict(**cell, method=method, stage="pretraining", seconds=summary["seconds"],
                                   CUDA_peak_MiB=summary["CUDA_peak_MiB"], gpu=summary.get("visible_gpu", "0")))
            for row in summary["curve"]:
                priors.append(dict(**cell, method=method, step=row["step"], **row["latent"],
                                   **{f"val_k{k}_normalized_rmse": value for k, value in
                                      row["val_window_macro_L2_RMSE_per_TRAIN_centered_L2_RMS"].items()},
                                   historical_collapse_flag=summary["historical_collapse_flag"] if row["step"] == 5000 else None))
            for split in ("train", "val"):
                jac = final[f"{split}_jacobian"]
                latent.append(dict(**cell, method=method, partition=split, k=None,
                                   centered_L2_rms=final["latent"][f"{split}_centered_L2_rms"],
                                   rms_per_coordinate=final["latent"][f"{split}_rms_per_coordinate"],
                                   effective_rank=final["latent"][f"{split}_effective_rank"],
                                   **jac))
            for k, raw in final["val_window_macro_L2_RMSE"].items():
                latent.append(dict(**cell, method=method, partition="val", k=int(k), raw_L2_RMSE=raw,
                                   normalized_L2_RMSE=final["val_window_macro_L2_RMSE_per_TRAIN_centered_L2_RMS"][k],
                                   **final["group_consistency"].get(k, {})))
        for method in METHODS:
            rep = folder / method
            done = read(rep / "completion.json")
            train_poses = read(rep / "train_pose.json")
            val = read(rep / "val_evaluation.json")
            assert done["training"]["selected_step"] == 3000 and done["val_steps"] == 300
            assert set(val["rendering"]) == set(MODES)
            scores = {}
            for stage, group in (("final", train_poses["final"]), ("noisy", train_poses["noisy"])):
                for p in group:
                    pose.append(dict(**cell, method=method, stage=stage, **p))
                    if stage == "final":
                        tag = "train_ATE" if p["offset"] == 0 else f"train_RPE_k{p['offset']}"
                        scores.update({(tag, k): p[k] for k in POSE_KEYS})
            for stage, metrics in (("noisy", val["pose_initial"]), ("final", val["pose_estimated"])):
                pose.append(dict(**cell, method=method, stage=stage, metric_scope="val_same_world_pose",
                                 offset=0, frames_or_pairs=45, **metrics))
                if stage == "final":
                    scores.update({("val_pose", k): metrics[k] for k in POSE_KEYS})
            for mode in MODES:
                assert val["rendering"][mode]["camera_mode"] == mode
                metrics = val["rendering"][mode]["mean"]
                render.append(dict(**cell, method=method, mode=mode,
                                   **{k: metrics[k] for k in (*RENDER_KEYS, "render_loss")}))
                scores.update({(mode, k): metrics[k] for k in RENDER_KEYS})
            values[(scene, seed, method)] = scores
            efficiency.extend([dict(**cell, method=method, stage="3dgs", seconds=done["training"]["seconds"],
                                    CUDA_peak_MiB=done["training_peak_MiB"], gpu=done.get("visible_gpu", "0")),
                               dict(**cell, method=method, stage="val_pose", seconds=done["val_seconds"],
                                    CUDA_peak_MiB=done["val_pose_peak_MiB"], gpu=done.get("visible_gpu", "0"))])
    return complete, dict(prior_pretraining_metrics=priors, gradient_calibration_all_cells=calibration,
                          pose_metrics=pose, render_metrics=render, latent_geometry_metrics=latent,
                          efficiency_metrics=efficiency), values


def comparisons(cells, values):
    records = []
    for cell in cells:
        scene, seed = cell["scene"], cell["seed"]
        for method, control in CONTRASTS:
            target, base = values[(scene, seed, method)], values[(scene, seed, control)]
            assert target.keys() == base.keys()
            for (scope, metric), estimate in target.items():
                baseline = base[scope, metric]
                sign = 1 if metric in {"PSNR", "SSIM"} else -1
                gain = (estimate - baseline) * sign
                records.append(dict(**cell, contrast=f"{method}_vs_{control}", scope=scope, metric=metric,
                                    method_value=estimate, control_value=baseline, benefit=gain,
                                    relative_benefit_percent=100 * gain / abs(baseline) if baseline else None))
    return records


def summarize(records, group=None):
    groups = defaultdict(list)
    for row in records:
        keys = ("contrast", "scope", "metric")
        if group:
            keys = (group, *keys)
        groups[tuple(row[k] for k in keys)].append(row)
    summaries = []
    for index, items in groups.items():
        benefits = np.array([r["benefit"] for r in items])
        n = len(benefits)
        summaries.append(dict(zip(keys, index), n=n, mean_benefit=float(benefits.mean()),
                              mean_method_value=float(np.mean([r["method_value"] for r in items])),
                              mean_control_value=float(np.mean([r["control_value"] for r in items])),
                              median_benefit=float(np.median(benefits)),
                              sample_sd_benefit=float(benefits.std(ddof=1)) if n > 1 else None,
                              minimum=float(benefits.min()), maximum=float(benefits.max()),
                              wins=int(np.sum(benefits > 0)), ties=int(np.sum(benefits == 0)),
                              losses=int(np.sum(benefits < 0))))
    return summaries


def support(overall, scenes, seeds, contrast):
    def primary(rows):
        return [r for r in rows if r["scope"] == "val_pose" and r["contrast"] == contrast and r["metric"] in PRIMARY]
    return dict(
        both_VAL_RMSE_majority_and_mean_positive_when_pooled=all(
            r["mean_benefit"] > 0 and r["wins"] > r["n"] / 2 for r in primary(overall)),
        both_VAL_RMSE_positive_in_each_scene_mean=all(r["mean_benefit"] > 0 for r in primary(scenes)),
        both_VAL_RMSE_positive_in_each_seed_mean=all(r["mean_benefit"] > 0 for r in primary(seeds)),
    )


def diagnosis(complete, tables, aggregate, scene, seed, criteria):
    n = len(complete)
    final = n == 9
    text = ["# Step9-2 DeepLie 与 MLP 正式对照", "",
            f"已完成 {n}/9 个配对单元，共 {3*n} 次 3DGS 正式训练。"
            "每个先验训练 5000 步，每组 3DGS 训练 3000 步并使用固定最终 checkpoint。"
            "VAL 位姿由冻结高斯、独立 VAL RGB-D 观测和受控噪声初值估计 300 步。"
            "GT 相机渲染与估计相机渲染分别统计。每个单元的 GT 只用于允许的监督、受控初始化和评分。", "",
            "## 配对位姿差异", "",
            "表中收益为对照误差减去方法误差，正值表示改善。完整九组中，每个场景和每个种子各包含三个配对单元。",
            "主判断同时查看独立 VAL 的平移与旋转 RMSE、单元胜负及分场景和分种子的均值方向。结果是描述性的，"
            "每个场景的三个种子共享同一数据和运动图，九个单元不视为九个独立场景。", "",
            "| 对照 | 指标 | 平均收益 | 中位收益 | 胜/平/负 |", "| --- | --- | ---: | ---: | ---: |"]
    for contrast, control in CONTRASTS:
        for key, label in zip(PRIMARY, ("平移 RMSE (m)", "旋转 RMSE (°)")):
            found = next(r for r in aggregate if r["contrast"] == f"{contrast}_vs_{control}"
                         and r["scope"] == "val_pose" and r["metric"] == key)
            text.append(f"| {contrast} vs {control} | {label} | {found['mean_benefit']:+.6f} | "
                        f"{found['median_benefit']:+.6f} | {found['wins']}/{found['ties']}/{found['losses']} |")
    text += ["", "### C1 相对 MLP 的分层收益", "",
             "| 分层 | 平移 RMSE 收益 (m) | 旋转 RMSE 收益 (°) |", "| --- | ---: | ---: |"]
    for name, groups in (("scene", scene), ("seed", seed)):
        by_value = defaultdict(dict)
        for row in groups:
            if row["contrast"] == "C1_vs_MLP" and row["scope"] == "val_pose" and row["metric"] in PRIMARY:
                by_value[row[name]][row["metric"]] = row["mean_benefit"]
        for key, group in by_value.items():
            text.append(f"| {key} | {group[PRIMARY[0]]:+.6f} | {group[PRIMARY[1]]:+.6f} |")
    text += ["", "## 渲染与隐空间", "",
             "| 相机模式 | 方法 | PSNR | SSIM | LPIPS |", "| --- | --- | ---: | ---: | ---: |"]
    for mode in MODES:
        for method in METHODS:
            items = [r for r in tables["render_metrics"] if r["mode"] == mode and r["method"] == method]
            values = [np.mean([r[m] for r in items]) for m in RENDER_KEYS]
            text.append(f"| {mode} | {method} | {values[0]:.4f} | {values[1]:.5f} | {values[2]:.5f} |")
    text += ["", "表中的渲染分数是所有已完成单元的等权平均。组合一致性比较连续应用增量与一次应用合成运动的隐变量差异，"
             "恒等一致性比较零运动下的输出与起始隐变量。C1 的结构本身给出这两项性质，"
             "它们在数值上的成立不能单独证明下游位姿收益。", "",
             "| 方法 | k=3 VAL 归一化 RMSE | k=5 VAL 归一化 RMSE | k=5 组合差异 L2 RMSE | VAL 最小 Jacobian 秩 |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for m in ("C1", "MLP"):
        rows = [r for r in tables["latent_geometry_metrics"] if r["method"] == m and r["partition"] == "val"]
        horizons = {k: [r for r in rows if r["k"] == k] for k in (3, 5)}
        a, b = (np.mean([r["normalized_L2_RMSE"] for r in horizons[k]]) for k in (3, 5))
        consistency = np.mean([r["recursive_vs_composed_L2_RMSE"] for r in horizons[5]])
        rank = min(r["min_rank"] for r in rows if r["k"] is None)
        text.append(f"| {m} | {a:.6f} | {b:.6f} | {consistency:.7g} | {rank} |")
    text += ["", "## 效率", "", "第一单元在 GPU 0 顺序运行，后续单元在同型号 A100 内并行执行各方法，"
             "单元顺序固定。耗时和显存按阶段记录，耗时包含不同设备和共享负载的影响。", ""]
    for stage in ("pretraining", "3dgs", "val_pose"):
        for method in METHODS:
            rows = [r for r in tables["efficiency_metrics"] if r["stage"] == stage and r["method"] == method]
            if rows:
                text.append(f"- {method} {stage} 中位耗时 {np.median([r['seconds'] for r in rows]):.2f} 秒，"
                            f"最大 PyTorch CUDA 分配峰值 {max(r['CUDA_peak_MiB'] for r in rows):.2f} MiB。")
    text += ["", "## 科研判断", ""]
    if not final:
        text.append("本报告仅包含已完成的单元。跨场景和跨种子结论待九组完成后给出。")
    else:
        for contrast, criteria_row in criteria.items():
            verdict = "跨单元、场景和种子的方向均支持" if all(criteria_row.values()) else "部分或全部稳定性条件未满足"
            a, b, c = ("通过" if x else "未通过" for x in criteria_row.values())
            text.append(f"- {contrast} {verdict}。两项 VAL RMSE 的总体均值与多数胜出条件{a}，"
                        f"三场景均值条件{b}，三种子均值条件{c}。")
        if all(criteria["C1_vs_G1"].values()) and all(criteria["C1_vs_MLP"].values()):
            text.append("九组对照支持继续研究显式群作用作为论文主要创新。外推范围限于三个新场景内各自的独立 VAL 轨迹。")
        else:
            text.append("这组结果尚不足以把额外的下游位姿收益归因于显式李群结构。"
                        "组合一致性可作为结构验证，论文中的端到端优越性仍需位姿对照支持。")
        lookup = {(r["contrast"], r["scope"], r["metric"]): r for r in aggregate}
        for control in ("G1", "MLP"):
            contrast = f"C1_vs_{control}"
            train_t = lookup[contrast, "train_ATE", PRIMARY[0]]["mean_benefit"] * 1000
            val_t = lookup[contrast, "val_pose", PRIMARY[0]]["mean_benefit"] * 1000
            val_r = lookup[contrast, "val_pose", PRIMARY[1]]["mean_benefit"]
            oracle = lookup[contrast, "gt_camera", "PSNR"]["mean_benefit"]
            end_to_end = lookup[contrast, "estimated_camera", "PSNR"]["mean_benefit"]
            text.append(f"- C1 相对 {control} 的平均 TRAIN 平移 ATE 收益为 {train_t:+.3f} mm，"
                        f"独立 VAL 平移与旋转 RMSE 收益为 {val_t:+.3f} mm 和 {val_r:+.4f}°。"
                        f"GT 相机与估计相机的 PSNR 收益分别为 {oracle:+.4f} dB 和 {end_to_end:+.4f} dB。")
        text.append("所有九个单元均纳入统计。正式实验完成后停止。")
    text += ["", "原始 RGB-D 与模型 checkpoint 保留在 A100。TEST 未访问。", ""]
    return "\n".join(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--complete", action="store_true", help="Require all nine cells")
    parser.add_argument("--through-scene", help="Report a prefix even if the runner has advanced")
    args = parser.parse_args()
    cells = read(RESULTS / "execution_protocol.json")["formal_cells"]
    if args.through_scene:
        end = max(k for k, cell in enumerate(cells) if cell["scene"] == args.through_scene)
        cells = cells[:end+1]
    complete, tables, values = collect(cells)
    if not complete or len(complete) != len(cells) or (args.complete and len(complete) != 9):
        raise ValueError(f"Expected requested prefix complete, found {len(complete)}/{len(cells)}")
    pairs = comparisons(complete, values)
    overall, by_scene, by_seed = (summarize(pairs, group) for group in (None, "scene", "seed"))
    criteria = {f"{m}_vs_{c}": support(overall, by_scene, by_seed, f"{m}_vs_{c}") for m, c in CONTRASTS}
    for name, rows in dict(**tables, paired_comparison=pairs, scene_summary=by_scene, seed_summary=by_seed).items():
        table(RESULTS / f"{name}.csv", rows)
    final = len(complete) == 9
    json_file(RESULTS / "statistical_summary.json", dict(completed_cells=complete,
              inference="Paired descriptive estimates per scene/seed; positive benefit always favors the named method.",
              overall=overall, scene=by_scene, seed=by_seed, stability_checks=criteria if final else None))
    supported = final and all(criteria["C1_vs_G1"].values()) and all(criteria["C1_vs_MLP"].values())
    json_file(RESULTS / "decision.json", dict(status="COMPLETE" if final else "IN_PROGRESS", cells_completed=len(complete),
              supports_additional_downstream_group_structure_benefit=supported if final else None,
              tests_accessed=False, automatic_followup=False))
    (RESULTS / "diagnosis.md").write_text(diagnosis(complete, tables, overall, by_scene, by_seed, criteria))
    make_figures(FIGURES, OUTPUTS, RESULTS, complete, tables, pairs)


if __name__ == "__main__":
    main()
