"""Build the scientific decision from the saved Step8 tables."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import ROOT, write_json


def load(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def span(values, digits=3):
    return f"{min(values):.{digits}f}–{max(values):.{digits}f}" if values else "暂无完整数据"


def explain(output, data, downstream, provenance):
    final = [row for row in downstream if row["comparison"] == "G3 vs G2"]
    cells = sorted({(row["scene"], int(row["prior_seed"])) for row in final})

    def index(filename, keys, predicate=lambda _: True):
        return {tuple(int(row[k]) if k == "seed" else row[k] for k in keys): row
                for row in data[filename] if "scene" in row and predicate(row)}

    def value(row, key):
        result = row.get(key)
        return float(result) if result not in (None, "") else None

    s = index("latent_scale_comparison.csv", ("scene", "seed", "method"))
    e = index("latent_residual_summary.csv", ("scene", "seed", "method", "condition"),
              lambda row: row["motion_category"] == "all")
    a = index("gradient_alignment.csv", ("scene", "seed", "scope", "first", "second"),
              lambda row: row["component"] == "all" and row.get("frame_id") in ("", None))
    w = index("gradient_component_comparison.csv", ("scene", "seed", "term", "component"),
              lambda row: row["scope"] == "step7_calibration_reference")
    d = index("optimization_stage_summary.csv", ("scene", "seed", "method"))
    p = index("pose_correction_summary.csv", ("scene", "seed", "method"),
              lambda row: row["stage"] == "selected")

    text = [
        "# Step8 · C1/C2 下游优化作用机制诊断", "",
        "C1 和 C2 用的是同一套 16 维位姿编码器和群作用。C2 在预训练时额外用 24 种坐标朝向增强。"
        "Step7 把冻结的编码器用作相机优化的先验，渲染仍由实际 SE(3) 相机位姿驱动。"
        "预训练关注跨步长和坐标系的运动关系，3DGS 要求先验在有光度损失和带误差的局部 RGB-D 边时，"
        "把物理相机推向更准确的位置。六组配对里，C2 没有稳定超过 C1。", "",
    ]
    gt_key, rgb_key = "gt_endpoints_gt_motion", "gt_endpoints_rgbd_motion"
    gt_higher = rgb_higher = sensitivity_higher = growth_higher = raw_rgb_lower = 0
    ratios, val_ratios, initial_w_ratio = [], [], []
    response_table = []
    edge_pairs = 0
    for cell in cells:
        if all((*cell, m) in s for m in ("C1", "C2")):
            ratios.append(value(s[(*cell, "C2")], "train_latent_rms") / value(s[(*cell, "C1")], "train_latent_rms"))
            val_ratios.append(value(s[(*cell, "C2")], "val_latent_rms") / value(s[(*cell, "C1")], "val_latent_rms"))
        if all((*cell, m, k) in e for m in ("C1", "C2") for k in (gt_key, rgb_key)):
            edge_pairs += 1
            gt1, gt2 = [value(e[(*cell, m, gt_key)], "normalized_l2_rms") for m in ("C1", "C2")]
            rgb1, rgb2 = [value(e[(*cell, m, rgb_key)], "normalized_l2_rms") for m in ("C1", "C2")]
            response1, response2 = [value(e[(*cell, m, rgb_key)], "observation_response_normalized_l2_rms") for m in ("C1", "C2")]
            gt_higher += gt2 > gt1
            rgb_higher += rgb2 > rgb1
            growth_higher += rgb2 - gt2 > rgb1 - gt1
            sensitivity_higher += response2 > response1
            raw_rgb_lower += value(e[(*cell, "C2", rgb_key)], "raw_l2_rms") < value(e[(*cell, "C1", rgb_key)], "raw_l2_rms")
            response_table.append(f"| {cell[0]}/{cell[1]} | {gt1:.4f} / {gt2:.4f} | {rgb1:.4f} / {rgb2:.4f} | {response1:.4f} / {response2:.4f} |")
        for method in ("C1", "C2"):
            row = w.get((*cell, method, "all"), {})
            ratio = value(row, "weighted_ratio_to_calibration_photo_full_norm")
            if ratio is not None:
                initial_w_ratio.append(100 * ratio)

    text.extend([
        f"在固定的真实端点上，C2 的历史归一化残差在 GT 运动条件下有 **{gt_higher}/{edge_pairs}** 组更高。"
        "这项差距在引入 RGB-D 观测误差前就已存在。"
        "初始的整组梯度方向和相机最终修正也没有发现普遍冲突或明显失衡。", "",
        "## 尺度和 RGB-D 观测", "",
        f"C2/C1 的 TRAIN RMS 比值为 **{span(ratios)}**，VAL 为 **{span(val_ratios)}**。"
        f"在固定 GT 端点、输入 RGB-D 运动时，C2 原始残差较低的单元为 **{raw_rgb_lower}/{edge_pairs}**，"
        f"归一化后较高的为 **{rgb_higher}/{edge_pairs}**。"
        "原始残差和 Step7 实际优化的归一化残差需要一起读。", "",
        "| 单元 | GT 运动归一化 RMS C1 / C2 | RGB-D 运动归一化 RMS C1 / C2 | 更换观测引起的向量变化 RMS C1 / C2 |",
        "|---|---:|---:|---:|", *response_table, "",
        f"更换运动输入后，直接衡量残差向量变化时，C2 在 **{sensitivity_higher}/{edge_pairs}** 组反应更大。"
        f"衡量总残差 RMS 的增加幅度时，C2 有 **{growth_higher}/{edge_pairs}** 组增幅更大。"
        "两者分别描述模型对输入改动的响应，以及该改动与已有表示误差叠加后的结果。"
        "这些结果不支持 C1/C2 在真实输入下接近、差距主要由观测误差引入的解释。", "",
    ])
    quality = data["rgbd_edge_quality_comparison.csv"]
    by_scene = {}
    for cell in cells:
        rows = {r["motion_category"]: int(r["n_edges"]) for r in quality
                if "scene" in r and (r["scene"], int(r["seed"]), r["method"]) == (*cell, "C1")}
        if rows:
            by_scene[cell[0]] = {key: rows.get(key, 0) for key in ("translation", "rotation", "coupled")}
    for scene, counts in by_scene.items():
        text.append(f"- {scene} 的平移主导、旋转主导、耦合边分别为 "
                    f"{counts['translation']}、{counts['rotation']}、{counts['coupled']} 条。")
    if by_scene and not any(r["rotation"] for r in by_scene.values()):
        text.append("两场景都没有独立的旋转主导样本，现有边不足以推断纯旋转敏感性。")
    text.extend(["", "观测质量表同时报告 PnP 内点数、内点率、重投影误差和相对 GT 的运动误差。"
                 "相关系数只描述同组边的关联。端点还使用共享噪声位姿及 G2/G3 两套选中位姿交叉评分。", "",
                 "## 初始梯度方向", "",
                 f"按原标定口径，C1/C2 加权梯度范数占单图光度梯度中位数的 **{span(initial_w_ratio, 2)}%**。"
                 "权重是正标量，会改变范数，不会改变梯度夹角。"
                 "完整集合的光度梯度按 210 张图的均值计算，八相机结果按同一批八相机求均值，"
                 "辅助向量在相同的相机块上取值。两者不等同于训练每一步采一张图时的权重占比。", "",
                 "| 相机范围 | 光度 / C1 中位余弦 | 光度 / C2 | 物理 / C1 | 物理 / C2 | C1 / C2 |",
                 "|---|---:|---:|---:|---:|---:|"])
    scopes = ("calibration_8_camera_mean", "full_210_camera_mean")
    pairs = (("photo", "C1"), ("photo", "C2"), ("geo", "C1"), ("geo", "C2"), ("C1", "C2"))
    stat = {}
    for label, scope in zip(("八个标定相机", "全部 TRAIN 相机"), scopes):
        vals = [[value(a.get((*cell, scope, *pair), {}), "cosine") for cell in cells] for pair in pairs]
        vals = [[v for v in vs if v is not None] for vs in vals]
        summary = [float(np.median(vs)) if vs else None for vs in vals]
        stat[scope] = {f"{g}/{h}": {"median": mean, "negative": sum(v < 0 for v in vs), "count": len(vs)}
                       for (g, h), mean, vs in zip(pairs, summary, vals)}
        text.append(f"| {label} | " + " | ".join(f"{x:+.3f}" if x is not None else "—" for x in summary) + " |")
    singles = {}
    for method in ("C1", "C2"):
        text_rows = [r for r in data["gradient_alignment.csv"]
                     if r.get("scope") == "calibration_single_camera" and r["component"] == "all"
                     and (r["first"], r["second"]) == ("photo", method) and value(r, "cosine") is not None]
        singles[method] = {"negative": sum(value(row, "cosine") < 0 for row in text_rows), "defined": len(text_rows)}
    text.extend(["", "C2 与光度项的中位余弦在八相机上较高，在全相机上略低。C2 与物理项的中位余弦在两种范围都较高。"
                 f"在单相机比较中，C1 有 {singles['C1']['negative']}/{singles['C1']['defined']}、"
                 f"C2 有 {singles['C2']['negative']}/{singles['C2']['defined']} 个可定义夹角为负。"
                 "这些重复使用同一场景相机的条目只作描述，零范数方向不定义余弦。"
                 "初始化梯度不能代表 warmup 结束或训练后续各步的梯度。", "",
                 "## 优化动态和位姿修正", ""])
    direction = {k: [] for k in ("translation", "rotation")}
    frac1, frac2 = [], []
    motion_comp = []
    for cell in cells:
        for key in direction:
            v = value(p.get((*cell, "C1"), {}), f"{key}_c1_c2_direction_median")
            if v is not None:
                direction[key].append(v)
        aux = [value(w.get((*cell, m, q), {}), "weighted_norm") for m in ("C1", "C2") for q in ("translation", "all")]
        if all(v is not None for v in aux):
            motion_comp.append(aux[2] / aux[3] > aux[0] / aux[1])
        for method, collector in (("C1", frac1), ("C2", frac2)):
            v = value(d.get((*cell, method), {}), "latent_fraction_last")
            if v is not None:
                collector.append(100 * v)
    same_half, half_comparable = {}, {}
    for key in ("translation_rmse_m", "rotation_rmse_deg"):
        pairs_ = [(value(d.get((*cell, "C1"), {}), f"{key}_half_gain_step"),
                   value(d.get((*cell, "C2"), {}), f"{key}_half_gain_step")) for cell in cells]
        same_half[key] = sum(a == b for a, b in pairs_ if a is not None and b is not None)
        half_comparable[key] = sum(a is not None and b is not None for a, b in pairs_)
    traces = list(d.values())
    photo_moves = {scene: [float(r["photo_last_five_mean"]) - float(r["photo_early_five_mean"])
                           for r in traces if r["scene"] == scene]
                   for scene in sorted({scene for scene, _ in cells})}
    text.extend([
        f"按 50 步记录判断，平移和旋转半程改善首次出现于同一记录点的分别为 "
        f"**{same_half['translation_rmse_m']}/{half_comparable['translation_rmse_m']}** 和 "
        f"**{same_half['rotation_rmse_deg']}/{half_comparable['rotation_rmse_deg']}** 组。"
        f"最后一次记录中，加权 latent loss 占总损失的比例为 C1 **{span(frac1, 2)}%**、"
        f"C2 **{span(frac2, 2)}%**。两者的比例会随优化变化，不能拿初始梯度标定比例代替。"
        "各组都出现 latent loss 下降而平移误差持平或升高的记录区间。"
        "光度日志来自变化的采样相机。按联合优化初期与末期各五次记录的均值比较，"
        f"office_0 下降 {sum(v < 0 for v in photo_moves.get('office_0', []))}/{len(photo_moves.get('office_0', []))}，"
        f"office_1 下降 {sum(v < 0 for v in photo_moves.get('office_1', []))}/{len(photo_moves.get('office_1', []))}。"
        "两场景的期末位姿误差均低于噪声起点。这里不能用单图光度日志推断全数据集光度损失与位姿同步收敛。", "",
        f"C2 的初始 latent 梯度平移分量占比在 **{sum(motion_comp)}/{len(motion_comp)}** 组高于 C1。"
        f"但同一相机最终修正方向的逐组中位余弦很高，平移为 **{span(direction['translation'],4)}**，"
        f"旋转为 **{span(direction['rotation'],4)}**。这支持存在局部响应差别，"
        "目前未见独立于场景和种子的整体修正方向偏离。", "",
    ])
    for method in ("C1", "C2"):
        rows = [row for k, row in p.items() if k[-1] == method]
        if not rows:
            continue
        pattern = [span([float(r[f"correction_{var}_{unit}_rms"]) for r in rows], digits)
                   for var, unit, digits in (("translation", "m", 4), ("rotation", "deg", 2))]
        cor = [span([float(r[f"correction_{var}_{unit}_vs_accuracy_gain_pearson"]) for r in rows])
               for var, unit in (("translation", "m"), ("rotation", "deg"))]
        overshoot = [sum(int(r[f"{var}_overshoot_and_worse_count"]) for r in rows)
                     for var in ("translation", "rotation")]
        text.append(f"- {method} 的修正 RMS 为 {pattern[0]} m 和 {pattern[1]}°。"
                    f"修正幅度与准确度增益的组内相关范围为平移 {cor[0]}、旋转 {cor[1]}。"
                    f"沿理想修正方向投影超过目标且误差变大的条目数为平移 {overshoot[0]}、旋转 {overshoot[1]}。")
    both = sum(int(row["pose_improved_count"]) >= 3 and int(row["rendering_improved_count"]) >= 2 for row in final)
    text.extend(["", "修正方向用同一噪声原点的右局部 Log 平移和旋转块比较。过冲计数是描述性代理，"
                 "每场景共用相机和初始化，同一相机跨种子的记录不视为独立样本。", "",
                 "## 研究决策", "",
                 f"Step7 六组里，C2 相对 C1 同时改善至少三项位姿和两项渲染指标的有 **{both}/{len(final)}** 组。"
                 "本轮支持情况 C。保留 C1 作为论文的主要学习式方法候选，C2 作为冻结先验的改进对照，暂停开发 C3。"
                 "尺度与残差分布差异确实存在，但初始加权梯度范数相近。现有数据无法确定哪一因素导致了下游差距。", "",
                 "**唯一建议的正式实验**是在新场景与独立噪声初始化上，对 G1、G2 和等监督的普通 MLP 位姿先验"
                 "做预注册配对比较。共享 RGB-D 边、渲染预算与噪声，只用 TRAIN 校准，提前锁定 ATE、RPE 和新视角渲染指标。"
                 "这能检验 C1 的收益能否在独立设置下复现，以及收益是否来自 DeepLie 群作用结构。", "",
                 "本轮没有调用优化器或更新任何历史参数。VAL 只用于冻结位姿的 latent RMS，未读取 TEST。"])
    if provenance["missing"]:
        text.extend(["", "缺失资产记录在 asset_manifest.json。受影响的诊断从对应资产恢复后才能补齐。"])
    (output / "diagnosis.md").write_text("\n".join(text) + "\n")
    write_json(output / "decision.json", {
        "assessment": "C_no_stable_c2_downstream_advantage", "cells": len(cells),
        "normalized_gt_residual_higher_c2": gt_higher, "normalized_rgbd_residual_higher_c2": rgb_higher,
        "valid_edge_pairs": edge_pairs, "normalized_observation_response_higher_c2": sensitivity_higher,
        "rgbd_minus_gt_normalized_rms_increase_larger_c2": growth_higher,
        "gradient_alignment": stat, "single_calibration_camera_sign_counts": singles,
        "pose_and_render_majority_improvement_c2_over_c1": both,
        "main_learned_method_candidate": "C1", "keep_c2_as_control": True, "continue_c3": False,
        "next_experiment": "Paired new-scene and independent-noise comparison of G1, C1, and an equally supervised plain MLP prior.",
        "missing": provenance["missing"], "optimizer_steps": 0, "test_access": False,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = {path.name: load(path) for path in args.output.glob("*.csv")}
    downstream = load(ROOT / "results/step7B_five_cell_multiseed_v1/all_six_cells_comparison.csv")
    explain(args.output, data, downstream, json.loads((args.output / "asset_manifest.json").read_text()))
