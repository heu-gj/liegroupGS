"""Assemble matched Step7A/7B results with one independent unit per scene and prior seed."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

from common import ROOT, sha, write_json
from run_step7a_deeplie_3dgs import NAME as STEP7A
from step6C3_2_c2_paired_baseline_v1.shared import read, require, table
from step7a_report import read_rows

NAME = "step7B_five_cell_multiseed_v1"
RESULTS = ROOT / "results" / NAME
FIGURES = ROOT / "figures" / NAME
HISTORICAL = ("office_0", 101)
GROUPS = ("G0", "G1", "G2", "G3")
COLORS = ("#747474", "#478787", "#4B6795", "#A34E4A")
METRICS = {
    "ate_translation_mm": ("TRAIN ATE translation (mm)", -1),
    "ate_rotation_deg": ("TRAIN ATE rotation (°)", -1),
    "rpe_translation_mm": ("TRAIN adjacent RPE translation (mm)", -1),
    "rpe_rotation_deg": ("TRAIN adjacent RPE rotation (°)", -1),
    "val_psnr_db": ("VAL PSNR (dB)", 1),
    "val_ssim": ("VAL SSIM", 1),
    "val_lpips": ("VAL LPIPS", -1),
}
POSE = tuple(METRICS)[:4]
RENDER = tuple(METRICS)[4:]
CONTRASTS = (("G3", "G2"), ("G2", "G1"), ("G3", "G1"), ("G3", "G0"))


def run_folder(scene, seed, group):
    if (scene, seed) == HISTORICAL or (scene == "office_0" and group in ("G0", "G1")):
        return ROOT / "results" / STEP7A / group
    if group in ("G0", "G1"):
        return RESULTS / scene / "baselines" / group
    return RESULTS / scene / f"seed{seed}" / group


def collect(cells, historical_root):
    summaries, checkpoints, runs = {}, {}, []
    for scene, seed in cells:
        for group in GROUPS:
            folder = run_folder(scene, seed, group)
            historic = folder.is_relative_to(ROOT / "results" / STEP7A)
            require(historic or (folder / "complete.json").exists(), f"Incomplete group {folder}")
            key = str(folder.relative_to(ROOT))
            if key not in summaries:
                summary = read(folder / "training_summary.json")
                require(summary["iterations"] == 3000 and summary["pose_gradient_nonzero"], f"Incomplete {folder}")
                summaries[key] = summary
                checkpoints[key] = {}
                protocol = read(folder / "protocol.json")
                for field, stage in (("checkpoint", "selected"), ("final_checkpoint", "final")):
                    path = (historical_root if historic else ROOT) / summary[field]
                    checksum = sha(path)
                    if stage == "selected":
                        require(checksum == summary["checkpoint_sha256"], f"Bad selected checkpoint {path}")
                    model = torch.load(path, map_location="cpu", weights_only=True)
                    require(torch.isfinite(model["camera_c2w"]).all().item() and model["camera_c2w"].shape == (210, 4, 4),
                            f"Invalid camera state {path}")
                    require(model["gaussians"]["xyz"].shape == (24000, 3) and
                            all(torch.isfinite(weight).all() for weight in model["gaussians"].values()),
                            f"Invalid Gaussians {path}")
                    require(model["step"] == (summary["selected_step"] if stage == "selected" else 3000) and
                            model["initial_gaussian_digest"] == protocol["initial_gaussian_digest"],
                            f"Invalid checkpoint lineage {path}")
                    checkpoints[key][stage] = {"path": str(path), "sha256": checksum, "step": model["step"]}
                    if not historic:
                        file = folder / f"optimized_train_poses_{stage}.json"
                        identifiers = read_rows(folder / f"train_cameras_{stage}.csv")
                        write_json(file, {"frame_ids": [int(row["frame_id"]) for row in identifiers],
                                          "camera_convention": "OpenCV T_c2w", "step": model["step"],
                                          "T_c2w": model["camera_c2w"].tolist()})
            summary = summaries[key]
            poses = {r["offset"]: r for r in read_rows(folder / "pose_metrics.csv") if r["stage"] == "selected"}
            eval_ = read(folder / "rendering.json")
            require(len(eval_["per_view"]) == 45 and eval_["camera_mode"] == "oracle_camera", "Incomplete VAL rendering")
            metrics = {
                "ate_translation_mm": 1000 * float(poses["0"]["translation_rmse_m"]),
                "ate_rotation_deg": float(poses["0"]["rotation_geodesic_rmse_deg"]),
                "rpe_translation_mm": 1000 * float(poses["1"]["translation_rmse_m"]),
                "rpe_rotation_deg": float(poses["1"]["rotation_geodesic_rmse_deg"]),
                "val_psnr_db": eval_["mean"]["PSNR"], "val_ssim": eval_["mean"]["SSIM"],
                "val_lpips": eval_["mean"]["LPIPS"],
            }
            runs.append({"scene": scene, "prior_seed": seed, "group": group,
                         "3dgs_seed": 0, "origin": "Step7A" if historic else NAME,
                         "run_path": key, "shared_scene_baseline": group in ("G0", "G1"),
                         "selected_step": summary["selected_step"], "iterations": summary["iterations"],
                         "optimization_seconds": summary["seconds"], **metrics})
    return runs, summaries, checkpoints


def contrasts(runs, cells):
    index = {(r["scene"], r["prior_seed"], r["group"]): r for r in runs}
    result = []
    for scene, seed in cells:
        for group, reference in CONTRASTS:
            current, baseline = index[scene, seed, group], index[scene, seed, reference]
            row = {"scene": scene, "prior_seed": seed, "comparison": f"{group} vs {reference}"}
            for key, (_, direction) in METRICS.items():
                delta = current[key] - baseline[key]
                row[f"{key}_delta"] = delta
                row[f"{key}_improved"] = delta * direction > 0
            row["pose_improved_count"] = sum(row[f"{key}_improved"] for key in POSE)
            row["rendering_improved_count"] = sum(row[f"{key}_improved"] for key in RENDER)
            result.append(row)
    return result


def scene_summary(runs, comparisons):
    items = []
    for scene in sorted({row["scene"] for row in runs}):
        for group in GROUPS:
            subset = [r for r in runs if r["scene"] == scene and r["group"] == group]
            items.append({"scene": scene, "kind": "group_mean", "group_or_contrast": group,
                          "unique_run_count": len({r["run_path"] for r in subset}),
                          **{key: float(np.mean([r[key] for r in subset])) for key in METRICS}})
        for target, reference in CONTRASTS:
            label = f"{target} vs {reference}"
            subset = [r for r in comparisons if r["scene"] == scene and r["comparison"] == label]
            items.append({"scene": scene, "kind": "paired_mean_delta", "group_or_contrast": label,
                          "paired_cells": len(subset),
                          **{key: float(np.mean([r[f"{key}_delta"] for r in subset])) for key in METRICS}})
    return items


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=200)
    plt.close(fig)


def chart_comparisons(runs, cells, comparison):
    index = {(r["scene"], r["prior_seed"], r["group"]): r for r in runs}
    x = np.arange(len(cells))
    labels = [f"{scene}\n{seed}" for scene, seed in cells]
    for keys, shape, filename in ((POSE, (2, 2), "six_cell_pose_errors.png"),
                                  (RENDER, (1, 3), "six_cell_val_rendering.png")):
        fig, axes = plt.subplots(*shape, figsize=(11, 3.8 * shape[0]), layout="constrained")
        for ax, key in zip(axes.flat, keys):
            for i, group in enumerate(GROUPS[1:]):
                ax.bar(x + (i - 1) * .25, [index[(*cell, group)][key] for cell in cells],
                       width=.23, label=group, color=COLORS[i + 1])
            ax.set(ylabel=METRICS[key][0], xticks=x, xticklabels=labels)
        axes.flat[0].legend(frameon=False, ncol=3)
        save(fig, filename)

    focus = [r for r in comparison if r["comparison"] == "G3 vs G2"
             and (r["scene"], r["prior_seed"]) != HISTORICAL]
    fig, axes = plt.subplots(2, 4, figsize=(11, 6), layout="constrained")
    for ax, (key, (title, direction)) in zip(axes.flat, METRICS.items()):
        values = [direction * row[f"{key}_delta"] for row in focus]
        ax.bar(range(len(focus)), values, color=["#478787" if value > 0 else "#A34E4A" for value in values])
        ax.axhline(0, color="#626262", linewidth=.7)
        ax.set(title=title.replace("TRAIN ", "").replace("adjacent ", ""), xticks=range(len(focus)),
               xticklabels=[f"{r['scene']}\n{r['prior_seed']}" for r in focus])
        ax.tick_params(axis="x", labelsize=7)
    axes.flat[-1].set_visible(False)
    fig.suptitle("G3 improvement over G2 · positive is better")
    save(fig, "five_cell_c2_vs_c1.png")

    fig, axes = plt.subplots(2, 4, figsize=(11, 5.6), layout="constrained")
    for ax, (key, (title, _)) in zip(axes.flat, METRICS.items()):
        for i, group in enumerate(GROUPS):
            y = [np.mean([r[key] for r in runs if r["scene"] == scene and r["group"] == group])
                 for scene in ("office_0", "office_1")]
            ax.bar(np.arange(2) + (i - 1.5) * .19, y, .18, color=COLORS[i], label=group)
        ax.set(title=title.replace("TRAIN ", "").replace("adjacent ", ""),
               xticks=range(2), xticklabels=("office_0", "office_1"))
    axes.flat[-1].set_visible(False)
    axes.flat[0].legend(frameon=False, ncol=2)
    fig.suptitle("Scene means across three prior seeds")
    save(fig, "scene_mean_comparison.png")


def plot_training_and_views(cells):
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.9), layout="constrained", sharex=True)
    for ax, cell in zip(axes.flat, cells):
        for group, color in zip(GROUPS, COLORS):
            path = run_folder(*cell, group) / "train.jsonl"
            trace = [json.loads(line) for line in path.read_text().splitlines()]
            step = [r["step"] for r in trace]
            photo = np.array([r["photometric_loss"] for r in trace])
            smoothed = np.convolve(photo, np.ones(5) / 5, mode="valid")
            ax.plot(step[2:-2], smoothed, label=group, color=color)
        ax.axvline(600, color="#999999", linewidth=.6, linestyle="--")
        ax.set(title=f"{cell[0]} / {cell[1]}", xlabel="Update", ylabel="TRAIN photometric loss")
    axes.flat[0].legend(frameon=False, ncol=2)
    save(fig, "training_photometric_curves.png")

    fig, axes = plt.subplots(2, 5, figsize=(10, 4.2), layout="constrained")
    for row, cell in enumerate((("office_0", 202), ("office_1", 101))):
        for i, group in enumerate(GROUPS):
            folder = run_folder(*cell, group)
            example = sorted((folder / "examples").glob("*.png"))[1]
            image = np.array(Image.open(example))
            half = image.shape[1] // 2
            if i == 0:
                target = image[:, :half]
                axes[row, 0].imshow(target)
            require(np.array_equal(image[:, :half], target), "Unmatched rendering targets")
            axes[row, i + 1].imshow(image[:, half:])
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
        axes[row, 0].set_ylabel(f"{cell[0]} / {cell[1]}")
    for label, ax in zip(("VAL target", *GROUPS), axes[0]):
        ax.set_title(label)
    save(fig, "typical_view_rendering.png")


def diagnosis(comparison):
    g3 = [r for r in comparison if r["comparison"] == "G3 vs G2"]
    new = [r for r in g3 if (r["scene"], r["prior_seed"]) != HISTORICAL]
    quality = read(RESULTS / "rgbd_observation_summary.json")
    text = [
        "# Step7B · 五组 DeepLie 3DGS 下游配对实验", "",
        "新增五组 G2/G3 均完成 Smoke 和正式 3000 步训练。office_0 沿用通过初始高斯、噪声位姿、图像顺序、配置和观测核验的 Step7A G0/G1，"
        "office_1 只训练一套 G0/G1。各场景内 3DGS 初始化种子固定为 0，101/202/303 指冻结 DeepLie 训练种子。"
        "共享 G0/G1 只计为每场景各一个实际运行。", "",
        f"office_0 使用 {quality['office_0']['train_valid_edges']} 条 Step5A 边，office_1 使用 "
        f"{quality['office_1']['train_valid_edges']} 条 Step6B 保存的独立 TRAIN 全匹配边。"
        "后者使用 Step5A 的 ORB、深度反投影和 PnP，拒绝边按原样保留，图连通性见观测汇总。"
        "训练位姿指标保持相同世界坐标，RPE 取轨迹内相邻相机。渲染使用每场景 45 个已知位姿的 VAL 视角，"
        "选点沿 Step7A 的 VAL 光度损失规则。冻结模型用同场景 TRAIN 真实位姿预训练，TEST 未访问。", "",
        "## G3 相对 G2 的绝对变化", "",
        "| 单元 | ATE 平移 mm | ATE 旋转 ° | RPE 平移 mm | RPE 旋转 ° | PSNR dB | SSIM | LPIPS |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in g3:
        values = [r[f"{k}_delta"] for k in METRICS]
        text.append(f"| {r['scene']}/{r['prior_seed']} | " + " | ".join(f"{x:+.4f}" for x in values) + " |")
    for scene in ("office_0", "office_1"):
        scene_rows = [r for r in g3 if r["scene"] == scene]
        means = [np.mean([r[f"{key}_delta"] for r in scene_rows]) for key in METRICS]
        text.append(f"| **{scene} 均值** | " + " | ".join(f"{value:+.4f}" for value in means) + " |")
    text.extend(["", "## 配对计数与判断", "",
                 "位姿和渲染按各自指标方向计数。位姿多数表示四项中至少三项改善，渲染多数表示三项中至少两项改善。"
                 "这里的多数规则用于解释先导结果。", ""])
    for label, sample in (("本轮五组", new), ("六组总计", g3),
                          *((s, [r for r in g3 if r["scene"] == s]) for s in ("office_0", "office_1"))):
        text.append(f"- {label}（n={len(sample)}）"
                    + "，".join(f"{label} {sum(r[f'{k}_improved'] for r in sample)}/{len(sample)}"
                               for k, label in zip(METRICS, (
                                   "平移 ATE", "旋转 ATE", "平移 RPE", "旋转 RPE", "PSNR", "SSIM", "LPIPS"
                               )))
                    + f"。位姿和渲染同时多数改善 {sum(r['pose_improved_count'] >= 3 and r['rendering_improved_count'] >= 2 for r in sample)}/{len(sample)}。")
    both = [r for r in new if r["pose_improved_count"] >= 3 and r["rendering_improved_count"] >= 2]
    all_worse = [r for r in new if r["pose_improved_count"] == r["rendering_improved_count"] == 0]
    cross_scene = all(any(r["scene"] == scene for r in both) for scene in ("office_0", "office_1"))
    text.extend(["", f"新增五组中有 {len(all_worse)} 组重复了 Step7A 中 G3 七项指标均落后 G2 的方向组合。"
                 "这能够比较总体方向，不能把任一组的差距归因于冻结编码器本身或 RGB-D 边质量。"])
    for label in ("G2 vs G1", "G3 vs G1", "G3 vs G0"):
        matches = [r for r in comparison if r["comparison"] == label]
        pose_wins = sum(r["pose_improved_count"] >= 3 for r in matches)
        render_wins = sum(r["rendering_improved_count"] >= 2 for r in matches)
        text.append(f"- {label} 的六组位姿多数改善 {pose_wins}/6，渲染多数改善 {render_wins}/6。")
    advance = cross_scene and len(both) >= 3
    text.extend(["", "## 决策", "",
                 "建议进入下一阶段论文实验，检验 C2 的收益能否在独立场景和初始化下复现。"
                 if advance else "建议暂缓把 C2 确立为论文主要方法。保留 G1 物理基线和 G2 学习式对照，"
                 "以本轮配对结果界定 C2 的适用范围。", "",
                 "本轮每场景只有一套 3DGS 初始化，且 VAL 同时用于选点和初步比较。"
                 "六个配对单元描述这两场景及三组先验，无法给出独立测试泛化结论。"])
    (RESULTS / "diagnosis.md").write_text("\n".join(text) + "\n")


def summarize(protocol, historical_root):
    cells = [HISTORICAL, *(tuple(cell) for cell in protocol["cells"])]
    runs, summaries, checkpoints = collect(cells, historical_root)
    comparison = contrasts(runs, cells)
    for name, data in (
        ("per_cell_results.csv", [row for row in runs if (row["scene"], row["prior_seed"]) != HISTORICAL]),
        ("all_six_cells_comparison.csv", comparison), ("scene_summary.csv", scene_summary(runs, comparison)),
        ("all_six_cells_metrics.csv", runs),
    ):
        path = RESULTS / name
        path.unlink(missing_ok=True)
        table(path, data)
    write_json(RESULTS / "checkpoint_manifest.json", checkpoints)
    write_json(RESULTS / "training_summary.json", {
        "unique_runs_including_step7a": len(summaries),
        "new_unique_runs": sum(key.startswith(f"results/{NAME}/") for key in summaries),
        "cell_count": len(cells), "test_access": False, "runs": summaries,
    })
    FIGURES.mkdir(parents=True, exist_ok=True)
    chart_comparisons(runs, cells, comparison)
    plot_training_and_views(cells)
    diagnosis(comparison)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step7a-root", type=Path, required=True,
                        help="The 6dof directory of the existing Step7A worktree")
    args = parser.parse_args()
    summarize(read(ROOT / "configs" / NAME / "protocol.json"), args.step7a_root.resolve())
