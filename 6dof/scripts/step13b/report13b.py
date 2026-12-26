"""Aggregate the locked pairs and plot Replica 3DGS noise sensitivity."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from campaign13b import BASE_REPORT, METHODS, RESULTS, ROOT, SCALES, SCENES, SEEDS, WORK, read, require, sha

LABELS = ("Fixed-Noisy", "SE(3)", "DeepLie D0", "DeepLie D1")
COLORS = ("#6b7280", "#226487", "#b66a22", "#9b385e")
NVS = ("PSNR", "SSIM", "LPIPS")
POSE = ("translation_rmse_m", "rotation_geodesic_rmse_deg")
DIRECTION = {"PSNR": 1, "SSIM": 1, "LPIPS": -1, **dict.fromkeys(POSE, -1)}
KEYS = (*NVS, *POSE)


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def table(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def average(rows, keys=KEYS):
    return {key: statistics.fmean(row[key] for row in rows) for key in keys}


def subset(rows, **values):
    return [row for row in rows if all(row[k] == v for k, v in values.items())]


def summary(rows, field, groups):
    return [{field: group, "noise_level": level, "method": method, "paired_units": len(selected),
             **average(selected)} for group in groups for level in SCALES for method in METHODS
            if (selected := subset(rows, **{field: group, "noise_level": level, "method": method}))]


def gradient_row(record, level, candidate, cal):
    if candidate == "SE3":
        probe, reference = cal["geo_probe"]["geo"], cal["geo_probe"]["photo_median_l2"]
        weight = cal["lambda_geo"]
        samples = cal["geo_probe"]["photo_pose_gradient"]
    else:
        probe, reference = cal["latent"][candidate], cal["latent_photo_median_l2"]
        weight = probe["lambda_latent"]
        samples = cal["latent_photo_probe"]
    return {**record, "noise_level": level, "factor": candidate, "weight": weight,
            "photo_gradient_median_l2": reference, "factor_gradient_l2": probe["l2"],
            "factor_gradient_translation_l2": probe["translation_l2"],
            "factor_gradient_rotation_l2": probe["rotation_l2"],
            "weighted_gradient_ratio": weight * probe["l2"] / reference,
            "photo_camera_indices": " ".join(str(r["train_index"]) for r in samples),
            "historical_weights_replayed": cal["replayed"]}


def completed_cells():
    for scene in SCENES:
        for seed in SEEDS:
            cell = WORK / "formal" / scene / f"seed{seed}"
            for level in SCALES:
                path = cell / level / "completion.json"
                if not path.is_file():
                    continue
                receipt = read(path)
                require((receipt["scene"], receipt["seed"], receipt["level"], receipt["phase"]) ==
                        (scene, seed, level, "formal") and set(receipt["groups"]) == set(METHODS),
                        f"Incorrect terminal result identity in {path}")
                yield cell, receipt


def collect():
    noise, calibration, curves, poses, nvs, views = [], [], [], [], [], []
    prior_audit, noise_manifest, reuse = {}, {}, {}
    smoke = {}
    split = read(BASE_REPORT)["scenes"]
    trajectory_index = {
        scene: {frame: track for track, frames in split[scene]["split"]["val"].items() for frame in frames}
        for scene in SCENES
    }
    for level in SCALES:
        root = WORK / "smoke/office_2/seed401" / level
        data = read(root / "completion.json")
        smoke[level] = {m: {"steps": r["steps"], "checks": r["asset_audit"]["checks"]}
                        for m, r in data["groups"].items()}
    for cell, receipt in completed_cells():
        scene, seed, level = (receipt[k] for k in ("scene", "seed", "level"))
        key = f"{scene}/seed{seed}"
        identity = {"scene": scene, "seed": seed}
        stage = cell / level
        asset, replay, noise_info = (read(p) for p in (
            cell / "assets.json", cell / "noise_replay.json", stage / "noise.json"))
        require(replay["levels"][level]["camera_sha256"] == noise_info["camera_sha256"] and
                replay["historical_n10_sha256"] == replay["levels"]["N10"]["camera_sha256"],
                f"Saved noisy cameras mismatch at {key}/{level}")
        require(sha(stage / "train_noisy_cameras.pt") == noise_info["file_sha256"], "Noisy camera file differs")
        prior_audit[key] = asset
        noise_manifest.setdefault(key, {})[level] = noise_info | {
            "camera_path": str((stage / "train_noisy_cameras.pt").relative_to(ROOT)),
        }
        noise.append({**identity, "noise_level": level, **noise_info})
        weights = read(stage / "calibration.json")
        for factor in ("SE3", "D0", "D1"):
            calibration.append(gradient_row(identity, level, factor, weights))
        definition = {**identity, "noise_level": level}
        for method, row in receipt["groups"].items():
            tagged = {**definition, "method": method}
            checkpoint = Path(row["checkpoint"])
            require(row["steps"] == 3000 and sha(checkpoint) == row["asset_audit"]["checkpoint_sha256"],
                    f"3DGS checkpoint digest differs: {checkpoint}")
            audit = row["asset_audit"]
            status = audit["status"]
            if level == "N10":
                reuse.setdefault(key, {})[method] = {**audit, "checkpoint": str(checkpoint)}
            for line in Path(row["training_log"]).read_text().splitlines():
                info = json.loads(line)
                photo = info.get("photometric_loss", .8 * info["L1"] + .2 * info["DSSIM"])
                curves.append({**tagged, "source": status, "step": info["step"], "loss": info["loss"],
                               "photometric_loss": photo, "geo_loss": info.get("geo_loss"),
                               "latent_loss": info.get("latent_loss"), "pose_grad_l2": info.get("pose_grad_l2"),
                               "elapsed_seconds": info["seconds"]})
            pose = {**tagged, **row["train_pose"], "source": status, "training_seconds": row["training_seconds"]}
            for rpe in row["train_rpe"]:
                if rpe["track"] == "ALL":
                    for metric in POSE:
                        pose[f"RPE_k{rpe['offset']}_{metric}"] = rpe[metric]
                    pose[f"RPE_k{rpe['offset']}_pairs"] = rpe["pairs"]
            poses.append(pose)
            raw = row["rendering"]["per_view"]
            require(len(raw) == 45 and {v["frame_id"] for v in raw} == set(trajectory_index[scene]),
                    "Incomplete per-view metrics")
            by_track = defaultdict(list)
            for image in raw:
                track = trajectory_index[scene][image["frame_id"]]
                by_track[track].append(image)
                views.append({**tagged, "source": status, "trajectory_id": track, **image})
            require(len(by_track) == 3 and all(len(frames) == 15 for frames in by_track.values()),
                    "Expected three full held-out trajectories")
            for track, images in [("ALL", raw), *sorted(by_track.items())]:
                nvs.append({**tagged, "trajectory_id": track, "source": status, "views": len(images),
                            "camera_mode": "VAL_GT", **average(images, NVS)})
    return noise, calibration, curves, poses, nvs, views, prior_audit, noise_manifest, reuse, smoke


def compare(whole):
    cells = {(r["scene"], r["seed"], r["noise_level"], r["method"]): r for r in whole}
    paired = []
    sensitivities = []
    for scene in SCENES:
        for seed in SEEDS:
            for level in SCALES:
                item = cells[scene, seed, level, "N3"]
                for control in ("N0", "N1", "N2"):
                    baseline = cells[scene, seed, level, control]
                    paired.append({"scene": scene, "seed": seed, "noise_level": level,
                                   "candidate": "N3", "control": control, **{
                                       metric: DIRECTION[metric] * (item[metric] - baseline[metric])
                                       for metric in KEYS}})
            for method in METHODS:
                low, standard, high = (cells[scene, seed, level, method] for level in SCALES)
                sensitivities.append({"scene": scene, "seed": seed, "method": method, **{
                    f"{metric}_{tag}": DIRECTION[metric] * (a[metric] - b[metric])
                    for tag, a, b in (("N05_to_N10_loss", low, standard), ("N10_to_N20_loss", standard, high),
                                      ("N05_to_N20_loss", low, high)) for metric in KEYS}})
    return paired, sensitivities


def save_figure(figure, target):
    figure.savefig(target.with_suffix(".png"), dpi=300, bbox_inches="tight")
    figure.savefig(target.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def plot(figures, whole, scene_rows, paired):
    figures.mkdir(parents=True, exist_ok=True)
    labels = {"PSNR": "VAL PSNR (dB)", "SSIM": "VAL SSIM", "LPIPS": "VAL LPIPS",
              "translation_rmse_m": "TRAIN translation RMSE (m)",
              "rotation_geodesic_rmse_deg": "TRAIN rotation RMSE (°)"}
    for metric in KEYS:
        fig, axs = plt.subplots(1, 4, figsize=(11.5, 3), sharex=True)
        for ax, area in zip(axs, ("All scenes", *SCENES)):
            group = whole if area == "All scenes" else subset(scene_rows, scene=area)
            for method, label, color in zip(METHODS, LABELS, COLORS):
                values = [average(subset(group, noise_level=level, method=method), (metric,))[metric]
                          for level in SCALES]
                ax.plot(list(SCALES.values()), values, label=label, color=color, marker="o")
            ax.set_title(area)
            ax.set_xticks([.5, 1., 2.], ["0.5×", "1×", "2×"])
            ax.grid(axis="y", alpha=.2)
        axs[0].set_ylabel(labels[metric])
        fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncols=4, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, .86))
        save_figure(fig, figures / f"noise_{metric}")
    for scene in SCENES:
        fig, axes = plt.subplots(3, 5, figsize=(10, 4.5))
        for row, level in zip(axes, SCALES):
            folder = WORK / "formal" / scene / "seed401" / level / "examples"
            originals = None
            for i, method in enumerate(METHODS, 1):
                with Image.open(folder / method / "022_target_render.png") as image:
                    a = np.asarray(image)
                    width = a.shape[1] // 2
                    if originals is None:
                        originals = a[:, :width]
                        row[0].imshow(originals)
                    else:
                        np.testing.assert_array_equal(a[:, :width], originals)
                    row[i].imshow(a[:, width:])
            for ax in row:
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_frame_on(False)
            row[0].set_ylabel(f"{SCALES[level]:g}×")
        for ax, label in zip(axes[0], ("VAL target", *LABELS)):
            ax.set_title(label)
        fig.tight_layout(pad=.5)
        save_figure(fig, figures / f"view_comparison_{scene}")
    for metric in NVS:
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), sharey=True)
        for ax, scene in zip(axes, SCENES):
            for i, (control, color) in enumerate(zip(("N0", "N1", "N2"), COLORS[:3])):
                for x, level in enumerate(SCALES):
                    rows = subset(paired, scene=scene, noise_level=level, control=control)
                    ys = [r[metric] for r in rows]
                    ax.scatter([x + .2 * (i - 1)] * len(ys), ys, color=color, alpha=.48, s=14)
                    ax.scatter(x + .2 * (i - 1), statistics.fmean(ys), color=color, marker="D", s=26,
                               label=f"vs {LABELS[i]}" if x == 0 else None)
            ax.axhline(0, color="#777777", lw=.7)
            ax.set(title=scene, xticks=range(3), xticklabels=["0.5×", "1×", "2×"])
        axes[0].set_ylabel(f"D1 matched gain in {metric}")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncols=3, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, .87))
        save_figure(fig, figures / f"paired_{metric}")


def signed(m):
    return f"{m['PSNR']:+.4f} dB、{m['SSIM']:+.5f}、{m['LPIPS']:+.5f}"


def write_decision(results, whole, paired, sensitive, reuse):
    winners = {}
    for level in SCALES:
        winners[level] = {}
        for control in ("N0", "N1", "N2"):
            rows = subset(paired, noise_level=level, control=control)
            scenes = {scene: average(subset(rows, scene=scene)) for scene in SCENES}
            winners[level][control] = {"mean_gain": average(rows),
                                       "scenes": scenes,
                                       "scene_joint_wins": [s for s, g in scenes.items()
                                                            if sum(g[k] > 0 for k in NVS) >= 2],
                                       "cell_metric_wins": {m: sum(r[m] > 0 for r in rows) for m in NVS}}
    n20 = winners["N20"]["N1"]
    n10 = winners["N10"]["N1"]
    supports = len(n20["scene_joint_wins"]) >= 2 and all(n20["mean_gain"][k] > 0 for k in NVS) and (
        all(n10["mean_gain"][k] >= limit for k, limit in zip(NVS, (-.05, -.002, -.002))))
    loss_keys = [f"{k}_N05_to_N20_loss" for k in KEYS]
    loss_by_method = {m: average(subset(sensitive, method=m), loss_keys) for m in METHODS}
    reused = sum(m["status"] == "REUSED" for a in reuse.values() for m in a.values())
    write_json(results / "decision.json", {
        "status": "COMPLETE", "paired_scene_seed_cells": 9, "paired_noise_cells": 27,
        "completed_method_runs": len(whole), "historical_1x_runs_reused": reused,
        "gain_convention": "positive favors D1; for losses positive means quality declined with noise",
        "comparisons": winners, "low_to_high_loss_by_method": loss_by_method,
        "supports_deeplie_nvs_under_high_noise_vs_se3": supports,
    })
    lines = [
        "# Step13B Replica 位姿噪声与新视角合成",
        "",
        f"三个场景、九个场景种子单元、三档噪声和四种方法均完成。108 个方法结果中复用 {reused} 个历史 1× 结果。"
        "每个单元内共享 TRAIN 构图、采样顺序、噪声位姿与 24000 个初始高斯。使用固定第 3000 步高斯，在 45 张未参与训练的 VAL 图像上以真实 VAL 相机评分。",
        "",
        "三档噪声复用同一组随机数和 SE(3) 右局部更新。Step9 的 V(phi) 平移校正分别应用于每档，保证物理平移 RMS 达到目标。九组 1× 相机矩阵与 Step9 历史 SHA-256 完全一致。"
        "物理项与 DeepLie 项分别沿用 Step9 和 Step12B 的 TRAIN 取样标定规则。Clean-Pose Reference 本轮未运行。",
        "",
        "## 三档噪声与四种方法",
        "",
        "| 噪声 | 方法 | PSNR/dB | SSIM | LPIPS | TRAIN 平移 RMSE/m | TRAIN 旋转 RMSE/° |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for level, multiplier in SCALES.items():
        for m, label in zip(METHODS, LABELS):
            values = average(subset(whole, method=m, noise_level=level))
            lines.append(f"| {multiplier:g}× | {label} | " + " | ".join(f"{values[k]:.5f}" for k in KEYS) + " |")
    lines.extend(["", "## D1 配对结果", "",
                  "有符号收益统一为正值有利于 D1，LPIPS 使用对照减 D1。场景整体改善定义为三项 NVS 指标至少两项改善。", "",
                  "| 噪声 | 对照 | PSNR 收益/dB | SSIM 收益 | LPIPS 收益 | 整体改善场景 |",
                  "| --- | --- | ---: | ---: | ---: | --- |"])
    for level, controls in winners.items():
        for m, result in controls.items():
            g = result["mean_gain"]
            scenes = "、".join(result["scene_joint_wins"]) or "无"
            lines.append(f"| {SCALES[level]:g}× | {LABELS[list(METHODS).index(m)]} | "
                         f"{g['PSNR']:+.4f} | {g['SSIM']:+.5f} | {g['LPIPS']:+.5f} | {scenes} |")
    lines.extend(["", "## 从 0.5× 到 2× 的质量损失", "",
                  "| 方法 | PSNR 下降/dB | SSIM 下降 | LPIPS 增加 |",
                  "| --- | ---: | ---: | ---: |"])
    for m, label in zip(METHODS, LABELS):
        x = loss_by_method[m]
        lines.append(f"| {label} | " + " | ".join(f"{x[f'{k}_N05_to_N20_loss']:+.5f}" for k in NVS) + " |")
    lines.extend(["", "## 科研判断", ""])
    fixed = {k: loss_by_method["N0"][f"{k}_N05_to_N20_loss"] for k in NVS}
    lines.append(f"- 普通 3DGS 的 0.5×→2× 质量损失依次为 {signed(fixed)}。三项均为正值时，支持位姿噪声损害 NVS。")
    lines.append(f"- 2× 下 D1 相对固定带噪相机的收益依次为 {signed(winners['N20']['N0']['mean_gain'])}。")
    for m in ("N2", "N1"):
        retention = {k: loss_by_method[m][f"{k}_N05_to_N20_loss"] -
                     loss_by_method["N3"][f"{k}_N05_to_N20_loss"] for k in NVS}
        label = LABELS[list(METHODS).index(m)]
        lines.append(f"- D1 相对 {label} 从低噪声到高噪声少损失的 PSNR、SSIM 和 LPIPS 依次为 {signed(retention)}。")
    lines.append(f"- 高噪声下，相对 SE(3) 的配对收益依次为 {signed(n20['mean_gain'])}。"
                 f"正常噪声对应收益为 {signed(n10['mean_gain'])}。")
    if supports:
        lines.append("- 本轮结果达到预注册高噪声判断条件，支持在该受控噪声协议下将 D1 作为新视角合成辅助方法。")
    else:
        lines.append("- 本轮结果未达到预注册的高噪声判断条件，暂缺把 DeepLie 描述为优于传统 SE(3) 的 NVS 辅助方法的证据。")
    lines.extend(["", "Replica 场景用于非商业科研。"
                  "[Replica 数据集与引用](https://github.com/facebookresearch/Replica-Dataset) · "
                  "[研究条款](https://github.com/facebookresearch/Replica-Dataset/blob/main/LICENSE)"])
    (results / "diagnosis.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--figures", type=Path, default=ROOT / "figures" / WORK.name)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    noise, cal, training, poses, nvs, views, audit, manifest, reuse, smoke = collect()
    require(len(noise) == 27 and len(poses) == 108 and len(views) == 4860, "Incomplete formal campaign")
    require(Counter(row["source"] for row in poses)["REUSED"] <= 27, "Invalid reuse count")
    require(all(abs(r["weighted_gradient_ratio"] - (.15 if r["factor"] == "SE3" else .10)) < 1e-6
                for r in cal), "Gradient weight ratio differs from the locked objective")
    for name, rows in (("noise_statistics", noise), ("gradient_calibration", cal),
                       ("training_metrics", training), ("train_pose_metrics", poses),
                       ("nvs_render_metrics", nvs), ("per_view_nvs_metrics", views)):
        table(out / f"{name}.csv", rows)
    for name, value in (("asset_hash_audit", audit), ("noise_manifest", manifest),
                        ("reused_1x_asset_audit", reuse), ("smoke_report", smoke)):
        write_json(out / f"{name}.json", value)
    pose = {(r["scene"], r["seed"], r["noise_level"], r["method"]): r for r in poses}
    whole = [r | {k: pose[r["scene"], r["seed"], r["noise_level"], r["method"]][k] for k in POSE}
             for r in nvs if r["trajectory_id"] == "ALL"]
    paired, sensitive = compare(whole)
    scene = summary(whole, "scene", SCENES)
    seeds = summary(whole, "seed", SEEDS)
    for name, rows in (("paired_comparison", paired), ("noise_sensitivity_comparison", sensitive),
                       ("scene_summary", scene), ("seed_summary", seeds)):
        table(out / f"{name}.csv", rows)
    plot(args.figures, whole, scene, paired)
    write_decision(out, whole, paired, sensitive, reuse)


if __name__ == "__main__":
    main()
