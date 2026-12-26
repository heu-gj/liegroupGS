"""Archive the complete pilot with paired VAL and optimizer comparisons."""
from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

from assets import FIGURES, GROUPS, MODES, OUTPUTS, RESULTS
from common import ROOT, sha, write_json
from smoke import read
from src.cameras.se3 import inverse, pose_errors
from step9_preflight.prepared import load_capture

LABELS = dict(P0="SE(3) Adam", P1="Identity", P2="DeepLie metric", P3="MLP metric", P4="DeepLie loss")
COLORS = dict(zip(GROUPS, ("#697480", "#AF883B", "#1D7889", "#AB573B", "#635594")))
T = "translation_rmse_m"
R = "rotation_geodesic_rmse_deg"


def table(name, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (RESULTS / f"{name}.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def logs(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def rpe(estimate, reference, frames, k):
    tracks = defaultdict(list)
    for i, frame in enumerate(frames):
        tracks[frame["trajectory_id"]].append((frame["trajectory_frame"], i))
    pairs = []
    for items in tracks.values():
        ids = [i for _, i in sorted(items)]
        pairs.extend(zip(ids, ids[k:]))
    i, j = torch.as_tensor(pairs).T
    return dict(pairs=len(pairs), **pose_errors(inverse(estimate[i]) @ estimate[j], inverse(reference[i]) @ reference[j]))


def metric_archive():
    aggregate, spectra, raw_files = [], [], {}
    for group in ("P2", "P3"):
        for mode in ("train", "method_active"):
            p = OUTPUTS / "formal" / group / f"{mode}_metrics.npz"
            raw_files[f"{group}/{mode}"] = dict(path=str(p.relative_to(ROOT)), sha256=sha(p))
            with np.load(p, allow_pickle=False) as archive:
                data = dict(archive)
            expected = 120 if mode == "train" else 12
            cameras = len(data["frame_ids"])
            assert list(data["step"]) == list(range(1, expected * 25 + 1, 25))
            assert data["raw_G"].shape == (expected, cameras, 6, 6)
            assert np.isfinite(data["raw_G"]).all() and np.isfinite(data["damped_condition"]).all()
            assert np.allclose(data["raw_G"], data["raw_G"].swapaxes(-1, -2), atol=1e-10, rtol=0)
            assert np.allclose(data["normalized_G"], data["raw_G"] * 6 /
                               (data["raw_trace"][..., None, None] + 1e-8), atol=1e-10)
            for j, step in enumerate(data["step"]):
                row = dict(group=group, mode=mode, step=int(step), frames=cameras, refresh_seconds=float(data["seconds"][j]),
                           raw_eigenvalue_min=float(data["raw_eig"][j].min()),
                           raw_eigenvalue_max=float(data["raw_eig"][j].max()),
                           normalized_eigenvalue_min=float(data["normalized_eig"][j].min()),
                           normalized_eigenvalue_max=float(data["normalized_eig"][j].max()),
                           min_rank=int(data["rank"][j].min()), rank_below_six=int((data["rank"][j] < 6).sum()))
                for name in ("raw_trace", "normalized_trace", "condition", "damped_condition"):
                    row.update({f"{name}_min": float(data[name][j].min()),
                                f"{name}_median": float(np.median(data[name][j])),
                                f"{name}_max": float(data[name][j].max())})
                aggregate.append(row)
                for i, frame in enumerate(data["frame_ids"]):
                    spectrum = dict(group=group, mode=mode, step=int(step), frame_id=int(frame),
                                    rank=int(data["rank"][j, i]))
                    for field in ("raw_trace", "normalized_trace", "condition", "damped_condition"):
                        spectrum[field] = float(data[field][j, i])
                    for field in ("raw_eig", "normalized_eig", "singular"):
                        spectrum.update({f"{field}_{k+1}": float(x) for k, x in enumerate(data[field][j, i])})
                    spectra.append(spectrum)
    table("pullback_metric_statistics", aggregate)
    table("metric_eigenvalues", spectra)
    write_json(RESULTS / "raw_metric_manifest.json", raw_files)
    return aggregate, spectra


def val_reference():
    split = read(ROOT / "results/step9_preflight_replica_recovery_v1/train_val_split_manifest.json")
    root = Path(split["scenes"]["office_2"]["root"])
    receipt = read(root.parents[1] / "capture/office_2/data_audit.json")
    frames = [f for f in load_capture(root, receipt)["frames"] if f["split"] == "val"]
    return frames, torch.tensor([f["T_c2w"] for f in frames], dtype=torch.float32)


def gather():
    train, pose, render, updates, comparisons, summaries = [], [], [], [], [], {}
    values = {}
    frames, reference = val_reference()
    assets = read(RESULTS / "asset_manifest.json")
    for group in GROUPS:
        local = OUTPUTS / "formal" / group
        row = read(local / "completion.json")
        for name, expected in row["checkpoint_sha256"].items():
            assert sha(local / name) == expected
        summaries[group] = row
        train_stats = logs(local / "train.jsonl")
        assert [r["step"] for r in train_stats] == list(range(1, 3001))
        assert all(r["pose_enabled"] == (r["step"] > 600) for r in train_stats)
        train.extend(dict(group=group, **r) for r in train_stats)
        pose.append(dict(group=group, mode="train", scope="ATE", offset=0, **row["train_pose"]))
        for mode in ("train", *MODES):
            recorded = train_stats if mode == "train" else logs(local / f"{mode}.jsonl")
            if mode != "train":
                assert [r["step"] for r in recorded] == list(range(1, 301))
            for item in recorded:
                if not item["pose_enabled"]:
                    continue
                updates.append(dict(group=group, mode=mode, step=item["step"], **{k: v for k, v in item.items()
                                    if k not in {"step", "pose_enabled", "index", "photo", "total", "geo_loss", "latent_loss",
                                                 T, R, "translation_mae_m", "rotation_geodesic_mae_deg"}}))
        for mode in MODES:
            evaluation = local / mode / "evaluation.json"
            assert sha(evaluation) == row["val"][mode]["evaluation_sha256"]
            ev = read(evaluation)
            scores = ev["pose_estimated"]
            initial = ev["pose_initial"]
            pose.extend([dict(group=group, mode=mode, scope="ATE", offset=0, **scores),
                         dict(group=group, mode=mode, scope="noisy_initial", offset=0, **initial)])
            for track, stats in ev["pose_by_trajectory"].items():
                pose.append(dict(group=group, mode=mode, scope="trajectory_ATE", track=track, offset=0, **stats["estimated"]))
            estimate = torch.load(local / f"{mode}_pose.pt", weights_only=True, map_location="cpu")
            rpes = {k: rpe(estimate, reference, frames, k) for k in (1, 3, 5)}
            pose.extend(dict(group=group, mode=mode, scope="RPE", offset=k, **v) for k, v in rpes.items())
            vals = {**scores, **{f"rpe{k}_{m}": v[m] for k,v in rpes.items() for m in (T,R)}}
            for camera_mode in ("gt_camera", "estimated_camera"):
                details = ev["rendering"][camera_mode]
                assert details["camera_mode"] == camera_mode and len(details["per_view"]) == len(frames)
                render.append(dict(group=group, mode=mode, camera_mode=camera_mode, **details["mean"]))
                vals.update({f"{camera_mode}_{k}": details["mean"][k] for k in ("PSNR", "SSIM", "LPIPS")})
            values[group, mode] = vals
    for group in GROUPS:
        for key in values[group, "method_active"]:
            b, a = (values[group, mode][key] for mode in MODES)
            comparisons.append(dict(group=group, metric=key, physical_only=b, method_active=a, active_minus_physical=a - b))
    for m, group in (("G1", "P0"), ("C1", "P4")):
        past = assets["historical_step9"][m]
        pose.append(dict(group=f"Step9_{m}", mode="physical_only", scope="ATE", offset=0, **past["pose"]))
        for cm, v in past["rendering"].items():
            render.append(dict(group=f"Step9_{m}", mode="physical_only", camera_mode=cm, **v))
    table("training_metrics", train)
    table("pose_metrics", pose)
    table("render_metrics", render)
    table("pose_update_direction", updates)
    table("validation_comparison", comparisons)
    write_json(RESULTS / "execution_summary.json", summaries)
    return train, updates, values, summaries


def figures(train, updates, values, spectra):
    FIGURES.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        fig.savefig(FIGURES / f"{name}.png", dpi=170)
        plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained")
    for g in ("P2", "P3"):
        rows = [r for r in spectra if r["group"] == g and r["mode"] == "train" and r["step"] == 1]
        for ax, key, title in zip(axs, ("singular", "raw_eig", "normalized_eig"),
                                  ("Jacobian singular values", "Raw pullback", "Trace-normalized pullback")):
            a = np.array([[r[f"{key}_{i}"] for i in range(1, 7)] for r in rows])
            q1, median, q3 = np.percentile(a, (25, 50, 75), axis=0)
            ax.plot(range(1, 7), median, "o-", label=f"{g} {LABELS[g]}", color=COLORS[g])
            ax.fill_between(range(1, 7), q1, q3, alpha=.18, color=COLORS[g])
            ax.set(yscale="log", xlabel="Ordered component", title=title)
    axs[0].legend(frameon=False, fontsize=8)
    save(fig, "jacobian_pullback_spectra")

    fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.5), layout="constrained")
    for g in GROUPS:
        rows = [r for r in train if r["group"] == g and T in r]
        x = [r["step"] for r in rows]
        for ax, key, ylabel in zip(axs, (T, R, "photo"), ("TRAIN translation RMSE (m)", "TRAIN rotation RMSE (°)", "L1 + DSSIM")):
            ax.plot(x, [r[key] for r in rows], lw=1, label=g, color=COLORS[g])
            ax.set(xlabel="Iteration", ylabel=ylabel)
            ax.axvline(600, color="grey", lw=.6)
    axs[0].legend(frameon=False, fontsize=8)
    save(fig, "training_pose_convergence")

    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for g in GROUPS:
        rows = [r for r in updates if r["group"] == g and r["mode"] == "train"]
        for ax, key, label in zip(axs, ("preconditioned_gradient_angle_deg", "applied_update_angle_deg"),
                                  ("Gradient → preconditioned gradient (°)", "−Gradient → applied update (°)")):
            x = [r["step"] for r in rows[49::50]]
            y = [np.mean([r[key] for r in rows[i:i+50]]) for i in range(0, len(rows), 50)]
            ax.plot(x, y, label=g, color=COLORS[g])
            ax.set(xlabel="Iteration", ylabel=label)
    axs[0].legend(frameon=False, fontsize=8)
    save(fig, "pose_update_direction")

    fig, axs = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained")
    for ax, key, label in zip(axs, (T, R, "estimated_camera_PSNR"),
                              ("Translation RMSE (m)", "Rotation RMSE (°)", "Estimated camera PSNR (dB)")):
        for i, g in enumerate(GROUPS):
            a, b = [values[g, mode][key] for mode in MODES]
            ax.plot([i-.11,i+.11], [a,b], c=COLORS[g])
            ax.scatter(i-.11, a, marker="o", color=COLORS[g], label="Physical-only" if not i else None)
            ax.scatter(i+.11, b, marker="D", color=COLORS[g], label="Method-active" if not i else None)
        ax.set(xticks=list(range(len(GROUPS))), xticklabels=GROUPS, ylabel=label)
    axs[0].legend(frameon=False, fontsize=8)
    save(fig, "validation_comparison")

    fig, axs = plt.subplots(2, 6, figsize=(13, 3.8), layout="constrained")
    for i, camera in enumerate(("gt_camera", "estimated_camera")):
        for j, g in enumerate(GROUPS):
            with Image.open(OUTPUTS / "formal" / g / "method_active" / camera / "022_target_render.png") as im:
                w, h = im.size
                axs[i, j+1].imshow(im.crop((w//2, 0, w, h)))
                if j == 0:
                    axs[i, 0].imshow(im.crop((0, 0, w//2, h)))
            if i == 0:
                axs[i, j+1].set_title(g)
        axs[i, 0].set_ylabel(camera.replace("_"," "))
    axs[0, 0].set_title("VAL target")
    for ax in axs.flat:
        ax.set(xticks=[], yticks=[])
        ax.spines[:].set_visible(False)
    save(fig, "validation_rendering")


def decide(values, updates, summary):
    margin = (.0001, .01)
    def contrast(control):
        a, b = values["P2", "method_active"], values[control, "method_active"]
        gain = [b[k] - a[k] for k in (T, R)]
        return dict(gain_translation_m=gain[0], gain_rotation_deg=gain[1],
                    better=any(d > m for d,m in zip(gain, margin)) and all(d >= -m for d,m in zip(gain, margin)),
                    close=all(abs(d) <= m for d,m in zip(gain, margin)))
    pairs = {g: contrast(g) for g in ("P0", "P1", "P3", "P4")}
    p1, p3, p4 = [pairs[g] for g in ("P1", "P3", "P4")]
    case = ("A" if p1["better"] and p3["better"] else "B" if p1["better"] else
            "C" if p4["better"] and p1["close"] else "D" if not any(p["better"] for p in pairs.values()) else "MIXED")
    write_json(RESULTS / "decision.json", dict(status="COMPLETE", case=case, paired_method_active=pairs,
               sample_size=1, test_access=False, automatic_followup=False))
    audit = read(RESULTS / "jacobian_autograd_fd_audit.json")
    lock = read(RESULTS / "protocol_lock.json")
    lines = ["# Step10B 拉回度量位姿优化", "",
             "office_2 / seed401 的五组均通过 30 步 Smoke，并各完成 3000 步 TRAIN 和两种模式各 300 步独立 VAL 位姿估计。"
             "五组共用 Step9 的噪声位姿、图像采样、RGB-D 边和初始高斯。历史初始高斯按原种子重建，所有初值经历史哈希验证。", "",
             "## Jacobian 与优化更新", ""]
    for method, records in audit["methods"].items():
        error = max(max(row["right_relative_frobenius"].values()) for row in records)
        lines.append(f"- {method} 的右局部 Autograd 与中心差分最大相对 Frobenius 误差为 {error:.3g}，8 个相机均为秩 6。")
    for group in ("P2", "P3"):
        rows = [row for row in updates if row["group"] == group and row["mode"] == "train"]
        desc = sum(r["proposed_directional_derivative"] < 0 for r in rows)
        restarted = sum(r["momentum_restarts"] for r in rows)
        lines.append(f"- {group} 的 {desc}/{len(rows)} 个 TRAIN 位姿更新在施加累计上限前满足下降方向检查，"
                     f"相机级动量重置共 {restarted} 次。")
    lines.extend(["", "P1 以首步 Adam 在同一批 TRAIN 相机上的无量纲中位更新量为参考。"
                  "三种预条件优化使用相同动量、累计修正上限和下降方向检查。"
                  "反向动量按相机重置为当前预条件梯度，累计修正后实际方向另作记录。"
                  "P2/P3 仅改变位姿更新，P4 复用了历史 C1 隐空间损失。", "",
                  "| 组 | η | TRAIN 平均预条件梯度夹角 | TRAIN 平均实际更新夹角 | 训练耗时 (s) |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for g in GROUPS:
        rows = [r for r in updates if r["group"] == g and r["mode"] == "train"]
        eta = f"{lock['eta'][g]:.5g}" if g in lock["eta"] else "Adam"
        lines.append(f"| {g} | {eta} | {np.mean([r['preconditioned_gradient_angle_deg'] for r in rows]):.3f}° | "
                     f"{np.mean([r['applied_update_angle_deg'] for r in rows]):.3f}° | {summary[g]['train']['seconds']:.2f} |")
    lines.extend(["", "| 组 | TRAIN 位姿更新 (s) | TRAIN 度量刷新 (s) | Physical-only VAL (s) | Method-active VAL (s) |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for g in GROUPS:
        tr, val = summary[g]["train"], summary[g]["val"]
        lines.append(f"| {g} | {tr['pose_update_seconds']:.2f} | {tr['refresh_seconds']:.2f} | "
                     f"{val['physical_only']['seconds']:.2f} | {val['method_active']['seconds']:.2f} |")
    lines.extend(["", "训练耗时计整个 Gaussian 和位姿联合阶段。独立的位姿更新计时包括步长变换和回缩，"
                  "不含共享的损失反传。分组使用同型号 A100，耗时受 GPU 共享负载影响。", "",
                  "预条件梯度夹角比较 g_u 与 P g_u。实际更新夹角比较 −g_u 与应用动量和修正上限后的位姿步。"
                  "原始和归一化后的度量矩阵、每相机谱、刷新时间均已归档。", "",
                  "## VAL 位姿和渲染", "",
                  "| 模式 | 方法 | 平移 RMSE (mm) | 旋转 RMSE (°) | RPE k=5 平移 (mm) | RPE k=5 旋转 (°) | GT PSNR | 估计 PSNR |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for mode in MODES:
        for g in GROUPS:
            row = values[g, mode]
            lines.append(f"| {mode} | {g} {LABELS[g]} | {row[T]*1000:.3f} | {row[R]:.4f} | {row['rpe5_'+T]*1000:.3f} | "
                         f"{row['rpe5_'+R]:.4f} | {row['gt_camera_PSNR']:.3f} | {row['estimated_camera_PSNR']:.3f} |")
    outcome = {
        "A": "P2 在 Method-active VAL 优于单位度量与 MLP 度量，单场景结果支持进一步检验。",
        "B": "P2 优于单位度量，尚未显示超出 MLP 度量的额外收益。",
        "C": "P2 优于历史 DeepLie 损失组，单位度量组的表现接近 P2。",
        "D": "P2 未在两项主指标的锁定规则下胜过任何对照，当前实现缺少下游改善的证据。",
        "MIXED": "P2 在对照之间的收益和退化方向混合，尚未显示明确的 DeepLie 局部度量优势。",
    }
    lines += ["", "## 科研判断", "", f"本轮归类为 **{case}**。{outcome[case]}",
              "主要判断按训练前锁定的 Method-active VAL 双 RMSE 规则，"
              "平移和旋转比较幅度分别为 0.1 mm 和 0.01°。结果仅覆盖一个场景、一个种子。",
              "", "| P2 相对 | 平移收益 (mm) | 旋转收益 (°) | 结论 |", "| --- | ---: | ---: | --- |"]
    for g, v in pairs.items():
        lines.append(f"| {g} | {v['gain_translation_m']*1000:+.3f} | {v['gain_rotation_deg']:+.4f} | "
                     f"{'改善' if v['better'] else '接近' if v['close'] else '无明确改善'} |")
    a, b = (values["P2", mode] for mode in MODES)
    control_phys = values["P0", "physical_only"]
    control_ident = values["P1", "method_active"]
    source = read(RESULTS / "asset_manifest.json")["historical_step9"]
    replay = values["P0", "physical_only"]
    history = source["G1"]["pose"]
    lines += ["", f"P0 重跑相对历史 Step9 G1 的 Physical-only VAL 平移和旋转 RMSE 差为 "
              f"{(replay[T]-history[T])*1000:+.4f} mm 和 {replay[R]-history[R]:+.5f}°。"]
    lines += ["", f"P2 启用度量后的 VAL 平移和旋转 RMSE 相对其 Physical-only 结果分别变化 "
              f"{(b[T]-a[T])*1000:+.3f} mm 和 {b[R]-a[R]:+.4f}°。"
              f"在共用 Adam 的 Physical-only VAL，P2 相对 P0 的平移和旋转 RMSE 收益分别为 "
              f"{(control_phys[T]-a[T])*1000:+.3f} mm 和 {control_phys[R]-a[R]:+.4f}°。"
              f"Method-active VAL 的 k=5 RPE 相对 P1 收益为 {(control_ident['rpe5_'+T]-b['rpe5_'+T])*1000:+.3f} mm "
              f"和 {control_ident['rpe5_'+R]-b['rpe5_'+R]:+.4f}°。"
              "GT 相机和估计相机渲染分别取值，逐相机与逐轨迹指标保留在服务器。", "",
              "没有重新训练先验或生成新的图像、运动边。TEST 未访问。", "",
              "复现入口为 `6dof/scripts/step10b/run.py`。传入固定 Step9-2 工作区、历史 Step6A 6dof 源目录、"
              "本地 VGG16 权重和可用 A100 编号。正式结果由 `6dof/scripts/step10b/report.py` 汇总。"
              "原始矩阵、恢复用 checkpoint 和逐视角数据保留在服务器。", ""]
    (RESULTS / "diagnosis.md").write_text("\n".join(lines))


if __name__ == "__main__":
    torch.set_num_threads(4)
    _, spectra = metric_archive()
    train, updates, values, summaries = gather()
    figures(train, updates, values, spectra)
    decide(values, updates, summaries)
