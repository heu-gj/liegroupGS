"""Build the compact Step9-1 report and figures from the completed Smoke."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from smoke import BASE_REPORT, EDGE_COUNTS, METHODS, RESULTS, load_capture, read

COLORS = dict(G1="#556575", C1="#16718A", MLP="#BB7541")


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def save(fig, name):
    fig.savefig(RESULTS / f"{name}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_architecture():
    fig, ax = plt.subplots(figsize=(9.4, 2.45))
    ax.set(xlim=(0, 10), ylim=(0, 3.2))
    ax.axis("off")
    ax.text(5, 3, "Matched supervision, different motion operators", ha="center", weight="bold", fontsize=13)
    for group, y, motion in (
        ("C1", 2.05, "Structured SE(3) action\nworld-left motion"),
        ("MLP", .95, "Motion MLP 22 → 16 → 16\nbody-right log motion"),
    ):
        color = COLORS[group]
        ax.text(.05, y, group, color=color, fontsize=12, weight="bold", va="center")
        for x, label in ((2, "Pose encoder\n12 → 64 → 64 → 16"),
                         (5.2, motion), (8.55, "Predicted 16D latent\nSame endpoint target")):
            ax.text(x, y, label, fontsize=9, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=.55", fc="white", ec=color))
        for start, end in ((3.03, 3.92), (6.5, 7.24)):
            ax.annotate("", (end, y), (start, y), arrowprops=dict(arrowstyle="->", color=color))
    ax.text(5, .14, "Both use the 16 → 64 → 64 → 9 decoder, metric loss and variance floor in pretraining.",
            ha="center", fontsize=9)
    save(fig, "architecture_comparison")


def plot_counts(counts):
    fig, ax = plt.subplots(figsize=(6.6, 3.5), layout="constrained")
    for index, name in enumerate(("C1", "MLP")):
        values = [counts[name][k] for k in ("total", "downstream_active")]
        bars = ax.bar(np.arange(2) + (index - .5) * .31, values, width=.31, label=name, color=COLORS[name])
        ax.bar_label(bars, labels=[f"{value:,}" for value in values], padding=4)
    ax.set(xticks=[0, 1], xticklabels=["Pretraining total", "Active in downstream constraint"], ylabel="Parameters",
           ylim=(0, 15000), title="Trainable prior parameter counts")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "parameter_count_comparison")


def plot_gradients(cal):
    labels = ["G1: SE(3)", "C1: DeepLie", "MLP: latent"]
    grads = [cal["geo"], cal["latent"]["C1"], cal["latent"]["MLP"]]
    ratios = [cal["achieved_geo_fraction"], cal["latent"]["C1"]["achieved_fraction"],
              cal["latent"]["MLP"]["achieved_fraction"]]
    x = np.arange(3)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.45), layout="constrained")
    for offset, key, label in ((-.23, "l2", "Combined"), (0, "translation_l2", "Translation"),
                               (.23, "rotation_l2", "Rotation")):
        a.bar(x + offset, [entry[key] for entry in grads], width=.22, label=label)
    a.axhline(cal["photo_median_l2"], ls="--", color="black", lw=1, label="Photo median")
    a.set(ylabel="Pose gradient L2 norm", title="Unweighted TRAIN gradients")
    a.legend(frameon=False, fontsize=8)
    bars = b.bar(x, np.array(ratios) * 100, color=[COLORS[k] for k in METHODS], width=.55)
    b.bar_label(bars, fmt="%.0f%%", padding=3)
    b.set(ylabel="% of median photo gradient", ylim=(0, 19), title="After calibration")
    for ax in (a, b):
        ax.set_xticks(x, labels)
        ax.spines[["top", "right"]].set_visible(False)
    save(fig, "initial_gradient_comparison")


def plot_curves(logs):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    for group, log in logs.items():
        x = [row["step"] for row in log]
        axs[0].plot(x, [row["photometric_loss"] for row in log], color=COLORS[group], label=group)
        live = [row for row in log if row["pose_enabled"]]
        axs[1].plot([row["step"] for row in live], [row["pose_grad_l2"] for row in live],
                    color=COLORS[group], label=group)
    axs[0].axvspan(1, 15.5, color="grey", alpha=.12, label="Gaussian warmup")
    axs[0].set(ylabel="L1 + DSSIM", title="TRAIN photometric loss")
    axs[1].set(ylabel="Pose gradient L2 norm", title="After warmup")
    for ax in axs:
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("3DGS step")
    save(fig, "smoke_loss_curves")


def plot_trajectory():
    scene = read(BASE_REPORT)["scenes"]["office_2"]
    root = Path(scene["root"])
    receipt = read(root.parents[1] / "capture/office_2/data_audit.json")
    manifest = load_capture(root, receipt)
    poses = {frame["frame_id"]: np.array(frame["T_c2w"])[:3, 3] for frame in manifest["frames"]}
    fig, ax = plt.subplots(figsize=(6.1, 5), layout="constrained")
    for split, color in (("train", COLORS["C1"]), ("val", COLORS["MLP"])):
        for index, ids in enumerate(scene["split"][split].values()):
            xyz = np.stack([poses[i] for i in ids])
            ax.plot(xyz[:, 0], xyz[:, 2], color=color, alpha=.7, lw=1.4,
                    label=split.upper() if index == 0 else None)
            ax.scatter(xyz[0, 0], xyz[0, 2], s=9, color=color)
    ax.set(xlabel="Capture world X (m)", ylabel="Capture world Z (m)", title="office_2 frozen camera trajectories")
    ax.set_aspect("equal")
    ax.legend(frameon=False)
    save(fig, "camera_trajectory")


def main():
    smoke = read(RESULTS / "smoke_report.json")
    counts = read(RESULTS / "parameter_count_comparison.json")
    cal = read(RESULTS / "gradient_calibration_audit.json")
    edges = read(RESULTS / "rgbd_edge_manifest.json")
    priors = read(RESULTS / "prior_smoke_metrics.json")["summary"]
    logs = {group: rows(RESULTS / f"{group}_3dgs_train.jsonl") for group in METHODS}
    plot_architecture()
    plot_counts(counts)
    plot_gradients(cal)
    plot_curves(logs)
    plot_trajectory()

    lines = ["# Step9-1 协议锁定与 Smoke", "",
             "本轮仅执行 office_2 / seed401。C1 和 MLP 各完成 200 步短程预训练。"
             "G1、C1、MLP 各完成 30 步 3DGS，前 15 步只更新高斯，随后各完成 30 步独立 VAL 位姿估计。"
             "运行设备为 A100 80GB PCIe，FP32，AMP 和 TF32 均关闭。", "",
             "## 场景与观测覆盖", "",
             "| 场景 | TRAIN/VAL 帧 | TRAIN 边 | VAL 边 | 无 TRAIN 图约束相机 | 无 TRAIN 边轨迹 |",
             "| --- | --- | ---: | ---: | ---: | --- |"]
    for scene in EDGE_COUNTS:
        row = edges[scene]
        train, val = row["train"], row["val"]
        lines.append(f"| {scene} | {row['train_frames']}/{row['val_frames']} | {train['edges']} | {val['edges']} | "
                     f"{len(train['unconstrained_frame_ids'])} | {', '.join(train['tracks_without_edges']) or '无'} |")
    lines.extend(["", "三个场景具备按锁定协议开展配对实验的条件。完全没有观测边的轨迹和图中孤立相机"
                  "继续参与光度优化。原 TRAIN 图的边 ID 和文件哈希保持不变。VAL 观测来自单独的图像与深度匹配，图中也存在部分孤立视角。", "",
                  "## 等监督与标定", "",
                  "C1 与 MLP 使用同一批 TRAIN 位姿、同一份轨迹窗口顺序、相同的 16 维输出、"
                  "重建和防坍缩约束，以及共同的端点隐变量监督。下游的两个先验沿用 Step7 的各自 TRAIN 中心化 latent 向量 RMS 平方归一化。C1 将同一运动表示为世界左作用，"
                  "MLP 接收机身右相对运动的六维对数。两者均递推预测端点，中间帧不重新编码。", "",
                  f"C1 有 {counts['C1']['total']:,} 个参数，MLP 有 {counts['MLP']['total']:,} 个，"
                  f"总参数差为 {counts['total_relative_gap']:.2%}，下游活跃参数差为 {counts['downstream_active_relative_gap']:.2%}。"
                  f"两种先验的最小 VAL Jacobian 秩均为 {priors['C1']['curve'][-1]['jacobian']['min_rank']}，"
                  f"VAL 有效秩分别为 {priors['C1']['curve'][-1]['latent']['val_effective_rank']:.3f} 和 "
                  f"{priors['MLP']['curve'][-1]['latent']['val_effective_rank']:.3f}，通过历史坍缩和有限差分门槛。", "",
                  f"Step7 标定使用前 8 个不同的 TRAIN 相机。光度位姿梯度中位数为 {cal['photo_median_l2']:.6f}。"
                  f"本次 Smoke 权重为 λ_geo = {cal['lambda_geo']:.6f}、λ_C1 = {cal['latent']['C1']['lambda_latent']:.6f}、"
                  f"λ_MLP = {cal['latent']['MLP']['lambda_latent']:.6f}，加权梯度比例为 15%、10%、10%。"
                  "正式单元在各自完成配对预训练后，按同一规则在 TRAIN 上单独标定，并在下游训练前锁定权重。", "",
                  "## 独立 VAL 与 Smoke 验收", "",
                  "VAL 估计器接收独立 RGB-D 观测、受控噪声初始位姿和冻结的 TRAIN 高斯。"
                  "噪声初始化由 GT 加扰动生成，GT 矩阵在估计过程中不可用。三组使用相同的光度加物理约束位姿估计器，"
                  "GT 仅用于初始化和事后评分。Smoke 按共同顺序使用 30 张 VAL 图像做光度更新，全部 45 帧进入评分。"
                  "正式协议固定为 300 次 VAL 更新，并采用固定最终训练步的 checkpoint。", "",
                  "| 组 | Smoke | VAL 平移 RMSE (m) | VAL 旋转 RMSE (°) | GT 相机 PSNR | 估计相机 PSNR |",
                  "| --- | --- | ---: | ---: | ---: | ---: |"])
    for group in METHODS:
        info = smoke["methods"][group]
        error = info["val_pose_estimated"]
        lines.append(f"| {group} | {'PASS' if info['passed'] else 'BLOCKED'} | {error['translation_rmse_m']:.5f} | "
                     f"{error['rotation_geodesic_rmse_deg']:.4f} | {info['gt_camera_rendering']['PSNR']:.3f} | "
                     f"{info['estimated_camera_rendering']['PSNR']:.3f} |")
    lines.extend(["", "三组共用噪声相机、初始高斯、图像顺序和 TRAIN RGB-D 边。高斯均更新，位姿梯度有限且非零，"
                  "两个先验保持冻结。两种渲染模式的逐视角 PSNR、SSIM、LPIPS 与独立 VAL 位姿误差已归档。"
                  "这些短程结果用于验收流程，方法优劣留待九个正式单元判断。", "",
                  "正式训练未启动。三个 VAL 实测边文件、共享初始化和 Smoke checkpoint 保存在服务器。"
                  "本轮没有访问 TEST。", "",
                  "复现入口为 `6dof/scripts/step9_1/smoke.py`，使用 `--source` 指向带冻结 Step6A 源码和协议的 6dof 目录，"
                  "用 `--vgg` 提供已安装的 VGG16 权重。图表由 `6dof/scripts/step9_1/report.py` 生成。", ""])
    (RESULTS / "diagnosis.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
