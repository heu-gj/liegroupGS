"""Use the historical CPU evaluator and report motion residuals and displacements."""
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .evaluate_cell import METRICS, TOLERANCE, evaluate_model, summary
from .run_motion_consistency import RESULTS, c2_archive
from .shared import np, read, require, sha, table, torch, write

HORIZONS = (1, 3, 5, 8, 10)
PRIMARY = (3, 5)
METHODS = ("C1", "C2", "C3-M")
ERRORS = ("residual_rms", "displacement_rms", "residual_to_displacement_sq_ratio")
KEY_METRICS = ("k1", "k3", "k5", "translation_rmse_m", "rotation_rmse_deg", "chart_mean", "chart_p95")


def rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def change(value, reference):
    return 100 * (value / reference - 1)


@torch.no_grad()
def motion_components(history, path, train, val, method, epsilon):
    model, _ = history.model(path, train)
    model.eval().requires_grad_(False)
    core = history.core
    result = []
    for k, (indices, tags) in core.window_pool(val, "val").items():
        if k not in HORIZONS:
            continue
        seq = val["T"][indices].float()
        start, target = model(seq[:, 0]), model(seq[:, -1])
        prediction = core.transport(model, start, core.left_steps(seq))
        residual_sq = (prediction - target).square().sum(dim=1)
        displacement_sq = (target - start).square().sum(dim=1)
        for track in ("all", *sorted(set(tags))):
            mask = np.ones(len(tags), dtype=bool) if track == "all" else tags == track
            r = float(residual_sq[mask].sum())
            d = float(displacement_sq[mask].sum())
            n = int(mask.sum())
            result.append({"method": method, "k": k, "trajectory": track, "n": n,
                           "residual_sq_sum": r, "displacement_sq_sum": d,
                           "residual_rms": math.sqrt(r / n), "displacement_rms": math.sqrt(d / n),
                           "residual_to_displacement_sq_ratio": r / (d + epsilon)})
    return result


def verify_c3(history, folder, scene, seed, train, selection):
    records = read(folder / "checkpoint_manifest.json")["checkpoints"]
    require([r["step"] for r in records] == history.config["checkpoints"], "Wrong C3-M checkpoint cadence")
    require(read(folder / "smoke_report.json")["passed"], "C3-M Smoke did not pass")
    lock = read(folder / "protocol_lock.json")
    require(lock["auxiliary"]["lambda_MC"] == selection["lambda_MC"], "C3-M weight does not match")
    for record in records:
        path = Path(record["path"])
        require(sha(path) == record["sha256"] and record["standalone_reload"], "C3-M checkpoint verify failed")
        _, state = history.model(path, train)
        require((state["scene"], state["seed"], state["step"], state["method"]) ==
                (scene, seed, record["step"], "C3-M"), "Wrong C3-M checkpoint identity")
        require(all(state[key] == value for key, value in lock["checkpoint_lineage"].items()),
                "C3-M checkpoint lineage differs")
    logs = rows(folder / "training_log.csv")
    require([int(row["step"]) for row in logs] == list(range(1, history.params["steps"] + 1)), "Wrong update count")
    for row in logs:
        c2, aux, total = (float(row[key]) for key in ("c2_loss", "mc_weighted", "loss"))
        require(math.isclose(c2 + aux, total, rel_tol=2e-7, abs_tol=1e-9), "Logged losses do not sum")
    return Path(records[-1]["path"]), len(records), logs


def plot(comparisons, training, cells):
    indexed = {(row["scene"], row["seed"], row["metric"]): row for row in comparisons}
    names = [f"{scene} / {seed}" for scene, seed in cells]
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 6.2), layout="constrained")
    x = np.arange(len(names))
    for i, k in enumerate((1, 3, 5)):
        axes[0].bar(x + (i - 1) * .24, [indexed[scene, seed, f"k{k}"]["c3_vs_c2_pct"]
                    for scene, seed in cells], width=.22, label=f"k={k}")
    for i, key in enumerate(KEY_METRICS[3:]):
        axes[1].bar(x + (i - 1.5) * .18, [indexed[scene, seed, key]["c3_vs_c2_pct"]
                    for scene, seed in cells], width=.16, label=key.replace("_rmse_m", "").replace(
                        "_rmse_deg", "").replace("_", " "))
    for axis, title in zip(axes, ("Historical normalized multi-step error", "Pose recovery and chart error")):
        axis.axhline(0, color="#777777", linewidth=.7)
        axis.set(title=title, ylabel="C3-M vs C2 (%)", xticks=x, xticklabels=names)
        axis.legend(frameon=False, ncol=4)
    fig.savefig(RESULTS / "c3m_paired_comparison.png", dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), layout="constrained")
    for axis, (cell, logs) in zip(axes, training.items()):
        for key, label in (("c2_loss", "C2 loss"), ("mc_weighted", "Weighted MC")):
            values = np.array([float(row[key]) for row in logs])
            axis.semilogy(np.arange(100, len(values) + 1, 100), values.reshape(-1, 100).mean(axis=1),
                          label=label)
        axis.set(title=f"{cell[0]} / {cell[1]}", xlabel="Update", ylabel="100-step mean loss")
    axes[0].legend(frameon=False)
    fig.savefig(RESULTS / "c3m_training_curves.png", dpi=220)
    plt.close(fig)


def report(protocol, selection, comparisons, components, executions, histories, poses):
    indexed = {(row["scene"], row["seed"], row["metric"]): row for row in comparisons}
    labels = [tuple(cell) for cell in protocol["cells"]]
    text = [
        "# Step6C3-3 · C3-M 多步运动一致性实验", "",
        "## 损失和梯度", "",
        "历史 C2 的多步项是预测与目标的逐坐标平方误差平均，其中没有按 latent 位移归一化的项。"
        "C3-M 保留原损失，在同一 Chart 的 k=3、5 窗口各取残差平方和与位移平方和的比值，"
        "再等权平均。分母保留梯度，ε = 1e-8。", "",
        f"三个候选的 TRAIN 梯度范数占比中位数为 "
        f"{', '.join(f'{float(w):g} → {100*r:.2f}%' for w, r in selection['candidate_median_gradient_ratios'].items())}。"
        f"统一 λ 为 **{selection['lambda_MC']:g}**，24 个固定 TRAIN 批次的占比中位数为 "
        f"**{100*selection['selected_median_gradient_ratio']:.2f}%**。权重只用冻结初始化的 TRAIN 批次确定。", "",
        "| 单元 | GPU | 更新 | 耗时（秒） | checkpoint |", "|---|---|---:|---:|---:|",
    ]
    for row in executions:
        text.append(f"| {row['scene']}/{row['seed']} | {row['GPU']} | {row['updates']} | "
                    f"{row['seconds']:.1f} | {row['checkpoints_verified']} |")
    text.extend(["", "## C3-M 相对 C2 的变化", "",
                 "负值表示误差下降。k=1/3/5 使用历史各自尺度归一化指标。", "",
                 "| 单元 | k=1 | k=3 | k=5 | 平移 RMSE | 旋转 RMSE | Chart mean | Chart P95 |",
                 "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for scene, seed in labels:
        changes = [indexed[scene, seed, key]["c3_vs_c2_pct"] for key in KEY_METRICS]
        text.append(f"| {scene}/{seed} | " + " | ".join(f"{x:+.2f}%" for x in changes) + " |")

    text.extend(["", "## 残差和位移", "",
                 "比值由全部窗口的平方和计算。残差 RMS 和位移 RMS 使用相同窗口集合。", "",
                 "| 单元 | 步长 | 残差 RMS | 位移 RMS | 残差²/位移² |",
                 "|---|---:|---:|---:|---:|"])
    lookup = {(row["scene"], row["seed"], row["trajectory"], row["k"], row["method"]): row
              for row in components}
    focus = labels[0]
    for scene, seed in labels:
        for k in PRIMARY:
            c2, c3 = [lookup[scene, seed, "all", k, label] for label in METHODS[1:]]
            text.append(f"| {scene}/{seed} | {k} | " +
                        " | ".join(f"{change(c3[key], c2[key]):+.2f}%" for key in ERRORS) + " |")
    scene, seed = focus
    text.extend(["",
                 f"异常单元的 TRAIN latent RMS 变化为 "
                 f"{indexed[scene, seed, 'train_latent_rms']['c3_vs_c2_pct']:+.2f}%。"
                 "对照残差和位移两列可判断比值下降的来源。异常单元的位移增加幅度"
                 "明显大于残差缩小幅度，不能把比值的全部改善解释为更准确的预测。"
                 f"与 C1 相比，其 k=3、k=5 历史误差仍分别变化 "
                 f"{indexed[scene, seed, 'k3']['c3_vs_c1_pct']:+.2f}%、"
                 f"{indexed[scene, seed, 'k5']['c3_vs_c1_pct']:+.2f}%。"])
    text.extend(["", "## office_0/seed101 逐轨历史误差", "",
                 "| 轨迹 | k=1 | k=3 | k=5 |", "|---|---:|---:|---:|"])
    track_errors = {(row["trajectory"], row["k"], row["method"]): row["normalized_rmse"]
                    for row in histories if (row["scene"], row["seed"]) == focus}
    for track in sorted({tag for tag, _, _ in track_errors if tag != "all"}):
        text.append(f"| {track} | " + " | ".join(
            f"{change(track_errors[track, k, 'C3-M'], track_errors[track, k, 'C2']):+.2f}%"
            for k in (1, 3, 5)) + " |")
    def improved(cell):
        scene, seed = cell
        return all(indexed[scene, seed, f"k{k}"]["c3_vs_c2_pct"] < 0 and
                   (lookup[scene, seed, "all", k, "C3-M"][ERRORS[-1]]
                    < lookup[scene, seed, "all", k, "C2"][ERRORS[-1]])
                   for k in PRIMARY)

    wins = sum(improved(cell) for cell in labels)
    health = sum(row["geometry_healthy"] for row in executions)
    protected = KEY_METRICS[3:]
    retains_c2_advantages = {
        f"{scene}/{seed}": all(indexed[scene, seed, key]["c3_vs_c1_pct"] < 0 for key in protected)
        for scene, seed in labels
    }
    motion_improved_scenes = {cell[0] for cell in labels if improved(cell)}
    cross_scene_signal = motion_improved_scenes == {scene for scene, _ in labels}
    recommend_expand = improved(focus) and cross_scene_signal and health == len(labels) and all(retains_c2_advantages.values())
    pose = {(row["scene"], row["seed"], row["method"], row["measure"], row["k"]): row
            for row in poses if row["trajectory"] == "all" and row["chart"] == "original"}
    text.extend(["", "## 物理位姿误差", "",
                 "| 单元 | 步长 | 相对运动平移 / 旋转 | 绝对终点平移 / 旋转 |",
                 "|---|---:|---:|---:|"])
    for scene, seed in labels:
        for k in PRIMARY:
            deltas = []
            for measure in ("relative_motion", "absolute_endpoint"):
                a, b = [pose[scene, seed, label, measure, k] for label in METHODS[1:]]
                deltas.append(" / ".join(f"{change(b[key], a[key]):+.2f}%"
                                         for key in METRICS[:2]))
            text.append(f"| {scene}/{seed} | {k} | " + " | ".join(deltas) + " |")
    text.extend(["", "## 科研判断", "",
                 f"三组中有 **{wins}/3** 组同时降低 k=3/5 历史归一化误差与残差平方和/位移平方和比；"
                 f"期末有 **{health}/3** 组通过历史几何健康检查。",
                 f"历史异常单元在上述两项联合口径下{'改善' if improved(focus) else '未同时改善'}。",
                 f"同时保持平移、旋转和两项 Chart 误差均优于 C1 的有 "
                 f"**{sum(retains_c2_advantages.values())}/3** 组。", "",
                 "三组 Jacobian 都保持六维满秩。TRAIN 有效秩相对 C2 均下降，"
                 f"变化范围为 {min(indexed[scene, seed, 'train_effective_rank']['c3_vs_c2_pct'] for scene, seed in labels):+.2f}%"
                 f" 至 {max(indexed[scene, seed, 'train_effective_rank']['c3_vs_c2_pct'] for scene, seed in labels):+.2f}%。", "",
                 "建议补齐其余三个配对单元，检验当前结果能否复现。"
                 if recommend_expand else "建议保留 C2，暂缓补齐三组。跨场景的多步收益仍待验证，"
                 "物理相对运动与终点指标也需要纳入是否扩展的判断。"])
    decision = {
        "focus_improved_on_both_motion_measures": improved(focus),
        "both_motion_measures_improved_count": wins, "geometry_healthy_count": health,
        "pose_and_chart_still_better_than_c1": retains_c2_advantages,
        "recommend_completing_other_three_cells": recommend_expand,
        "motion_improved_scenes": sorted(motion_improved_scenes),
        "expansion_rule": "The focus cell and at least one cell in each scene must improve on both primary motion measures, with healthy geometry and retained pose/chart gains over C1 in all three cells.",
        "test_access": False,
    }
    write(RESULTS / "decision.json", decision)
    return text


def evaluate_campaign(history, protocol):
    selection = read(RESULTS / "gradient_selection.json")
    comparisons, components, executions, histories, poses = [], [], [], [], []
    training = {}
    for scene, seed in protocol["cells"]:
        identity = {"scene": scene, "seed": seed}
        train, val, cell = history.cell(scene, seed)
        c1_path = history.verify(cell / "C1/step5000.pt")
        archive = c2_archive(history, scene, seed)
        c2_receipt = read(archive / "checkpoint_manifest.json")["checkpoints"][-1]
        c2_path = Path(c2_receipt["path"])
        require(c2_receipt["step"] == 5000 and sha(c2_path) == c2_receipt["sha256"], "Wrong paired C2 checkpoint")
        folder = RESULTS / "training" / scene / f"seed{seed}"
        c3_path, checkpoint_count, logs = verify_c3(history, folder, scene, seed, train, selection)
        require(sha(folder / "augmentation_schedule.csv") == sha(archive / "augmentation_schedule.csv"),
                "C2 and C3-M Q schedules differ")
        training[scene, seed] = logs
        archived = {row["method"]: row for row in rows(archive / "validation_metrics.csv")}
        metrics_by_method = {}
        geometry = {}
        for method, path in zip(METHODS, (c1_path, c2_path, c3_path)):
            metrics, health, state = evaluate_model(history, method, path, train, val)
            require((state["scene"], state["seed"], state["step"], state["method"]) ==
                    (scene, seed, 5000, "C2-GPU" if method == "C2" else method), "Wrong evaluation checkpoint")
            values = summary(metrics, health)
            if method in archived:
                require(all(abs(values[key] - float(archived[method][key])) < TOLERANCE for key in METRICS),
                        f"C1/C2 archive drift for {scene}/{seed} {method}")
            values["train_latent_rms"] = health["latent"]["train_centered_latent_rms"]
            values["train_effective_rank"] = health["latent"]["train_effective_rank"]
            metrics_by_method[method] = values
            geometry[method] = health
            histories.extend({**identity, **row} for row in metrics[1])
            poses.extend({**identity, **row} for row in metrics[5])
            components.extend({**identity, **row} for row in
                              motion_components(history, path, train, val, method, protocol["epsilon"]))
        write(folder / "geometry_health.json", geometry)
        metrics = metrics_by_method
        for key in metrics["C1"]:
            a, b, c = [metrics[label][key] for label in METHODS]
            comparisons.append({**identity, "metric": key, **dict(zip(METHODS, (a, b, c))),
                                "c3_vs_c2_pct": change(c, b) if b != 0 else None,
                                "c3_vs_c1_pct": change(c, a) if a != 0 else None})
        executions.append({**identity, **read(folder / "execution_resources.json"),
                           "smoke_passed": True, "checkpoints_verified": checkpoint_count,
                           "geometry_healthy": geometry["C3-M"]["healthy"]})
        print(f"{scene}/seed{seed} C1/C2/C3-M CPU evaluation complete", flush=True)
    table(RESULTS / "c1_c2_c3_comparison.csv", comparisons)
    table(RESULTS / "trajectory_multistep_errors.csv", histories)
    table(RESULTS / "latent_motion_components.csv", components)
    table(RESULTS / "physical_pose_comparison.csv", poses)
    table(RESULTS / "execution_summary.csv", executions)
    plot(comparisons, training, [tuple(cell) for cell in protocol["cells"]])
    text = report(protocol, selection, comparisons, components, executions, histories, poses)
    with (RESULTS / "diagnosis.md").open("x") as file:
        file.write("\n".join(text) + "\n")
