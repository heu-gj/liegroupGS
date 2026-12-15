"""Create comparisons, figures, preregistered decision, and plain-language report."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/shares2/zhangqun/LiePoseGS")
OUT = ROOT / "6dof/outputs/MS_SE3_DeepLie/step4C4B4_metric_equivariance_pcgrad_pilot"
OLD = ROOT / "6dof/outputs/MS_SE3_DeepLie/step4C4A_time_diagnostic_v1"
WEIGHTS = {"reconstruction": 1.0, "metric": 0.1, "equivariance": 1.0}


def read_json(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def number(value):
    if value in (None, ""):
        return None
    return float(value)


def write_json(name, value):
    with (OUT / name).open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def write_csv(name, records):
    fields = list(dict.fromkeys(key for record in records for key in record))
    with (OUT / name).open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def relative_change(before, after):
    return 100 * (after - before) / before


def paired(baseline, treatment, keys):
    index = {tuple(record[key] for key in keys): record for record in baseline}
    for treatment_row in treatment:
        key = tuple(treatment_row[k] for k in keys)
        if key in index:
            yield key, index[key], treatment_row


def gradient_table():
    output = []
    sources = {
        "Control": OLD / "raw/gradient_conflict_step200.csv",
        "PCGrad": OUT / "raw/gradient_conflict_step200.csv",
    }
    for condition, path in sources.items():
        for record in rows(path):
            a, b = record["loss_a"], record["loss_b"]
            norm_a, norm_b = float(record["norm_a"]), float(record["norm_b"])
            output.append({
                "condition": condition,
                "global_step": 200,
                "scene": record["scene"],
                "batch_id": record["batch_id"],
                "parameter_scope": record["scope"],
                "loss_a": a,
                "loss_b": b,
                "cosine": float(record["cosine"]),
                "conflict": record["conflict"],
                "unweighted_norm_a": norm_a,
                "unweighted_norm_b": norm_b,
                "weight_a": WEIGHTS[a],
                "weight_b": WEIGHTS[b],
                "weighted_norm_a": norm_a * WEIGHTS[a],
                "weighted_norm_b": norm_b * WEIGHTS[b],
                "weighted_norm_ratio_a_over_b": norm_a * WEIGHTS[a] / max(norm_b * WEIGHTS[b], 1e-30),
                "fixed_batch_is_independent_replication": False,
            })
    write_csv("gradient_conflict.csv", output)
    summary = {}
    for condition in ["Control", "PCGrad"]:
        for pair in [("reconstruction", "metric"), ("reconstruction", "equivariance"), ("metric", "equivariance")]:
            selected = [r for r in output if r["condition"] == condition and (r["loss_a"], r["loss_b"]) == pair]
            summary[(condition, *pair)] = {
                "mean_cosine": float(np.mean([r["cosine"] for r in selected])),
                "median_cosine": float(np.median([r["cosine"] for r in selected])),
                "std_population": float(np.std([r["cosine"] for r in selected])),
                "conflict_batches": sum(str(r["conflict"]).lower() == "true" for r in selected),
                "total_batches": len(selected),
                "mean_weighted_norm_a": float(np.mean([r["weighted_norm_a"] for r in selected])),
                "mean_weighted_norm_b": float(np.mean([r["weighted_norm_b"] for r in selected])),
            }
    return output, summary


def pose_table():
    baseline = rows(OLD / "raw/pose_step200.csv")
    treatment = rows(OUT / "raw/pose_step200.csv")
    metrics = ["translation_RMSE_m", "translation_MAE_m", "rotation_RMSE_deg", "rotation_MAE_deg"]
    output = []
    for key, before, after in paired(baseline, treatment, ["scene", "split"]):
        for metric in metrics:
            b, a = float(before[metric]), float(after[metric])
            output.append({"scene": key[0], "split": key[1], "metric": metric, "Control": b, "PCGrad": a,
                           "PCGrad_minus_Control": a - b, "relative_change_percent": relative_change(b, a),
                           "interpretation": "latent_to_pose_reconstruction_not_RGB_localization"})
    write_csv("pose_reconstruction_comparison.csv", output)
    return output


def equivariance_table():
    baseline = rows(OLD / "raw/equivariance_step200.csv")
    treatment = rows(OUT / "raw/equivariance_step200.csv")
    output = []
    for key, before, after in paired(baseline, treatment, ["scene", "split", "source", "motion_group"]):
        if before["normalized_equivariance_RMSE"] in (None, "") or after["normalized_equivariance_RMSE"] in (None, ""):
            continue
        b, a = float(before["normalized_equivariance_RMSE"]), float(after["normalized_equivariance_RMSE"])
        output.append({"scene": key[0], "split": key[1], "source": key[2], "motion_group": key[3],
                       "n": int(after["n"]), "Control": b, "PCGrad": a, "PCGrad_minus_Control": a - b,
                       "relative_change_percent": relative_change(b, a)})
    write_csv("equivariance_comparison.csv", output)
    return output


def rotation_table():
    raw = rows(OUT / "raw/rotation_bucket_step200.csv")
    control = [r for r in raw if r["condition"] == "Control"]
    treatment = [r for r in raw if r["condition"] == "PCGrad"]
    output = []
    for key, before, after in paired(control, treatment, ["scene", "split", "angle_bin_deg", "axis"]):
        if before["normalized_equivariance_RMSE"] in (None, "") or after["normalized_equivariance_RMSE"] in (None, ""):
            continue
        b, a = float(before["normalized_equivariance_RMSE"]), float(after["normalized_equivariance_RMSE"])
        output.append({"scene": key[0], "split": key[1], "angle_bin_deg": key[2], "axis": key[3], "n": int(after["n"]),
                       "Control": b, "PCGrad": a, "PCGrad_minus_Control": a - b,
                       "relative_change_percent": relative_change(b, a)})
    write_csv("rotation_bucket_comparison.csv", output)
    return output


def jacobian_table():
    baseline = [r for r in rows(OLD / "raw/jacobian_step200.csv") if r["split"] == "val"]
    treatment = [r for r in rows(OUT / "raw/jacobian_step200.csv") if r["split"] == "val"]
    metrics = ["rank", "condition"] + [f"sv{k}" for k in range(1, 7)] + [
        f"{axis}_sensitivity" for axis in ["rho_x", "rho_y", "rho_z", "phi_x", "phi_y", "phi_z"]
    ]
    output = []
    for key, before, after in paired(baseline, treatment, ["scene", "split", "frame_id"]):
        row = {"scene": key[0], "split": key[1], "frame_id": key[2]}
        for metric in metrics:
            b, a = float(before[metric]), float(after[metric])
            row[f"Control_{metric}"] = b
            row[f"PCGrad_{metric}"] = a
            row[f"delta_{metric}"] = a - b
        output.append(row)
    write_csv("jacobian_comparison.csv", output)
    return output


def rank_table():
    baseline_rank = rows(OLD / "raw/rank_step200.csv")
    treatment_rank = rows(OUT / "raw/rank_step200.csv")
    baseline_spectrum = rows(OLD / "raw/spectrum_step200.csv")
    treatment_spectrum = rows(OUT / "raw/spectrum_step200.csv")
    rank_index_b = {(r["scene"], r["split"]): r for r in baseline_rank}
    rank_index_t = {(r["scene"], r["split"]): r for r in treatment_rank}
    output = []
    for key, before, after in paired(baseline_spectrum, treatment_spectrum, ["scene", "split", "PC"]):
        rk = (key[0], key[1])
        rb, rt = rank_index_b[rk], rank_index_t[rk]
        output.append({
            "scene": key[0], "split": key[1], "PC": int(key[2]),
            "Control_eigenvalue": float(before["eigenvalue"]), "PCGrad_eigenvalue": float(after["eigenvalue"]),
            "Control_variance_fraction": float(before["variance_fraction"]), "PCGrad_variance_fraction": float(after["variance_fraction"]),
            "Control_cumulative_fraction": float(before["cumulative_fraction"]), "PCGrad_cumulative_fraction": float(after["cumulative_fraction"]),
            "Control_effective_rank": float(rb["effective_rank"]), "PCGrad_effective_rank": float(rt["effective_rank"]),
            "Control_PC1_fraction": float(rb["PC1_fraction"]), "PCGrad_PC1_fraction": float(rt["PC1_fraction"]),
            "decision_role": "auxiliary_diagnostic_only",
        })
    write_csv("rank_spectrum_comparison.csv", output)
    return output


def find_eq(records, scene, source, group):
    return next(r for r in records if r["scene"] == scene and r["split"] == "val" and r["source"] == source and r["motion_group"] == group)


def summarize(grad_summary, pose, eq, jacobian, rank):
    baseline_rows = rows(OLD / "raw/jacobian_summary_step200.csv")
    treatment_rows = rows(OUT / "raw/jacobian_summary_step200.csv")
    jac_summary = {}
    for key, before, after in paired(baseline_rows, treatment_rows, ["scene", "split"]):
        if key[1] != "val":
            continue
        jac_summary[key[0]] = {
            "Control_rank6_count": int(before["rank6_count"]), "PCGrad_rank6_count": int(after["rank6_count"]), "n": int(after["n"]),
            "Control_condition_max": float(before["condition_max"]), "PCGrad_condition_max": float(after["condition_max"]),
            "condition_relative_change_percent": relative_change(float(before["condition_max"]), float(after["condition_max"])),
            "Control_minimum_singular_value": float(before["minimum_singular_value_min"]),
            "PCGrad_minimum_singular_value": float(after["minimum_singular_value_min"]),
        }
    metric_eq_control = grad_summary[("Control", "metric", "equivariance")]
    metric_eq_pcgrad = grad_summary[("PCGrad", "metric", "equivariance")]
    mechanism = metric_eq_pcgrad["mean_cosine"] > metric_eq_control["mean_cosine"] and metric_eq_pcgrad["conflict_batches"] < metric_eq_control["conflict_batches"]

    pose_val = [r for r in pose if r["split"] == "val" and r["metric"] in {"translation_RMSE_m", "rotation_RMSE_deg"}]
    pose_checks = {f"{r['scene']}_{r['metric']}": r["relative_change_percent"] <= 2.0 for r in pose_val}
    pose_macro_improvement = float(np.mean([-r["relative_change_percent"] for r in pose_val]))
    eq_scene = {scene: find_eq(eq, scene, "2B_frozen_pairs", "all_frozen_pairs") for scene in ["office_0", "office_1"]}
    eq_checks = {scene: eq_scene[scene]["relative_change_percent"] <= 2.0 for scene in eq_scene}
    eq_macro_improvement = float(np.mean([-eq_scene[scene]["relative_change_percent"] for scene in eq_scene]))
    large_scene = {scene: find_eq(eq, scene, "4C3_fixed_synthetic_probe", "large_rotation/all") for scene in ["office_0", "office_1"]}
    large_checks = {scene: large_scene[scene]["relative_change_percent"] <= 2.0 for scene in large_scene}
    jac_rank_checks = {scene: value["PCGrad_rank6_count"] == value["n"] == 45 for scene, value in jac_summary.items()}
    jac_condition_checks = {scene: value["condition_relative_change_percent"] <= 10.0 for scene, value in jac_summary.items()}
    nondegradation = all(pose_checks.values()) and all(eq_checks.values()) and all(large_checks.values()) and all(jac_rank_checks.values()) and all(jac_condition_checks.values())
    actual_benefit = eq_macro_improvement >= 3.0 or pose_macro_improvement >= 3.0
    if mechanism and nondegradation and actual_benefit:
        decision = "A"
        label = "Pilot通过"
    elif mechanism and nondegradation:
        decision = "B"
        label = "Pilot部分通过"
    else:
        decision = "C"
        label = "Pilot失败"
    training = rows(OUT / "training_log.csv")
    projection = {
        "updates": len(training),
        "conflicting_updates": sum(r["conflict"].lower() == "true" for r in training),
        "mean_raw_cosine": float(np.mean([float(r["metric_equivariance_cosine_before"]) for r in training])),
        "mean_projected_cosine": float(np.mean([float(r["metric_equivariance_cosine_after"]) for r in training])),
        "max_global_gradient_before_clip": max(float(r["global_gradient_norm_before_clip"]) for r in training),
        "clipped_updates": sum(float(r["gradient_clip_coefficient"]) < 0.999999 for r in training),
    }
    rec_eq = {condition: grad_summary[(condition, "reconstruction", "equivariance")] for condition in ["Control", "PCGrad"]}
    rec_metric = {condition: grad_summary[(condition, "reconstruction", "metric")] for condition in ["Control", "PCGrad"]}
    ranks = {}
    for scene in ["office_0", "office_1"]:
        row = next(r for r in rank if r["scene"] == scene and r["split"] == "val" and r["PC"] == 1)
        ranks[scene] = {k: row[k] for k in ["Control_effective_rank", "PCGrad_effective_rank", "Control_PC1_fraction", "PCGrad_PC1_fraction"]}
    failures = [key for key, passed in pose_checks.items() if not passed] + [f"equivariance_{k}" for k, v in eq_checks.items() if not v] + [f"large_probe_{k}" for k, v in large_checks.items() if not v] + [f"jacobian_rank_{k}" for k, v in jac_rank_checks.items() if not v] + [f"jacobian_condition_{k}" for k, v in jac_condition_checks.items() if not v]
    summary = {
        "status": "completed_global_step200_stopped",
        "decision": decision,
        "decision_label": label,
        "reason": "Mechanism and actual equivariance benefit passed, but the preregistered nondegradation gate failed because office_0 val translation RMSE worsened by more than 2%." if decision == "C" else "See gate details.",
        "mechanism_gate_pass": mechanism,
        "nondegradation_gate_pass": nondegradation,
        "actual_benefit_gate_pass": actual_benefit,
        "failed_nondegradation_checks": failures,
        "metric_equivariance_fixed_batches": {"Control": metric_eq_control, "PCGrad": metric_eq_pcgrad},
        "conflict_transfer": {"Reconstruction_Equivariance": rec_eq, "Reconstruction_Metric": rec_metric},
        "training_projection": projection,
        "pose_val": pose_val,
        "equivariance_val_frozen_pairs": eq_scene,
        "large_rotation_probe": large_scene,
        "equivariance_macro_improvement_percent": eq_macro_improvement,
        "pose_four_RMSE_macro_improvement_percent": pose_macro_improvement,
        "jacobian_val": jac_summary,
        "effective_rank_auxiliary": ranks,
        "effective_rank_is_success_gate": False,
        "optimizer_updates": 100,
        "end_global_step": 200,
        "no_post200_updates": True,
        "Control_retrained": False,
        "test_used": False,
        "GPU_used": False,
        "3DGS_run": False,
        "next_action": "Stop this loss-coordination branch under the preregistered rule; do not tune PCGrad. Return to the physical SE(3)+RGB-D camera-optimization line for the next research decision.",
    }
    return summary


def write_baseline_table(summary):
    records = []
    for condition, values in summary["metric_equivariance_fixed_batches"].items():
        records.append({"category": "gradient", "scene": "macro_six_fixed_batches", "metric": "Metric-Equivariance mean cosine", "condition": condition, "value": values["mean_cosine"]})
        records.append({"category": "gradient", "scene": "macro_six_fixed_batches", "metric": "Metric-Equivariance conflict batches", "condition": condition, "value": values["conflict_batches"]})
    for record in summary["pose_val"]:
        records.append({"category": "pose_reconstruction", "scene": record["scene"], "metric": record["metric"], "condition": "Control", "value": record["Control"]})
        records.append({"category": "pose_reconstruction", "scene": record["scene"], "metric": record["metric"], "condition": "PCGrad", "value": record["PCGrad"]})
    for scene, record in summary["equivariance_val_frozen_pairs"].items():
        records.append({"category": "equivariance", "scene": scene, "metric": "val all frozen pairs RMSE", "condition": "Control", "value": record["Control"]})
        records.append({"category": "equivariance", "scene": scene, "metric": "val all frozen pairs RMSE", "condition": "PCGrad", "value": record["PCGrad"]})
    for scene, record in summary["jacobian_val"].items():
        for condition in ["Control", "PCGrad"]:
            records.append({"category": "Jacobian", "scene": scene, "metric": "condition_max", "condition": condition, "value": record[f"{condition}_condition_max"]})
            records.append({"category": "Jacobian", "scene": scene, "metric": "rank6_count", "condition": condition, "value": record[f"{condition}_rank6_count"]})
    write_csv("baseline_vs_pcgrad.csv", records)


def figures(summary, gradient, pose, eq, jacobian, rank):
    training = rows(OUT / "training_log.csv")
    steps = np.array([int(r["global_step"]) for r in training])
    raw_cos = np.array([float(r["metric_equivariance_cosine_before"]) for r in training])
    projected_cos = np.array([float(r["metric_equivariance_cosine_after"]) for r in training])
    fig, ax = plt.subplots(figsize=(9, 5)); ax.plot(steps, raw_cos, label="raw"); ax.plot(steps, projected_cos, label="projected"); ax.axhline(0, color="black", lw=1); ax.set(xlabel="global step", ylabel="Metric–Eq cosine", title="Per-update symmetric projection"); ax.legend(); fig.tight_layout(); fig.savefig(OUT / "figures/metric_eq_projection.png", dpi=170); plt.close(fig)
    window = 10
    conflict = (raw_cos < 0).astype(float)
    rolling = np.convolve(conflict, np.ones(window) / window, mode="valid")
    fig, ax = plt.subplots(figsize=(9, 5)); ax.plot(steps[window - 1:], rolling); ax.set(xlabel="global step", ylabel="10-step conflict fraction", ylim=(-0.02, 1.02), title="Training Metric–Eq conflict"); fig.tight_layout(); fig.savefig(OUT / "figures/gradient_conflict_training.png", dpi=170); plt.close(fig)
    primary_pose = [r for r in pose if r["split"] == "val" and r["metric"] in {"translation_RMSE_m", "rotation_RMSE_deg"}]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4));
    for ax, metric in zip(axes, ["translation_RMSE_m", "rotation_RMSE_deg"]):
        selected = [r for r in primary_pose if r["metric"] == metric]; x = np.arange(2); width = .35
        ax.bar(x-width/2, [r["Control"] for r in selected], width, label="Control"); ax.bar(x+width/2, [r["PCGrad"] for r in selected], width, label="PCGrad"); ax.set_xticks(x, [r["scene"] for r in selected]); ax.set_title(metric); ax.legend()
    fig.suptitle("Validation latent-to-pose reconstruction"); fig.tight_layout(); fig.savefig(OUT / "figures/pose_reconstruction_comparison.png", dpi=170); plt.close(fig)
    selected = [summary["equivariance_val_frozen_pairs"][scene] for scene in ["office_0", "office_1"]]; x=np.arange(2); width=.35
    fig, ax=plt.subplots(figsize=(7,4)); ax.bar(x-width/2,[r["Control"] for r in selected],width,label="Control"); ax.bar(x+width/2,[r["PCGrad"] for r in selected],width,label="PCGrad"); ax.set_xticks(x,["office_0","office_1"]); ax.set_ylabel("normalized RMSE"); ax.set_title("Unseen-trajectory validation equivariance"); ax.legend(); fig.tight_layout(); fig.savefig(OUT/"figures/equivariance_comparison.png",dpi=170); plt.close(fig)
    selected=[summary["jacobian_val"][scene] for scene in ["office_0","office_1"]]; fig,ax=plt.subplots(figsize=(7,4)); ax.bar(x-width/2,[r["Control_condition_max"] for r in selected],width,label="Control"); ax.bar(x+width/2,[r["PCGrad_condition_max"] for r in selected],width,label="PCGrad"); ax.set_xticks(x,["office_0","office_1"]); ax.set_ylabel("max condition number"); ax.set_title("Validation six-axis Jacobian"); ax.legend(); fig.tight_layout(); fig.savefig(OUT/"figures/jacobian_condition_comparison.png",dpi=170); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4));
    for ax,scene in zip(axes,["office_0","office_1"]):
        selected=[r for r in rank if r["scene"]==scene and r["split"]=="val"]; pcs=[r["PC"] for r in selected]
        ax.semilogy(pcs,[max(r["Control_eigenvalue"],1e-12) for r in selected],marker="o",label="Control"); ax.semilogy(pcs,[max(r["PCGrad_eigenvalue"],1e-12) for r in selected],marker="o",label="PCGrad"); ax.set_title(scene); ax.set_xlabel("PC"); ax.set_ylabel("eigenvalue"); ax.legend()
    fig.suptitle("Validation latent spectrum (auxiliary only)"); fig.tight_layout(); fig.savefig(OUT/"figures/rank_spectrum_comparison.png",dpi=170); plt.close(fig)


def diagnosis(summary):
    pose = {f"{r['scene']}_{r['metric']}": r for r in summary["pose_val"]}
    eq = summary["equivariance_val_frozen_pairs"]
    jac = summary["jacobian_val"]
    grad = summary["metric_equivariance_fixed_batches"]
    text = f"""# Step4C4B-4 Metric–Equivariance 梯度协调 Pilot

## 最终判定：C，Pilot失败

PCGrad 确实改变了优化机制，也带来了明确的等变性收益；但它没有通过训练前冻结的非劣化门槛。office_0 验证平移 RMSE 从 {pose['office_0_translation_RMSE_m']['Control']:.6f} m 上升到 {pose['office_0_translation_RMSE_m']['PCGrad']:.6f} m，恶化 {pose['office_0_translation_RMSE_m']['relative_change_percent']:.2f}%，超过预注册的2%边界。因此按协议判定 No-Go，不继续修改 PCGrad，也不扩大随机种子或训练预算。

## 梯度机制

同一组六个固定 train-only batch 上，原始 Metric–Equivariance 平均余弦从 {grad['Control']['mean_cosine']:.6f} 移到 {grad['PCGrad']['mean_cosine']:.6f}，冲突从 {grad['Control']['conflict_batches']}/6 降为 {grad['PCGrad']['conflict_batches']}/6，机制门槛通过。100个训练更新中有 {summary['training_projection']['conflicting_updates']} 步触发投影；投影只作用于共享 Encoder，Decoder 与 Gauge 保持原总 Loss 梯度。

冲突发生了部分转移：Reconstruction–Equivariance 从 {summary['conflict_transfer']['Reconstruction_Equivariance']['Control']['mean_cosine']:.6f}、{summary['conflict_transfer']['Reconstruction_Equivariance']['Control']['conflict_batches']}/6 变为 {summary['conflict_transfer']['Reconstruction_Equivariance']['PCGrad']['mean_cosine']:.6f}、{summary['conflict_transfer']['Reconstruction_Equivariance']['PCGrad']['conflict_batches']}/6。这说明只协调 Metric–Eq 并没有使三目标关系整体改善。

## 实际几何指标

|场景|指标|Control|PCGrad|相对变化|
|---|---|---:|---:|---:|
|office_0|Val translation RMSE (m)|{pose['office_0_translation_RMSE_m']['Control']:.6f}|{pose['office_0_translation_RMSE_m']['PCGrad']:.6f}|{pose['office_0_translation_RMSE_m']['relative_change_percent']:+.2f}%|
|office_0|Val rotation RMSE (deg)|{pose['office_0_rotation_RMSE_deg']['Control']:.6f}|{pose['office_0_rotation_RMSE_deg']['PCGrad']:.6f}|{pose['office_0_rotation_RMSE_deg']['relative_change_percent']:+.2f}%|
|office_1|Val translation RMSE (m)|{pose['office_1_translation_RMSE_m']['Control']:.6f}|{pose['office_1_translation_RMSE_m']['PCGrad']:.6f}|{pose['office_1_translation_RMSE_m']['relative_change_percent']:+.2f}%|
|office_1|Val rotation RMSE (deg)|{pose['office_1_rotation_RMSE_deg']['Control']:.6f}|{pose['office_1_rotation_RMSE_deg']['PCGrad']:.6f}|{pose['office_1_rotation_RMSE_deg']['relative_change_percent']:+.2f}%|
|office_0|Val equivariance RMSE|{eq['office_0']['Control']:.6f}|{eq['office_0']['PCGrad']:.6f}|{eq['office_0']['relative_change_percent']:+.2f}%|
|office_1|Val equivariance RMSE|{eq['office_1']['Control']:.6f}|{eq['office_1']['PCGrad']:.6f}|{eq['office_1']['relative_change_percent']:+.2f}%|

两场景等变性宏平均改善 {summary['equivariance_macro_improvement_percent']:.2f}%，超过3%实际收益门槛。大角度固定探针也改善。位姿四项 RMSE 的宏平均改善为 {summary['pose_four_RMSE_macro_improvement_percent']:.2f}%，没有达到3%。这里的位姿指标是 latent→pose 重建，不是 RGB 相机定位。

六轴 Jacobian 在两个场景均保持45/45满秩；最大条件数从 {jac['office_0']['Control_condition_max']:.3f}/{jac['office_1']['Control_condition_max']:.3f} 降到 {jac['office_0']['PCGrad_condition_max']:.3f}/{jac['office_1']['PCGrad_condition_max']:.3f}。局部六自由度可辨识性没有退化。

## Effective rank

office_0 验证 effective rank 从 {summary['effective_rank_auxiliary']['office_0']['Control_effective_rank']:.4f} 变为 {summary['effective_rank_auxiliary']['office_0']['PCGrad_effective_rank']:.4f}；office_1 从 {summary['effective_rank_auxiliary']['office_1']['Control_effective_rank']:.4f} 变为 {summary['effective_rank_auxiliary']['office_1']['PCGrad_effective_rank']:.4f}。这些数值仅描述 latent 能量集中，未参与成功判定，也不据此建议修改网络或 Loss。

## 研究结论

本实验排除了“只要消除 Metric–Eq 冲突，所有几何指标都会改善”的简单假设。PCGrad 明显改善等变性和 Jacobian 条件，但 office_0 平移恢复越过非劣界，且 Reconstruction–Eq 冲突加重。单 seed 和六个固定 batch 不能证明普遍因果，但预注册 No-Go 已足以停止当前 Loss 协调分支。

下一步不应继续调 PCGrad、Loss 权重或 Variance Loss。按协议转回物理 SE(3) 与 RGB-D 相对运动观测的相机优化主线，利用已有可靠边与图结构开展最小、独立的局部优化验证。本阶段未启动该后续实验。

## 执行边界

从同一 C0 seed401 step100 模型和完整 Adam 状态受控续训，原始 Pair、顺序、曝光、Normalization、网络、Loss 数值与预算均未改变；历史 RNG 缺失已披露。恰好100次 optimizer.step，global step200停止。未读取test、未使用GPU、未运行3DGS、未重训Control。
"""
    (OUT / "diagnosis.md").write_text(text)


def main():
    completion = read_json(OUT / "audit/run_completion.json")
    assert completion["global_step"] == 200 and completion["optimizer_updates"] == 100 and completion["no_post200_updates"]
    gradient, gradient_summary = gradient_table()
    pose = pose_table()
    eq = equivariance_table()
    rotation = rotation_table()
    jacobian = jacobian_table()
    rank = rank_table()
    summary = summarize(gradient_summary, pose, eq, jacobian, rank)
    write_json("summary.json", summary)
    write_baseline_table(summary)
    figures(summary, gradient, pose, eq, jacobian, rank)
    diagnosis(summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
