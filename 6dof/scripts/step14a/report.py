"""Write a descriptive report only after frozen predictions have been scored."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

from .metrics import HORIZONS, METHODS


T, R = "translation_rmse_mm", "rotation_rmse_deg"
MT, MR = "motion_rmse_mm", "motion_rmse_deg"


def _rows(out, filename):
    with (out / filename).open(encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if r["split"] == "VAL"]


def _table(columns, rows):
    def line(fields):
        return "| " + " | ".join(map(str, fields)) + " |"

    return "\n".join([line(columns), line(["---"] * len(columns)), *(line(r) for r in rows)])


def _delta(a, b):
    return {k: float(a[k]) - float(b[k]) for k in (T, R, MT, MR)}


def _change(x, unit):
    return ("下降" if x < 0 else "上升") + f" {abs(x):.4g} {unit}" if x else "持平"


def _comparison(ref, d):
    return (f"B3 相较 {ref}，平移 RMSE {_change(d[T], 'mm')}，旋转 RMSE {_change(d[R], '°')}。"
            f"六跨度平移误差{_change(d[MT], 'mm')}，旋转误差{_change(d[MR], '°')}。")


def _num(x):
    return f"{x:.5g}" if x is not None else "不可辨识"


def _scale_table(scale):
    stats = scale["train_scale_statistics"]
    entries, flagged = [], []
    for name, row in scale["VAL"].items():
        sim = row["sim3_diagnostic"] or {}
        s, radius = sim.get("scale_to_gt"), row["radius_ratio_to_gt"]
        if s is None or radius is None or not (0.8 <= s <= 1.25 and 0.8 <= radius <= 1.25):
            flagged.append(name)
        entries.append([name, _num(s), _num(radius)] + [
            f"{_num(v.get(T))} / {_num(v.get(R))}" for v in
            [row["raw"], row["se3_diagnostic"], sim]])
    text = (f"TRAIN 上 VGGT 到 GT 的拟合倍率中位数为 {stats['median']:.5g}，"
            f"四分位比为 {stats['q3_over_q1']:.5g}。TRAIN 通过预设尺度筛查。"
            "这项检查不能保证单目模型具有稳定的米制尺度。"
            f"VAL 有 {len(flagged)} 条轨迹的倍率或中心化半径比超出 [0.8, 1.25] 或无法估计。"
            "这些诊断未用于推理、调参或排名。\n\n")
    text += _table(["VAL 轨迹", "倍率", "半径比", "原尺度 mm / °", "SE(3) mm / °", "Sim(3) mm / °"], entries)
    return text, flagged


def _direction_table(rows):
    result = []
    for label, axis, unit in [("平移", "needed_translation_axis", "mm"),
                              ("旋转", "needed_rotation_axis", "deg")]:
        for name in sorted({r[axis] for r in rows}):
            group = [r for r in rows if r[axis] == name]
            before, after = [
                math.sqrt(mean(float(r[prefix + unit]) ** 2 for r in group))
                for prefix in ("before_", "after_")]
            n = sum(float(r["after_" + unit]) < float(r["before_" + unit]) for r in group)
            result.append([label, name, len(group), n, _num(before), _num(after), f"{after-before:+.4g}"])
    return _table(["误差", "方向", "帧数", "改善帧数", "B0 RMSE", "B3 RMSE", "差值"], result)


def _centering(rows):
    def better(row):
        return float(row["after_mm"]) < float(row["before_mm"])

    key = "delta_train_center_distance_mm"
    closer = [r for r in rows if float(r[key]) < 0]
    other = [r for r in rows if float(r[key]) >= 0]
    return dict(frames=len(rows), closer=len(closer),
                closer_and_worse=sum(float(r["after_mm"]) > float(r["before_mm"]) for r in closer),
                closer_and_better=sum(map(better, closer)),
                not_closer_and_better=sum(map(better, other)),
                mean_distance_change_mm=mean(float(r[key]) for r in rows))


def diagnose(out, summary):
    """Use the caller's TRAIN and VAL scores. No fitting or model selection."""
    out = Path(out)
    eq = json.loads((out / "equivariance_audit.json").read_text(encoding="utf-8"))
    scale = json.loads((out / "vggt_scale_audit.json").read_text(encoding="utf-8"))
    if not scale["allow_training"]:
        raise ValueError("Pilot report requires a passed TRAIN scale audit")
    val = summary["VAL"]
    contrasts = {m: _delta(val["B3"], val[m]) for m in METHODS[:-1]}
    pose_rows = _rows(out, "val_pose_metrics.csv")
    poses = {(r["trajectory"], r["method"]): r for r in pose_rows}
    rpe = {(int(r["k"]), r["method"]): r for r in _rows(out, "multihorizon_rpe.csv")
           if r["trajectory"] == "ALL"}
    directions = [r for r in _rows(out, "direction_diagnostics.csv") if r["method"] == "B3"]
    paths = sorted(scale["VAL"])
    if (len(paths) != 3 or len(scale["TRAIN"]) != 14 or len(directions) != 42
            or any(int(poses[n, m]["frames"]) != 15 for n in paths for m in METHODS)):
        raise ValueError("Expected all 14 TRAIN and 3 VAL paths with 14 movable frames each")
    details, flagged = _scale_table(scale)
    c = _centering(directions)
    eq_pass = all(eq[s][m]["passed"] for s in ("TRAIN", "VAL") for m in METHODS[1:])
    gains = {m: sum(all(_delta(poses[n, "B3"], poses[n, m])[k] < 0 for k in (T, R))
                    for n in paths) for m in METHODS[:-1]}
    both = all(contrasts["B0"][k] < 0 for k in (T, R))
    if not eq_pass:
        next_step = "至少一项等变性检查失败，应先复核坐标变换与数值实现。"
    elif flagged:
        next_step = "先分析尺度异常轨迹，在 TRAIN 内验证尺度处理后再讨论下游实验。"
    elif not both:
        next_step = "B3 未能同时降低两项绝对位姿误差，应先分析退化项及其轨迹分布。"
    elif not all(d[k] < 0 for d in contrasts.values() for k in (T, R)):
        next_step = "B3 相对 VGGT 的两项绝对误差均下降，但尚未同时优于两组消融，应先核查结构贡献。"
    else:
        next_step = "B3 的两项绝对位姿误差均低于其余方法。可以讨论跨场景复核，仍需独立检验重建收益。"

    report = ["# Step14A 相机位姿修正预实验",
              "本次为 Replica `office_2`、seed 401。三个修正模型分别执行 100 步检查，再从原始初始化执行 "
              "1,000 步 Pilot。14 条 TRAIN 轨迹用于训练，3 条 VAL 轨迹仅在冻结预测后评分，每条 15 帧。"
              "[VGGT 论文第 3.4 节](https://arxiv.org/html/2503.11651v1#S3.SS4) 列出 Replica 作为训练来源，"
              "具体图像的重叠情况未知。结果限于 VAL，不能外推为独立 TEST 或零样本泛化。",
              "**主要观察**  " + _comparison("B0", contrasts["B0"]) + next_step,
              "## 1. VGGT 的初始误差有多大？",
              "B0 为冻结 VGGT。所有方法共用相同 RGB 推理结果。表中每个数值按所有帧先汇总平方误差再开方，"
              "含每条轨迹的固定首帧。ATE 与首帧参考下的平移 RMSE 是同一量，单位不同。",
              _table(["划分", "方法", "平移 mm", "旋转 °", "ATE m", "修正 RMS mm / °"],
                     [[s, m, _num(d[T]), _num(d[R]), _num(d["ate_m"]),
                       f"{d['correction_rms_mm']:.5g} / {d['correction_rms_deg']:.5g}"]
                      for s in ("TRAIN", "VAL") for m in METHODS for d in [summary[s][m]]]),
              "## 2. 坐标与尺度是否一致？",
              "将官方 OpenCV W2C 取逆得到 C2W。GT 和 VGGT 各自以首帧为原点，所有修正共用 VGGT 首帧。"
              "原尺度按一个原生单位等于一米计算。另两列仅在评分时用相机中心拟合刚体或相似变换。"
              "若拟合旋转不唯一，表中对应角度标为不可辨识。拟合后的变化无法单独证明坐标系错误。",
              details,
              "## 3. 历史 D1 能否直接修正位姿？",
              "历史 D1 可以编码位姿并计算隐空间运动关系，但缺少预测局部修正量的输出头。"
              "B3 增加修正头并用 TRAIN 标签再训练。本次未单独评估原 D1 编码后直接解码的误差。",
              "## 4. 加入修正头后 VAL 是否改善？",
              _comparison("B0", contrasts["B0"]) +
              f"两项绝对误差同时下降的轨迹有 {gains['B0']}/3 条。下表列出每条轨迹的平移和旋转 RMSE。",
              _table(["VAL 轨迹", *(m + " mm / °" for m in METHODS)],
                     [[n, *(f"{float(poses[n,m][T]):.5g} / {float(poses[n,m][R]):.5g}" for m in METHODS)]
                      for n in paths]),
              "## 5. DeepLie 是否优于普通 MLP？",
              _comparison("B1", contrasts["B1"]) + f"两项绝对误差同时下降的轨迹有 {gains['B1']}/3 条。"
              "B1 和 B3 共用 D1 初始化、样本顺序、监督数据与训练步数。B1 在修正训练时以 MLP 替代显式隐空间群作用，"
              "仍保留历史 D1 先验与右局部更新。比较范围限于此设置。",
              "## 6. 多跨度监督是否带来收益？",
              _comparison("B2", contrasts["B2"]) + f"两项绝对误差同时下降的轨迹有 {gains['B2']}/3 条。"
              "B2 与 B3 的输入和修正网络相同。B2 的运动和隐空间损失仅监督 k=1，B3 对六个跨度等权。"
              "下表为各跨度 VAL 相对运动误差，综合误差对六个跨度的均方误差取均值后开方。",
              _table(["跨度 k", "帧对", *(m + " mm / °" for m in METHODS)],
                     [[k, rpe[k, "B0"]["pairs"],
                       *(f"{float(rpe[k,m]['translation_rpe_mm']):.5g} / "
                         f"{float(rpe[k,m]['rotation_rpe_deg']):.5g}" for m in METHODS)] for k in HORIZONS]),
              "## 7. 全局刚体变换下是否等变？",
              "比较 `Correct(H @ T)` 与 `H @ Correct(T)` 的最大偏差。数值检查仅覆盖抽样的全局变换，"
              "通过检查本身无法说明修正精度更高。",
              _table(["划分", "方法", "最大平移 m", "最大旋转 rad", "数值检查"],
                     [[s, m, _num(d["max_translation_m"]), _num(d["max_rotation_rad"]),
                       "通过" if d["passed"] else "失败"]
                      for s in ("TRAIN", "VAL") for m in METHODS[1:] for d in [eq[s][m]]]),
              "## 8. 哪些方向改善，哪些仍有误差？",
              "按从 B0 到 GT 所需局部修正的最大分量及其正负号对 VAL 的非首帧分组。"
              "平移用 mm，旋转用度。差值为 B3 减 B0，负值代表改善。各方向帧数有限，"
              "同一路径内的帧存在相关性。分组描述真实观测误差，无法外推至未覆盖的方向。",
              _direction_table(directions),
              f"以相同帧序号的 TRAIN 平均相机位置为中心，B3 修正后距离平均变化为 "
              f"{c['mean_distance_change_mm']:+.4g} mm。{c['frames']} 帧中有 {c['closer']} 帧靠近该中心，"
              f"其中 {c['closer_and_better']} 帧更接近 GT，{c['closer_and_worse']} 帧离 GT 更远。"
              f"另有 {c['not_closer_and_better']} 帧未靠近中心却更接近 GT。"
              "这些计数用于检查向均值收缩的风险，无法单独识别模型的因果机制。",
              "## 9. 是否接入 3DGS？",
              next_step + " 目前仅有一个场景和一个 seed 的位姿评价，尚未测量渲染质量。"
              "按预实验协议在此暂停，等待科研决策，不自动扩展九组或启动 3DGS。"]
    (out / "diagnosis.md").write_text("\n\n".join(report) + "\n", encoding="utf-8")
    return dict(action="pause_for_scientific_review", expand_to_nine=False, start_3dgs=False,
                val_b3_vs=contrasts, delta_sign="B3 minus reference, negative means lower error",
                trajectories_better_in_both=gains, val_b3_both_rmse_lower_than_b0=both,
                val_scale_flags=flagged, equivariance_passed=eq_pass, centering=c,
                interpretation=next_step)
