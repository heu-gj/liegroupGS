"""Descriptive Step14A-S scores. The caller fixes the branch before scoring.

Each path is already in its first-camera frame. No scale, alignment, model,
or hyperparameter is inferred from labels here. Shape uses each path's own
RMS distance from frame zero, retaining the original camera axes.
"""
import csv
import json
from pathlib import Path

import numpy as np

from step14a.metrics import HORIZONS, checked, errors

SCALE = ("B0", "B0-S", "B0-L")
ARMS = ("B1", "B2", "B3")
REFERENCE = {"metric": "B0-L", "rotation": "B0", "scale_only": None}
T, R, S = "translation_rmse_mm", "rotation_rmse_deg", "shape_rmse"
MT, MR, MS = "motion_rmse_mm", "motion_rmse_deg", "motion_shape_rmse"
RT, RR, RS = "translation_rpe_mm", "rotation_rpe_deg", "shape_rpe"
ALL = "ALL"


def _radius(x):
    return np.sqrt(np.mean(np.sum(x[..., :3, 3] ** 2, axis=-1), axis=-1))


def _divisor(x):
    # Match the correction chart for purely rotational paths (zero shape).
    r = _radius(x)
    return np.where(r > 0, r, 1.)


def _validated(gt, pred, methods, mode):
    names = sorted(gt)
    if not names or ALL in gt or set(pred) != set(methods) or any(set(p) != set(gt) for p in pred.values()):
        raise ValueError("Missing, unexpected or mismatched trajectories or methods")

    def stack(rows):
        x = np.stack([checked(rows[n]) for n in names])
        if not np.allclose(x[:, 0], np.eye(4), atol=2e-5, rtol=0):
            raise ValueError("Expected first-camera-normalized poses")
        return x

    p = {m: stack(pred[m]) for m in methods}
    raw = p["B0"]
    radius = _radius(raw)
    for m in SCALE[1:]:
        corrected_radius = _radius(p[m])
        factor = corrected_radius / np.where(radius > 0, radius, 1.)
        if (np.any((radius > 0) != (corrected_radius > 0))
                or not np.allclose(p[m][..., :3, :3], raw[..., :3, :3], atol=2e-6, rtol=0)
                or not np.allclose(p[m][..., :3, 3], raw[..., :3, 3] * factor[:, None, None],
                                   atol=2e-6, rtol=2e-6)):
            raise ValueError(f"{m} must change scale alone, by one positive factor per trajectory")
    if mode == "rotation" and any(not np.allclose(p[m][..., :3, 3], raw[..., :3, 3],
                                                 atol=2e-7, rtol=2e-7) for m in ARMS):
        raise ValueError("Rotation correction changed B0 translations")
    return names, stack(gt), p


def _errors(gt, x):
    """Compute frame and body-relative norms, never crossing path boundaries."""
    rg = _divisor(gt)[:, None, None]
    rx = _divisor(x)[:, None, None]

    def one(g, p):
        t, a = errors(g, p)
        shape = np.linalg.norm(g[..., :3, 3] / rg - p[..., :3, 3] / rx, axis=-1)
        return t * 1000, a, shape

    def motion(y, k):
        return np.linalg.inv(y[:, :-k]) @ y[:, k:]

    return one(gt, x), {k: one(motion(gt, k), motion(x, k)) for k in HORIZONS}


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def _measures(fields, values, method, mode):
    """Keep B0's arbitrary one-unit-as-metre diagnostic outside metric columns."""
    t, r, s = fields
    use_mm = method in SCALE[1:] or (method in ARMS and mode == "metric")
    return {t: values[0] if use_mm else None, r: values[1], s: values[2],
            "native_as_m_" + t: values[0] if method == "B0" else None}


def _score(gt, pred, method, mode, names):
    frame, motion = _errors(gt, pred)
    scores, horizons = {}, {}
    for i, name in enumerate([*names, ALL]):
        idx = slice(None) if name == ALL else i
        per_k = []
        for k, fields in motion.items():
            values = [_rms(e[idx]) for e in fields]
            per_k.append(values)
            horizons[name, k] = dict(pairs=fields[0][idx].size,
                                     **_measures((RT, RR, RS), values, method, mode))
        scores[name] = dict(frames=frame[0][idx].size,
                            **_measures((T, R, S), [_rms(e[idx]) for e in frame], method, mode),
                            **_measures((MT, MR, MS), [_rms(e) for e in zip(*per_k)], method, mode))
        mm = scores[name][T]
        scores[name]["ate_m"] = None if mm is None else mm / 1000
    return scores, horizons


def _pooled(scores, names):
    summary = dict(scores[ALL])
    for suffix, field in [("mm", T), ("deg", R), ("shape", S)]:
        values = [scores[n][field] for n in names]
        valid = summary[field] is not None
        summary["median_trajectory_" + suffix] = float(np.median(values)) if valid else None
        summary["worst_trajectory_" + suffix] = max(values) if valid else None
        summary["worst_id_" + suffix] = names[int(np.argmax(values))] if valid else None
    return summary


def _differences(ref, candidate, fields):
    return {"delta_" + key: candidate[key] - ref[key]
            if ref[key] is not None and candidate[key] is not None else None for key in fields}


def _compare(ref, candidate, names, scores, horizons, meta, tables):
    a, b = scores[ref], scores[candidate]
    info = dict(**meta, reference=ref, candidate=candidate)
    for n in [*names, ALL]:
        delta = _differences(a[n], b[n], (T, R, S, MT, MR, MS))
        tables["paired_comparison"].append(dict(**info, trajectory=n, **delta))
        for k in HORIZONS:
            x, y = horizons[ref][n, k], horizons[candidate][n, k]
            tables["paired_rpe"].append(dict(**info, trajectory=n, k=k, pairs=x["pairs"],
                                             **_differences(x, y, (RT, RR, RS))))
    paired = _differences(a[ALL], b[ALL], (T, R, S, MT, MR, MS))
    for key in (T, R, S, MT, MR, MS):
        if paired["delta_" + key] is None:
            continue
        diff = np.array([b[n][key] - a[n][key] for n in names])
        # Numerical ties account for float32/64 serialization of identical poses.
        tol = 1e-4 if key in (T, MT) else 1e-6
        wins, losses = int(sum(diff < -tol)), int(sum(diff > tol))
        stability = dict(improved=wins, worse=losses, tied=len(names)-wins-losses,
                         tolerance=tol, median_delta=float(np.median(diff)),
                         largest_delta=float(max(diff)), largest_delta_id=names[int(diff.argmax())])
        tables["trajectory_stability"].append(dict(**info, metric=key, **stability))
        paired[key] = stability
    return paired


def _write(folder, tables):
    for name, rows in tables.items():
        with (folder / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def evaluate(train_gt, train_preds, val_gt, val_preds, out, figs, mode):
    """Return a JSON-serializable summary. No choices are made from VAL."""
    if mode not in REFERENCE:
        raise ValueError("Unknown branch")
    if len(train_gt) != 14 or len(val_gt) != 3 or set(train_gt) & set(val_gt):
        raise ValueError("Expected 14 TRAIN and 3 disjoint VAL paths")
    reference = REFERENCE[mode]
    methods = SCALE + ARMS if reference else SCALE
    comparisons = [("B0-S", "B0-L")]
    if reference:
        comparisons += [(reference, m) for m in ARMS] + [("B1", "B3"), ("B2", "B3")]
    report = dict(mode=mode, reference=reference, paired={},
                  sign="candidate minus reference, negative means lower error",
                  scale_scope="B0 native units. B0-S and B0-L estimate metres from TRAIN only. "
                              "Scale inputs are out-of-fold on TRAIN. Correction scores on TRAIN are in-sample.",
                  shape="Position divided by own RMS radius about frame zero, including frame zero.")
    tables = {t: [] for t in ["train_pose_metrics", "val_pose_metrics", "multihorizon_rpe",
                              "paired_comparison", "paired_rpe", "trajectory_stability"]}
    scores, horizons = {}, {}
    for split, gt, pred in [("TRAIN", train_gt, train_preds), ("VAL", val_gt, val_preds)]:
        names, g, p = _validated(gt, pred, methods, mode)
        meta = dict(scene="office_2", seed=401, mode=mode, split=split)
        scores[split], horizons[split], report[split], report["paired"][split] = {}, {}, {}, {}
        for m in methods:
            s, h = _score(g, p[m], m, mode, names)
            scores[split][m], horizons[split][m] = s, h
            report[split][m] = _pooled(s, names)
            for name, row in s.items():
                tables[split.lower()+"_pose_metrics"].append(dict(**meta, trajectory=name, method=m, **row))
            for (name, k), row in h.items():
                tables["multihorizon_rpe"].append(dict(**meta, trajectory=name, method=m, k=k, **row))
        for a, b in comparisons:
            report["paired"][split][b + "_vs_" + a] = _compare(
                a, b, names, scores[split], horizons[split], meta, tables)
    out, figs = Path(out), Path(figs)
    out.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    _write(out, tables)
    (out / "scoring_summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _plot(figs, scores, horizons["VAL"], reference, mode)
    (out / "diagnosis.md").write_text(_diagnosis(report, scores["VAL"], horizons["VAL"]), encoding="utf-8")
    return report


def _plot(figs, scores, horizons, reference, mode):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    style = {"B0": ("#444653", "o"), "B0-S": ("#D16419", "s"), "B0-L": ("#036B8D", "o"),
             "B1": ("#8C5797", "^"), "B2": ("#01865F", "s"), "B3": ("#214CC7", "D")}

    def draw(stem, title, rows, methods):
        fig = Figure(figsize=(8.8, 3.7), constrained_layout=True)
        FigureCanvasAgg(fig)
        fig.suptitle(title + "    /    office_2 · seed 401", fontsize=11)
        for i, (ax, (labels, ylabel, series)) in enumerate(zip(fig.subplots(1, 2), rows)):
            x = np.array(labels) if isinstance(labels[0], int) else np.arange(len(labels))
            for j, m in enumerate(methods):
                color, marker = style[m]
                if isinstance(labels[0], int):
                    ax.plot(x, series(m), color=color, lw=1.6, marker=marker, ms=4.7, label=m)
                else:
                    width = .8 / len(methods)
                    ax.bar(x + width * (j - (len(methods)-1)/2), series(m), color=color,
                           width=.92 * width, label=m)
            ax.set_axisbelow(True)
            ax.set_xticks(x, labels, rotation=50 if len(labels) > 8 else 0, fontsize=8)
            ax.set_ylabel(ylabel, fontsize=9)
            ax.tick_params(axis="y", labelsize=8)
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", alpha=.24)
            ax.spines[["top", "right"]].set_visible(False)
            if not i:
                ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), frameon=False,
                          ncol=len(methods), fontsize=8)
        for ext in ("png", "pdf"):
            fig.savefig(figs / f"{stem}.{ext}", dpi=300, bbox_inches="tight")

    def paths(split, key, label):
        values = scores[split]
        names = list(values["B0"])
        return names, label, lambda m: [values[m][n][key] for n in names]

    def rpe(key, label):
        return HORIZONS, label, lambda m: [horizons[m][ALL, k][key] for k in HORIZONS]

    draw("scale_estimates", "Position RMSE with estimated scale",
         [paths("TRAIN", T, "TRAIN out-of-fold (mm)"), paths("VAL", T, "VAL (mm)")], SCALE[1:])
    if not reference:
        # Positive scale alone leaves all rotations and shape errors unchanged.
        draw("native_pose", "VAL · Native VGGT in first-camera coordinates",
             [paths("VAL", R, "Rotation RMSE (°)"), paths("VAL", S, "Shape RMSE (unitless)")], ("B0",))
        draw("multihorizon_rpe", "VAL · Estimated-scale RPE by frame separation k",
             [rpe(RT, "Translation RMSE (mm)"), rpe(RR, "Rotation RMSE (°), identical")], SCALE[1:])
    else:
        methods = (reference, *ARMS)
        metric = mode == "metric"
        label = "Estimated scale" if metric else "Rotation only"
        draw("correction", f"VAL · {label} · absolute errors",
             [paths("VAL", T, "Position RMSE (mm)") if metric else paths("VAL", R, "Rotation RMSE (°)"),
              paths("VAL", R, "Rotation RMSE (°)") if metric else paths("VAL", S, "Fixed shape RMSE (unitless)")],
             methods)
        draw("multihorizon_rpe", f"VAL · {label} · RPE by frame separation k",
             [rpe(RT, "Translation RMSE (mm)") if metric else rpe(RS, "Relative shape RMSE (unitless)"),
              rpe(RR, "Rotation RMSE (°)")], methods)


def _table(header, rows):
    def line(values):
        return "| " + " | ".join(str(x) for x in values) + " |"
    return "\n".join([line(header), line(["---"] * len(header)), *map(line, rows)])


def _diagnosis(report, scores, horizons):
    ref = report["reference"]
    base = report["VAL"]["B0"]
    paragraphs = [
        "# Step14A-S · office_2 / seed 401",
        "14 条 TRAIN、3 条 VAL，每条 15 帧，各自固定首帧。每项 RMSE 先汇总平方误差再开方，"
        "含固定的首帧。VAL 真值仅用于评分，未做真值拟合或模型选择。"
        "[VGGT 的训练数据](https://arxiv.org/html/2503.11651v1#S3.SS4) 包含 Replica，"
        "具体帧重叠未知。不能据此主张独立 TEST 或零样本泛化。",
        "## 尺度估计",
        f"原始 B0 在 VAL 的旋转 RMSE 为 {base[R]:.4f}°，无量纲形状 RMSE 为 {base[S]:.5g}。"
        f"若假定每单位等于一米，"
        f"位置数值偏差为 {base['native_as_m_' + T]:.3f} mm。该假设仅用于诊断。"
        "B0-S 使用 TRAIN 投影倍率的中位数，B0-L 用 TRAIN 标定的岭回归预测倍率。"
        "两者在 TRAIN 上均为按完整轨迹留一的折外预测，VAL 使用全部 TRAIN 标定后冻结的估计量。"
        "下表按估计尺度报告位置 RMSE，无法据此保证恢复了真实尺度。",
        _table(["划分", "方法", "汇总 mm", "轨迹中位 mm", "最坏 mm", "最坏轨迹"],
               [[s, m, f"{d[T]:.3f}", f"{d['median_trajectory_mm']:.3f}", f"{d['worst_trajectory_mm']:.3f}",
                 d["worst_id_mm"]] for s in ("TRAIN", "VAL") for m in SCALE[1:] for d in [report[s][m]]]),
    ]
    for split in ("TRAIN", "VAL"):
        d = report["paired"][split]["B0-L_vs_B0-S"]
        paragraphs.append(f"{split} 中，B0-L 相对 B0-S 的汇总误差变化为 {d['delta_' + T]:+.3f} mm。"
                          f"逐轨迹改善 {d[T]['improved']} 条、恶化 {d[T]['worse']} 条、"
                          f"持平 {d[T]['tied']} 条。")
    paragraphs.append("轨迹形状按各自 15 个相机中心距首帧的均方根半径归一化，保留首帧坐标轴。半径为零时形状取零。"
                      "相对误差仅比较同一轨迹内相隔 k 帧的相机局部运动。"
                      "综合 RPE 对 1、2、3、5、8、10 六个跨度的均方误差等权平均后开方。")
    if ref is None:
        paragraphs.append("本次仅评分尺度估计，未选择模型或比较修正网络。")
        methods, pos, motion, unit = SCALE[1:], T, RT, "mm"
    else:
        metric = report["mode"] == "metric"
        methods = (ref, *ARMS)
        pos, motion, unit = (T, RT, "mm") if metric else (S, RS, "无量纲")
        paragraphs.extend([
            "## 估计尺度下的六自由度修正" if metric else "## 非公制旋转修正",
            ("三个修正模型都接收 B0-L。仅相对 B0-L 的变化可归入修正阶段，"
             "位置误差按估计尺度换算。" if metric else
             "三个修正模型仅修正 B0 的旋转，原始平移固定。形状误差不应改变，"
             "局部相对位移的方向仍受相机朝向影响。此分支无法证明米制位姿修正。") +
            "B1 在修正阶段用 MLP 替代显式群作用，B2 只监督单步运动及隐空间关系，"
            "B3 使用六跨度监督。三者均复用 D1 初始化。修正网络的 TRAIN 分数是训练集内表现。",
            "下表为 VAL 汇总误差差值，候选减参照，负值表示改善。胜、平、负以轨迹为单位，"
            "位置或形状在前，旋转在后。计数容差为 0.0001 mm 或 0.000001 度及无量纲单位。",
        ])
        rows = []
        for method, baseline in [(m, ref) for m in ARMS] + [("B3", "B1"), ("B3", "B2")]:
            d = report["paired"]["VAL"][method+"_vs_"+baseline]
            def count(key):
                return "/".join(str(d[key][k]) for k in ("improved", "tied", "worse"))
            rows.append([method, baseline, f"{d['delta_'+pos]:+.5g}", f"{d['delta_'+R]:+.5g}",
                         f"{d['delta_'+(MT if metric else MS)]:+.5g}", f"{d['delta_'+MR]:+.5g}",
                         count(pos), count(R)])
        delta = report["paired"]["VAL"]["B3_vs_" + ref]
        translation = f"位置 RMSE 变化 {delta['delta_'+T]:+.4g} mm，" if metric else ""
        paragraphs.append(f"B3 相对共享输入 {ref}，{translation}"
                          f"旋转 RMSE 变化 {delta['delta_'+R]:+.4g}°，"
                          f"六跨度旋转 RPE 变化 {delta['delta_'+MR]:+.4g}°。"
                          f"旋转误差改善 {delta[R]['improved']} 条轨迹，恶化 {delta[R]['worse']} 条。")
        paragraphs.append(_table(["候选", "参照", "位置或形状 " + unit, "旋转 °", "相对位移 " + unit,
                                  "相对旋转 °", "位置或形状胜平负", "旋转胜平负"], rows))
    paragraphs.extend([
        "## VAL 逐轨迹表现与相对误差",
        f"各单元依次为位置或形状 RMSE（{unit}）和旋转 RMSE（度）。ALL 为全部 45 帧汇总。"
        "第二张表按跨度汇总相对误差。",
        _table(["轨迹", *methods], [[n, *(f"{scores[m][n][pos]:.5g} / {scores[m][n][R]:.5g}" for m in methods)]
                                   for n in scores["B0"]]),
        _table(["跨度 k", *methods], [[k, *(f"{horizons[m][ALL,k][motion]:.5g} / "
                                           f"{horizons[m][ALL,k][RR]:.5g}" for m in methods)] for k in HORIZONS]),
        "仅报告一个场景和一个随机种子。保留全部退化项，暂停扩展和 3DGS 接入，等待科研决策。"
    ])
    return "\n\n".join(paragraphs) + "\n"
