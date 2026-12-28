"""Frozen Step14B predictions. No GT fitting, model selection or changes to poses.

Names D1 and D6 here denote the one- and six-horizon *correction* arms.
Within each scale source there are 4 comparisons with base and 4 edges
of a 2x2 design. Cross-source comparisons always keep the arm fixed.
"""
import json
from pathlib import Path

import numpy as np

from step14a.metrics import checked, HORIZONS
from step14as.scoring import (
    ALL, T, R, S, MT, MR, MS, RT, RR, RS, _divisor, _errors, _pooled, _rms, _table, _write,
)

INPUTS = ("L", "R")
ARMS = ("base", "M1", "M6", "D1", "D6")
FIELDS = (T, R, S, MT, MR, MS)
RPE = (RT, RR, RS)
# For each pair, the left arm is the candidate and the right one the reference.
EDGES = (("D1", "M1"), ("D6", "M6"), ("M6", "M1"), ("D6", "D1"))
TOL = {k: (1e-4 if k in (T, MT, RT) else 1e-6) for k in (*FIELDS, *RPE)}


def _prepare(gt, pred):
    if set(pred) != set(INPUTS) or any(set(pred[q]) != set(ARMS) for q in INPUTS):
        raise ValueError("Incomplete 2 x 2 design or missing base")
    names = sorted(gt)
    if ALL in names or any(not isinstance(n, str) for n in names):
        raise ValueError("Invalid trajectory IDs")

    def stack(paths):
        if set(paths) != set(gt):
            raise ValueError("Trajectory IDs do not match")
        x = np.stack([checked(paths[n]) for n in names])
        if not np.allclose(x[:, 0], np.eye(4), rtol=0, atol=2e-5):
            raise ValueError("Each path must already be in its first-camera coordinates")
        return x

    g = stack(gt)
    poses = {(q, m): stack(pred[q][m]) for q in INPUTS for m in ARMS}
    l, r = (poses[q, "base"] for q in INPUTS)
    if (not np.allclose(l[..., :3, :3], r[..., :3, :3], rtol=0, atol=2e-6)
            or not np.allclose(l[..., :3, 3] / _divisor(l)[:, None, None],
                               r[..., :3, 3] / _divisor(r)[:, None, None], rtol=2e-6, atol=2e-6)):
        raise ValueError("L/R base trajectories must differ only by positive per-path scales")
    return names, g, poses


def _scores(names, gt, poses):
    # Use precisely the same SE(3) errors and shape convention as Step14A-S.
    frame, motion = _errors(gt, poses)
    by_path, by_k = {}, {}
    for i, name in enumerate([*names, ALL]):
        ix = slice(None) if name == ALL else i
        row = dict(frames=frame[0][ix].size, **{k: _rms(e[ix]) for k, e in zip((T, R, S), frame)})
        for k, values in motion.items():
            by_k[name, k] = dict(pairs=values[0][ix].size,
                                 **{v: _rms(e[ix]) for v, e in zip(RPE, values)})
        for field, key in zip((MT, MR, MS), RPE):
            row[field] = _rms([by_k[name, k][key] for k in HORIZONS])
        row["ate_m"] = row[T] / 1000
        by_path[name] = row
    return by_path, by_k


def _pairs():
    for q in INPUTS:
        for m in ARMS[1:]:
            yield "correction", (q, m), (q, "base")
        for a, b in EDGES:
            yield ("horizon" if a[0] == b[0] else "structure"), (q, a), (q, b)
    for m in ARMS:
        yield "input", ("R", m), ("L", m)


def _tag(a, b):
    return "_".join(a) + "_vs_" + "_".join(b)


def _counts(diff, tol):
    return dict(improved=int(np.sum(diff < -tol)), tied=int(np.sum(np.abs(diff) <= tol)),
                worse=int(np.sum(diff > tol)))


def _contrast(names, meta, a, b, scores, horizons, tables):
    """Pair by trajectory and pool squared errors before computing differences."""
    x, y = scores[a], scores[b]
    for n in [*names, ALL]:
        diff = {"delta_" + k: x[n][k] - y[n][k] for k in FIELDS}
        tables["paired_comparison"].append(dict(**meta, trajectory=n, **diff))
        for h in HORIZONS:
            u, v = horizons[a][n, h], horizons[b][n, h]
            tables["paired_rpe"].append(dict(**meta, trajectory=n, k=h, pairs=u["pairs"],
                                             **{"delta_" + k: u[k] - v[k] for k in RPE}))
    # Deletion changes only the pooled score, never a trained model or prediction.
    candidate = np.array([[x[n][k] for k in FIELDS] for n in names])
    reference = np.array([[y[n][k] for k in FIELDS] for n in names])
    diff = candidate - reference
    def omit(values):
        return np.stack([np.sqrt(np.mean(np.delete(values, i, axis=0)**2, axis=0))
                         for i in range(len(names))])
    loo = omit(candidate) - omit(reference)
    for n, row in zip(names, loo):
        tables["leave_one_out"].append(dict(**meta, omitted=n, retained=len(names)-1,
                                             **{"delta_" + k: float(d) for k, d in zip(FIELDS, row)}))
    result = {}
    for j, k in enumerate(FIELDS):
        field = dict(delta=x[ALL][k]-y[ALL][k], **_counts(diff[:, j], TOL[k]),
                     median_delta=float(np.median(diff[:, j])),
                     largest_delta=float(diff[:, j].max()), largest_delta_id=names[int(diff[:, j].argmax())],
                     omission_min=float(loo[:, j].min()), omission_max=float(loo[:, j].max()),
                     **{"omission_" + f: v for f, v in _counts(loo[:, j], TOL[k]).items()})
        tables["trajectory_stability"].append(dict(**meta, metric=k, tolerance=TOL[k], **field))
        result[k] = field
    return result


def _factorial(names, meta, scores, tables):
    """Contrasts on RMSE units. The interaction is a difference of differences."""
    pooled = {}
    for n in [*names, ALL]:
        for k in FIELDS:
            values = {}
            for q in INPUTS:
                m1, m6, d1, d6 = (scores[q, m][n][k] for m in ARMS[1:])
                values[q] = dict(structure_D_minus_M=((d1-m1)+(d6-m6))/2,
                                 horizon_6_minus_1=((m6-m1)+(d6-d1))/2,
                                 interaction=(d6-m6)-(d1-m1))
            values["R_minus_L"] = {f: values["R"][f] - values["L"][f] for f in values["L"]}
            for q, row in values.items():
                tables["factorial_contrasts"].append(dict(**meta, trajectory=n, scale_source=q,
                                                          metric=k, **row))
            if n == ALL:
                pooled[k] = values
        for arm in ARMS[1:]:
            # Difference in correction effects discounts the uncorrected input gap.
            row = {}
            for k in FIELDS:
                dr = scores["R", arm][n][k] - scores["R", "base"][n][k]
                dl = scores["L", arm][n][k] - scores["L", "base"][n][k]
                row["effect_R_minus_L_" + k] = dr - dl
            tables["correction_input_effect"].append(dict(**meta, trajectory=n, method=arm, **row))
    return pooled


def _position_decomposition(gt, pred, names):
    """Diagnostic scalar projection after freezing. Never fed back to an estimator."""
    x, y = pred[..., :3, 3]*1000, gt[..., :3, 3]*1000
    ax = (x*x).sum((1,2))
    xy = (x*y).sum((1,2))
    scale = np.maximum(0., np.divide(xy,ax,where=ax>0,out=np.zeros_like(xy)))
    actual = np.mean(np.sum((x-y)**2,axis=2),axis=1)
    residual = np.mean(np.sum((scale[:,None,None]*x-y)**2,axis=2),axis=1)
    if np.any(residual-actual>1e-6):
        raise ValueError("Scalar projection increased the error")
    removable = np.maximum(actual-residual,0)
    result = {}
    for i,n in enumerate([*names,ALL]):
        idx = slice(None) if n==ALL else i
        rms = lambda a: float(np.sqrt(np.mean(a[idx])))
        result[n] = dict(translation_rmse_mm=rms(actual), residual_rms_mm=rms(residual),
                         removable_rms_mm=rms(removable))
    return result


def evaluate(gt, pred, out, figs):
    """Score two locked scale sources and all four corrections, after freezing."""
    if set(gt) != {"TRAIN", "VAL"} or set(pred) != set(gt):
        raise ValueError("Expected TRAIN and VAL only")
    if len(gt["TRAIN"]) != 14 or len(gt["VAL"]) != 3 or set(gt["TRAIN"]) & set(gt["VAL"]):
        raise ValueError("Expected 14 TRAIN and 3 disjoint VAL trajectories")
    tables = {k: [] for k in ("train_pose_metrics", "val_pose_metrics", "multihorizon_rpe",
                              "paired_comparison", "paired_rpe", "trajectory_stability",
                              "leave_one_out", "factorial_contrasts", "correction_input_effect",
                              "position_decomposition")}
    summary = dict(paired={}, factorial={}, tolerance=TOL,
                   scale_sources={"L": "B0-L", "R": "B0-R"},
                   correction_arms={"M1": "MLP k=1", "M6": "MLP six horizons",
                                    "D1": "DeepLie k=1", "D6": "DeepLie six horizons"},
                   sign="candidate minus reference, negative means lower error",
                   scope="Scale estimates OOF on TRAIN. Correction scores on TRAIN are in-sample. "
                         "Frozen VAL scoring only. Deletions never retrain or recalibrate.")
    for split in ("TRAIN", "VAL"):
        names, g, poses = _prepare(gt[split], pred[split])
        meta = dict(scene="office_2", seed=401, split=split)
        scores, horizons = {}, {}
        summary[split] = {q: {} for q in INPUTS}
        summary["paired"][split] = {}
        for (q, m), p in poses.items():
            s, h = _scores(names, g, p)
            scores[q, m], horizons[q, m] = s, h
            summary[split][q][m] = _pooled(s, names)
            info = dict(**meta, scale_source=q, method=m)
            projection = _position_decomposition(g,p,names)
            tables["position_decomposition"].extend(dict(**info,trajectory=n,**r)
                                                     for n,r in projection.items())
            summary[split][q][m]["diagnostic"] = projection[ALL]
            tables[split.lower()+"_pose_metrics"].extend(
                dict(**info, trajectory=n, **r) for n, r in s.items())
            tables["multihorizon_rpe"].extend(
                dict(**info, trajectory=n, k=k, **r) for (n, k), r in h.items())
        for kind, a, b in _pairs():
            info = dict(**meta, comparison=kind, candidate="_".join(a), reference="_".join(b))
            summary["paired"][split][_tag(a, b)] = _contrast(names, info, a, b, scores, horizons, tables)
        summary["factorial"][split] = _factorial(names, meta, scores, tables)
    out, figs = Path(out), Path(figs)
    out.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    _write(out, tables)
    (out / "scoring_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n",
                                              encoding="utf-8")
    _figures(figs, summary, horizons)
    (out / "diagnosis.md").write_text(_diagnosis(summary), encoding="utf-8")
    return summary


def _figures(figs, summary, horizons):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    colors = ("#566574", "#CB6E17", "#A74418", "#008687", "#134F99")
    columns = ("Position (mm)", "Rotation (°)", "Shape (unitless)")

    def save(fig, name):
        for ext in ("png", "pdf"):
            fig.savefig(figs / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=.1)

    def grid(title, height=6.6):
        fig = Figure(figsize=(10.4, height), constrained_layout=True)
        FigureCanvasAgg(fig)
        fig.suptitle(title + "    /    office_2 · VAL · seed 401", fontsize=11)
        return fig

    for relative in (False, True):
        fig = grid("Relative RMSE by frame separation" if relative else "Absolute RMSE by correction arm")
        axes = fig.subplots(2, 3, sharey="col")
        for i, q in enumerate(INPUTS):
            for j, k in enumerate(RPE if relative else FIELDS[:3]):
                ax = axes[i, j]
                if i == 0:
                    ax.set_title(columns[j], fontsize=10)
                if j == 0:
                    ax.set_ylabel(f"B0-{q} input", fontsize=10)
                if relative:
                    for m, c, marker in zip(ARMS, colors, "os^D*"):
                        y = [horizons[q, m][ALL, h][k] for h in HORIZONS]
                        ax.plot(HORIZONS, y, color=c, marker=marker, ms=4, lw=1.5, label=m)
                    ax.set_xticks(HORIZONS)
                    if i == 1:
                        ax.set_xlabel("Frame separation k", fontsize=9)
                else:
                    ax.bar(ARMS, [summary["VAL"][q][m][k] for m in ARMS], color=colors)
                ax.set_axisbelow(True)
                ax.tick_params(labelsize=8)
                ax.grid(axis="y", alpha=.23)
                ax.spines[["top", "right"]].set_visible(False)
        for ax in axes[0]:
            ax.set_ylim(bottom=0)
        if relative:
            axes[0, 1].legend(loc="lower center", bbox_to_anchor=(.5, 1.1), ncol=5, fontsize=8,
                              frameon=False, columnspacing=.8)
        save(fig, "multihorizon_rpe" if relative else "pose_metrics")

    fig = grid("Paired RMSE differences · points pooled, lines omit one trajectory", 4.1)
    contrasts = [(q, a, b) for q in INPUTS for a, b in EDGES]
    for i, (ax, k) in enumerate(zip(fig.subplots(1, 3, sharey=True), FIELDS[:3])):
        ax.axvline(0, color="#697681", lw=1, ls="--")
        ax.axhline(3.5, color="#D9DEE3", lw=.9)
        for j, (q, a, b) in enumerate(contrasts):
            d = summary["paired"]["VAL"][_tag((q, a), (q, b))][k]
            color = colors[1] if q == "L" else colors[4]
            ax.hlines(j, d["omission_min"], d["omission_max"], lw=2, color=color)
            ax.scatter(d["delta"], j, s=40, c=color, edgecolor="white", linewidth=.6, zorder=3)
        ax.set_xlabel(columns[i], fontsize=9)
        ax.set_yticks(range(len(contrasts)), [f"{q}   {a} − {b}" for q, a, b in contrasts])
        ax.set_ylim(len(contrasts)-.5, -.5)
        ax.tick_params(labelsize=8.5)
        ax.spines[["top", "right"]].set_visible(False)
    save(fig, "omission_sensitivity")


def _diagnosis(summary):
    paired = summary["paired"]["VAL"]
    text = [
        "# Step14B · office_2 / seed 401",
        "输入 L 为多特征尺度估计 B0-L，R 为半径尺度估计 B0-R。两者都由 TRAIN 标定，"
        "不保证恢复真实尺度。14 条 TRAIN 轨迹使用折外估计，修正网络的 TRAIN 指标仍为训练集内表现。"
        "3 条 VAL 轨迹仅用于冻结后的评分。每条 15 帧，以首帧为原点，不做 GT 对齐。",
        "M 为 MLP，D 为显式群作用。后缀 1 和 6 表示运动及隐空间损失监督的跨度数量。"
        "四组均用历史 D1 权重初始化，输入同样的六跨度运动信息。此处 D1 指单跨度监督的群作用组。"
        "base 为对应估计尺度下未经修正的位姿。",
        "## VAL 绝对与相对误差",
        "先汇总平方误差再开方。形状按各自相机中心距首帧的均方根半径归一化，"
        "零半径时取零形状。RPE 使用同一轨迹内的相对运动，六个跨度 1、2、3、5、8、10 的"
        "均方误差等权汇总。各跨度和逐轨迹数据见 [RPE 明细](multihorizon_rpe.csv)。",
        _table(["输入", "修正", "平移 mm", "旋转 °", "形状", "相对平移 mm", "相对旋转 °", "相对形状"],
               [[q, m, *(f"{summary['VAL'][q][m][k]:.5g}" for k in FIELDS)] for q in INPUTS for m in ARMS]),
    ]

    def cell(d):
        return f"{d['delta']:+.5g} ({d['improved']}/{d['tied']}/{d['worse']})"

    text.extend([
        "## 配对差值与逐轨迹稳定性",
        "候选减参照，负值为改善。括号内依次为改善、持平、恶化的轨迹数。"
        "数值容差分别为 0.0001 mm、0.000001° 和 0.000001。"
        "比较 L 与 R 时固定修正组，差值包含输入变化及对应的模型训练差异。"
        "扣除各自未修正基线后的差值另见 [输入对修正收益的影响](correction_input_effect.csv)。",
    ])
    groups = [("structure", "固定监督跨度，比较群作用与 MLP"),
              ("horizon", "固定结构，比较六跨度与单跨度"),
              ("correction", "固定尺度估计，比较修正与原输入"),
              ("input", "固定修正组，比较 R 与 L")]
    for category, title in groups:
        rows = []
        for kind, a, b in _pairs():
            if kind == category:
                d = paired[_tag(a, b)]
                rows.append(["-".join(a), "-".join(b), *(cell(d[k]) for k in (T, R, S))])
        text.extend(["### " + title, _table(["候选", "参照", "平移 mm", "旋转 °", "形状"], rows)])

    text.extend([
        "## 事后尺度诊断",
        "仅在评分时使用 GT，给每条轨迹的平移拟合一个非负倍率，固定首帧和坐标轴。"
        "总平移均方误差等于残余项与可消除项的平方和。两列均以 mm 报告均方根。"
        "残余项衡量统一缩放后仍然存在的偏差。两项只描述输出误差，不能解释网络内部机制，"
        "也不用于修正、选模或正式排名。详见 [逐轨迹分解](position_decomposition.csv)。",
        _table(["输入", "修正", "残余项", "可消除项"],
               [[q,m,*(f"{summary['VAL'][q][m]['diagnostic'][k]:.4f}"
                       for k in ("residual_rms_mm","removable_rms_mm"))]
                for q in INPUTS for m in ARMS]),
        "## 结构与跨度的交互",
        "主效应为固定另一个因素后两次 RMSE 差值的均值。交互项为 (D6 − M6) − (D1 − M1)。"
        "负值表示 D 相比 M 的误差差值在六跨度下更小。该差值本身不能证明任何单组优于另一组。",
        _table(["输入", "指标", "D − M", "六跨度 − 单跨度", "交互项"],
               [[q, label, *(f"{row[k]:+.5g}" for k in
                             ("structure_D_minus_M", "horizon_6_minus_1", "interaction"))]
                for q in INPUTS for key, label in [(T, "mm"), (R, "°"), (S, "形状")]
                for row in [summary["factorial"]["VAL"][key][q]]]),
        "## 删除一条轨迹后的敏感性",
        "保持模型和预测不变，每次省去一条 VAL 轨迹，重新计算另外两条的汇总 RMSE 差值。"
        "下表给出三次差值的最小值与最大值。跨零说明结果方向依赖轨迹组成。"
        "这些范围只描述删除敏感性，不能作为置信区间。",
    ])
    ranges, flips = [], []
    for q in INPUTS:
        for a, b in EDGES:
            d = paired[_tag((q, a), (q, b))]
            ranges.append([q, f"{a} − {b}", *(f"{d[k]['omission_min']:+.4g} 至 {d[k]['omission_max']:+.4g}"
                                              for k in (T, R, S))])
            for k, label in ((T, "平移"), (R, "旋转"), (S, "形状")):
                if ((d[k]["delta"] < -TOL[k] and d[k]["omission_worse"])
                        or (d[k]["delta"] > TOL[k] and d[k]["omission_improved"])):
                    flips.append(f"{q} 的 {a}−{b} {label}")
    text.append(_table(["输入", "比较", "平移 mm", "旋转 °", "形状"], ranges))
    text.append(("删除一条轨迹后，以下比较与完整 VAL 的排名相反。" + "、".join(flips) + "。")
                if flips else "逐次删除一条轨迹后，上述配对在数值容差外未出现排名反转。")
    text.append("仅报告单场景和单随机种子的探索性结果。"
                "[VGGT 预训练](https://arxiv.org/html/2503.11651v1#S3.SS4) 涉及 Replica，具体帧重叠未知。"
                "本次不作独立 TEST 或零样本泛化声明，不据此自动启动扩展实验。")
    return "\n\n".join(text) + "\n"
