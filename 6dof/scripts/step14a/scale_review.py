"""Descriptive TRAIN-only scale study when the native-unit gate fails."""
import numpy as np

from .assets import require, write
from .metrics import relative


def diagnose_scale(train_gt, train_raw, out):
    """Each fold estimates one scalar from the other 13 paths.

    No rotations or translations fitted. Each trajectory has equal influence
    on the median. This diagnostic cannot unlock correction training.
    """
    require(len(train_gt) == 14 and set(train_gt) == set(train_raw), "Expected 14 TRAIN paths")
    rows, coordinates = {}, {}
    for name in sorted(train_gt):
        g, x = (relative(d[name])[:, :3, 3] for d in (train_gt, train_raw))
        coordinates[name] = (g, x)
        energy = float(np.sum(x*x))
        numerator = float(np.sum(g*x))
        identifiable = energy > 15e-12 and numerator > 0 and np.sum(g*g) > 15e-12
        rows[name] = dict(own_projection_scale=numerator / energy if identifiable else None)
    usable = {k: v["own_projection_scale"] for k, v in rows.items() if v["own_projection_scale"] is not None}
    error = []
    for name, row in rows.items():
        others = [v for k, v in usable.items() if k != name]
        g, x = coordinates[name]
        before = float(np.mean(np.sum((g-x)**2, axis=-1)))
        row.update(other_paths=len(others), raw_one_unit_as_m_rmse_mm=1e3 * before**.5)
        if len(others) == 13:
            s = float(np.median(others))
            after = float(np.mean(np.sum((g-s*x)**2, axis=-1)))
            row.update(held_out_train_scale=s, held_out_train_rmse_mm=1e3 * after**.5)
            error.append([before, after])
    summary = dict(
        scope="TRAIN-only leave-one-trajectory-out diagnostic. No correction training or VAL calibration.",
        estimate="Median across 13 other TRAIN paths of sum(dot(gt_i,raw_i))/sum(dot(raw_i,raw_i)) "
                 "after independent first-camera normalization. No SE3 alignment.",
        applied_to_predictions=False, allow_training=False, complete_folds=len(error), paths=rows)
    if len(error) == 14:
        before, after = np.sqrt(np.mean(error, axis=0)) * 1e3
        summary.update(pooled_raw_mm=float(before), pooled_held_out_train_mm=float(after),
                       paths_improved=sum(a > b for a, b in error),
                       candidate_train_median=float(np.median(list(usable.values()))))
        text = (f"TRAIN 逐轨迹留一诊断中，每次只用另外 13 条轨迹估计一个共享倍率，"
                f"汇总平移 RMSE 从 {before:.2f} mm 变为 {after:.2f} mm，"
                f"14 条中有 {summary['paths_improved']} 条改善。"
                "这些诊断未用于 VAL 或训练。")
    else:
        text = "TRAIN 中存在无法可靠辨识正尺度的轨迹，暂不汇总共享尺度估计。"
    write(out / "scale_review_train_only.json", summary)
    return text
