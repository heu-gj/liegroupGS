"""Step14A scoring for 15-frame OpenCV camera-to-world paths.

The only gauge fixed in scoring is the first frame of each GT and B0 path.
ATE is the translational RMSE in that gauge, without GT fitting. The fitted
SE(3) and Sim(3) comparisons live exclusively in vggt_scale_audit.json.
"""
import csv
import json
from pathlib import Path

import numpy as np

METHODS = ("B0", "B1", "B2", "B3")
HORIZONS = (1, 2, 3, 5, 8, 10)
PAIRS = (("B0", "B1"), ("B0", "B2"), ("B0", "B3"), ("B1", "B3"), ("B2", "B3"))


def checked(poses):
    x = np.asarray(poses, dtype=np.float64)
    if x.shape != (15, 4, 4) or not np.isfinite(x).all():
        raise ValueError("Expected exactly 15 finite homogeneous poses")
    r = x[:, :3, :3]
    if not (np.allclose(x[:, 3], [0, 0, 0, 1], atol=1e-6, rtol=0)
            and np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1e-4)
            and np.allclose(np.linalg.det(r), 1, atol=1e-4)):
        raise ValueError("Invalid SE(3) pose")
    return x


def relative(poses):
    x = checked(poses)
    return np.linalg.inv(x[0]) @ x


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def errors(ref, pred):
    """Per-frame position norm (metres) and SO(3) geodesic distance (degrees)."""
    t = np.linalg.norm(pred[..., :3, 3] - ref[..., :3, 3], axis=-1)
    r = ref[..., :3, :3].swapaxes(-1, -2) @ pred[..., :3, :3]
    skew = r - r.swapaxes(-1, -2)
    sin2 = np.linalg.norm(skew[..., [2, 0, 1], [1, 2, 0]], axis=-1)
    cos2 = np.trace(r, axis1=-2, axis2=-1) - 1
    return t, np.rad2deg(np.arctan2(sin2, cos2))


def _pose_stats(gt, pred):
    t, a = errors(gt, pred)
    return dict(translation_rmse_m=_rms(t), translation_rmse_mm=1000 * _rms(t),
                rotation_rmse_deg=_rms(a), ate_m=_rms(t))


def _diagnostics(gt, raw):
    """Proper orthogonal Procrustes fit on centres only, predicted -> GT."""
    x, y = raw[:, :3, 3], gt[:, :3, 3]
    a, b = x - x.mean(0), y - y.mean(0)
    xx, yy = float((a * a).sum()), float((b * b).sum())
    u, s, vt = np.linalg.svd(b.T @ a)
    sign = np.array([1., 1., np.linalg.det(u @ vt)])
    rot = (u * sign) @ vt
    unique = bool(s[1] + sign[2] * s[2] > max(1e-14, 1e-8 * s[0]))

    def fit(scale):
        fitted = raw.copy()
        offset = y.mean(0) - scale * rot @ x.mean(0)
        fitted[:, :3, 3] = scale * x @ rot.T + offset
        fitted[:, :3, :3] = rot @ raw[:, :3, :3]
        stats = _pose_stats(gt, fitted)
        if not unique:
            # Rotation about a line of optical centres is unobservable.
            stats["rotation_rmse_deg"] = None
        return dict(**stats, scale_to_gt=scale, rotation=rot.tolist(), offset_m=offset.tolist())

    moving = min(xx, yy) > len(gt) * 1e-12
    scale = float(sign @ s / xx) if moving else None
    return dict(raw=_pose_stats(gt, raw), se3_diagnostic=fit(1.),
                sim3_diagnostic=fit(scale) if moving and scale > 0 else None,
                rotation_fit_unique=unique,
                radius_ratio_to_gt=float(np.sqrt(yy / xx)) if moving else None,
                rms_radius_gt_m=float(np.sqrt(yy / len(gt))),
                rms_radius_vggt_native=float(np.sqrt(xx / len(gt))))


def _audit_rows(gt, raw):
    if not gt or set(gt) != set(raw):
        raise ValueError("Missing or mismatched trajectory IDs")
    return {str(key): _diagnostics(relative(gt[key]), relative(raw[key])) for key in sorted(gt)}


def scale_audit(train_gt, train_raw, out, *, val_gt=None, val_raw=None):
    """Run before training. Optionally append final VAL scores after inference.

    These numeric cutoffs are prospective engineering checks, not evidence
    that a monocular model has learned metric scale. No fit is applied.
    """
    rows = _audit_rows(train_gt, train_raw)
    reasons, scales = [], []
    for name, row in rows.items():
        if row["sim3_diagnostic"] is None:
            reasons.append(f"{name}: unidentifiable scale")
            continue
        s = row["sim3_diagnostic"]["scale_to_gt"]
        scales.append(s)
        if not (0.8 <= s <= 1.25 and 0.8 <= row["radius_ratio_to_gt"] <= 1.25):
            reasons.append(f"{name}: scale or radius ratio outside [0.8, 1.25]")
    stats = {}
    if scales:
        q1, med, q3 = map(float, np.quantile(scales, [0.25, 0.5, 0.75]))
        stats = dict(q1=q1, median=med, q3=q3, q3_over_q1=q3 / q1)
        if not 1 / 1.1 <= med <= 1.1:
            reasons.append("TRAIN median scale outside [1/1.1, 1.1]")
        if q3 / q1 > 1.1:
            reasons.append("TRAIN scale Q3/Q1 exceeds 1.1")
    audit = dict(
        allow_training=not reasons, reasons=reasons, gate_split="TRAIN",
        criteria="Per-path fitted scale and ratio of radii in [0.8,1.25], "
                 "median scale in [1/1.1,1.1], Q3/Q1 <= 1.1, both RMS radii > 1e-6.",
        convention="inv(T0) @ Ti per path. Raw treats 1 native unit as 1 m. "
                   "SE3 and Sim3 centre fits are diagnostics only. Scale maps VGGT to GT. "
                   "ATE is centre RMSE in the indicated gauge. No fitted poses enter training or ranking.",
        train_scale_statistics=stats, TRAIN=rows,
    )
    if reasons:
        audit["proposed_next_step"] = (
            "Pause 6DoF. If stable across trajectories, evaluate a single frozen TRAIN-only "
            "scale using held-out TRAIN folds. For varying scales, assess a separately "
            "supervised RGB scale predictor or rotation-only refinement before proceeding. "
            "Never apply per-trajectory GT fits to reported predictions."
        )
    if (val_gt is None) != (val_raw is None):
        raise ValueError("VAL requires both GT and predictions")
    if val_gt is not None:
        audit["VAL"] = _audit_rows(val_gt, val_raw)
    path = Path(out) / "vggt_scale_audit.json"
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return audit


def canonical(gt, preds):
    """Return ordered keys, GT and predictions in matched first-frame gauges."""
    if set(preds) != set(METHODS) or not gt or any(set(p) != set(gt) for p in preds.values()):
        raise ValueError("Expected B0/B1/B2/B3 with identical nonempty trajectory IDs")
    keys = sorted(gt)
    g = np.stack([relative(gt[k]) for k in keys])
    p = {m: np.stack([checked(preds[m][k]) for k in keys]) for m in METHODS}
    origin = np.linalg.inv(p["B0"][:, 0:1])
    return keys, g, {m: origin @ x for m, x in p.items()}


def _motions(x, k):
    return np.linalg.inv(x[:, :-k]) @ x[:, k:]


def rpe(gt, pred, k):
    """RMSE of inv(h_gt) @ h_pred over valid same-path pairs only."""
    t, a = errors(_motions(gt, k), _motions(pred, k))
    return dict(k=k, pairs=t.size, translation_rpe_mm=1000 * _rms(t), rotation_rpe_deg=_rms(a))


def _score(gt, pred, raw):
    horizons = [rpe(gt, pred, k) for k in HORIZONS]
    dt, dr = errors(raw, pred)
    stats = dict(**_pose_stats(gt, pred),
                 motion_rmse_mm=_rms([r["translation_rpe_mm"] for r in horizons]),
                 motion_rmse_deg=_rms([r["rotation_rpe_deg"] for r in horizons]),
                 correction_rms_mm=1000 * _rms(dt), correction_rms_deg=_rms(dr),
                 correction_max_mm=1000 * float(dt.max()), correction_max_deg=float(dr.max()))
    return stats, horizons


def _write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _direction(x):
    if np.linalg.norm(x) < 1e-8:
        return "zero_or_ambiguous"
    i = int(np.abs(x).argmax())
    return ("+" if x[i] > 0 else "-") + "xyz"[i]


def _directions(meta, gt, raw, pred, center):
    """Stratify actual VGGT errors by dominant signed B0-body axis.

    Compare pulls towards the frame-wise TRAIN mean with pulls towards GT.
    A negative centre distance delta alone is not evidence of improvement.
    """
    target = np.linalg.inv(raw) @ gt
    r = target[:, :3, :3]
    axes = (r - r.swapaxes(-1, -2))[:, [2, 0, 1], [1, 2, 0]]
    before, after = errors(gt, raw), errors(gt, pred)
    raw_d = np.linalg.norm(raw[:, :3, 3] - center, axis=-1)
    pred_d = np.linalg.norm(pred[:, :3, 3] - center, axis=-1)
    for i in range(1, len(gt)):
        yield dict(**meta, frame=i, needed_translation_axis=_direction(target[i, :3, 3]),
                   needed_rotation_axis=_direction(axes[i]),
                   before_mm=1000 * before[0][i], after_mm=1000 * after[0][i],
                   before_deg=before[1][i], after_deg=after[1][i],
                   delta_train_center_distance_mm=1000 * (pred_d[i] - raw_d[i]))


def evaluate(train_gt, train_preds, val_gt, val_preds, out, *, scene="office_2", seed=401):
    """Score frozen predictions. Pool squared errors before taking roots.

    Count all frames including the fixed origin. Motion RMSE assigns equal
    weight to the six horizons. Paired deltas are candidate minus reference.
    """
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    pooled, horizons, pairs, directions = [], [], [], []
    summary = {}
    for split, gt, preds in [("TRAIN", train_gt, train_preds), ("VAL", val_gt, val_preds)]:
        keys, g, p = canonical(gt, preds)
        if split == "TRAIN":
            center = g[..., :3, 3].mean(axis=0)
        rows = []
        for i, name in enumerate(keys + [None]):
            idx = slice(None) if name is None else slice(i, i+1)
            info = dict(scene=scene, seed=seed, split=split,
                        trajectory="ALL" if name is None else name, frames=g[idx].shape[0] * 15)
            scores = {}
            for method in METHODS:
                meta = dict(**info, method=method)
                scores[method], by_k = _score(g[idx], p[method][idx], p["B0"][idx])
                horizons.extend({**meta, **r} for r in by_k)
                row = {**meta, **scores[method]}
                rows.append(row)
                if name is None:
                    pooled.append(row)
                elif method != "B0":
                    directions.extend(_directions(meta, g[i], p["B0"][i], p[method][i], center))
            if name is None:
                summary[split] = scores
            for ref, method in PAIRS:
                delta = {"delta_" + k: v - scores[ref][k] for k, v in scores[method].items()
                         if not k.startswith("correction")}
                pairs.append(dict(**info, reference=ref, candidate=method, **delta))
        _write(out / f"{split.lower()}_pose_metrics.csv", rows)
    _write(out / "pilot_metrics.csv", pooled)
    _write(out / "multihorizon_rpe.csv", horizons)
    _write(out / "paired_comparison.csv", pairs)
    _write(out / "direction_diagnostics.csv", directions)
    return summary
