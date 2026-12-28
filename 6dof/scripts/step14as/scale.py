"""Nested leave-one-trajectory-out scale selection. No VAL arguments."""
from dataclasses import dataclass

import numpy as np

from step14a.assets import require
from step14a.metrics import relative

# Objective: sum of squared log errors + alpha * ||w||^2, intercept unpenalized.
ALPHAS = (0.1, 1., 10., 100.)


@dataclass(frozen=True)
class Target:
    """Supervision or scoring only. MSE(s) = a*s^2 - 2*b*s + c."""
    a: float
    b: float
    c: float

    def __post_init__(self):
        require(np.isfinite((self.a, self.b, self.c)).all()
                and self.a > 1e-12 and self.c > 1e-12 and self.b > 0
                and self.b**2 <= self.a*self.c + 1e-10, "Invalid or unidentifiable scale target")

    @property
    def projection(self):
        return self.b / self.a

    def squared_error(self, scale):
        require(np.isfinite(scale) and scale > 0, "Scale must be finite and positive")
        value = self.a * scale**2 - 2*self.b*scale + self.c
        require(value > -1e-9, "Inconsistent trajectory statistics")
        return max(value, 0.)

    @classmethod
    def from_paths(cls, raw, gt):
        x, g = [relative(p)[:, :3, 3] for p in (raw, gt)]
        def dot(l, r):
            return float((l*r).sum(axis=-1).mean())
        return cls(dot(x,x), dot(x,g), dot(g,g))


def apply_scale(poses, scale):
    """Keep the anchor and rotation exact in first-camera coordinates."""
    require(np.isfinite(scale) and scale > 0, "Invalid scale")
    z = relative(poses).copy()
    z[:, :3, 3] *= scale
    z[0] = np.eye(4)
    return z


def _matrix(features, ids, columns):
    require(len(columns) == len(set(columns)) > 0, "Invalid feature schema")
    require(all(set(features[i]) == set(columns) for i in ids), "Feature schema changed")
    x = np.array([[features[i][c] for c in columns] for i in ids], dtype=np.float64)
    require(np.isfinite(x).all() and x.shape == (len(ids), len(columns)), "Invalid features")
    return x


def _fit(x, labels, alpha):
    mean = x.mean(0)
    std = x.std(0)
    denom = np.where(std < 1e-10, 1., std)
    z = (x - mean)/denom
    intercept = labels.mean()
    w = np.linalg.solve(z.T @ z + alpha*np.eye(x.shape[1]), z.T @ (labels - intercept))
    return dict(alpha=float(alpha), mean=mean.tolist(), divisor=denom.tolist(),
                coef=w.tolist(), intercept=float(intercept))


def _infer(ridge, x):
    z = (x - ridge["mean"]) / ridge["divisor"]
    values = np.exp(z @ ridge["coef"] + ridge["intercept"])
    require(np.isfinite(values).all() and np.all(values > 0), "Invalid scale prediction")
    return values


def _select_fit(features, targets, ids, columns):
    """Every standardization, fit, and alpha choice is private to this training subset."""
    x = _matrix(features, ids, columns)
    y = np.log([targets[i].projection for i in ids])
    cv = {}
    for alpha in ALPHAS:
        mses = []
        for j, k in enumerate(ids):
            keep = np.arange(len(ids)) != j
            r = _fit(x[keep], y[keep], alpha)
            pred = float(_infer(r, x[j:j+1])[0])
            mses.append(targets[k].squared_error(pred))
        cv[alpha] = float(np.sqrt(np.mean(mses)) * 1000)
    chosen = min(ALPHAS, key=lambda a: (cv[a], -a))
    return dict(ridge=_fit(x, y, chosen), columns=list(columns), train_ids=list(ids),
                inner_rmse_mm={str(k): v for k,v in cv.items()},
                shared=float(np.median([targets[k].projection for k in ids])))


def predict(fit, features):
    ids = sorted(features)
    x = _matrix(features, ids, fit["columns"])
    return {k: float(y) for k, y in zip(ids, _infer(fit["ridge"], x))}


def crossfit(features, targets, columns, expected_ids):
    """Return strictly OOF input scales plus a separate final model for frozen inference."""
    keys = sorted(targets)
    require(len(keys) == 14 and set(keys) == set(features) == set(expected_ids),
            "Expected exactly the locked fourteen TRAIN trajectories")
    folds, learned, shared = {}, {}, {}
    for key in keys:
        ids = [k for k in keys if k != key]
        f = _select_fit(features, targets, ids, columns)
        folds[key] = f
        learned[key] = predict(f, {key: features[key]})[key]
        shared[key] = f["shared"]
    return dict(oof_learned=learned, oof_shared=shared, folds=folds,
                final=_select_fit(features, targets, keys, columns),
                protocol=dict(outer="leave one of 14 TRAIN trajectories out",
                              inner="leave one out within each outer fit, repeated on all TRAIN for final fit",
                              loss="sum squared log projection-scale errors + alpha times squared coefficient norm",
                              selection="minimize inner pooled translation RMSE, larger alpha breaks exact ties",
                              alpha_grid=ALPHAS, normalization="population mean/std of fit subset only",
                              comparison="pooled and median trajectory RMSE both strictly lower than B0-S",
                              val_used=False))


def score_scales(targets, scales):
    require(set(scales) == set(targets), "Missing scale predictions")
    errors = {k: float(np.sqrt(t.squared_error(scales[k])) * 1e3) for k,t in targets.items()}
    e = np.array(list(errors.values()))
    return dict(pooled_mm=float(np.sqrt(np.mean(e**2))), median_mm=float(np.median(e)),
                worst_mm=float(e.max()), worst_path=max(errors, key=errors.get),
                per_path_mm=errors)


def intercept_control(targets):
    """Outer-fold intercept-only fit in exactly the same log space as the ridge."""
    estimates = {k:float(np.exp(np.mean([np.log(t.projection) for j,t in targets.items() if j!=k])))
                 for k in targets}
    return dict(control="TRAIN OOF geometric mean on 13 other tracks, no features",
                used_for_gate=False, scales=estimates, scores=score_scales(targets, estimates))


def gate(fits, targets):
    shared, learned = [score_scales(targets, fits["oof_"+k]) for k in ("shared","learned")]
    checks = {k: learned[k] < shared[k] for k in ("pooled_mm", "median_mm")}
    return dict(split="TRAIN OOF", checks=checks, passed=all(checks.values()),
                intercept_only=intercept_control(targets),
                shared=shared, learned=learned,
                wins=sum(learned["per_path_mm"][k] < shared["per_path_mm"][k] for k in targets))
