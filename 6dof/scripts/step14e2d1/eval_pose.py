"""Offline camera diagnostics on a single already aligned block of C2W paths.

No file access or alignment fits. Lengths in the arrays are metres. Error
columns explicitly in mm and degrees match Step14E-2C.
"""

import numpy as np
from scipy.spatial.transform import Rotation
from step14a.metrics import errors

N = 15
LAGS = (1, 2, 3, 5, 8, 10)
EPS = {"t": 1e-4, "r": 1e-6}  # mm, degrees
BINS = {"t": (0, 50, 100, 200, 500, np.inf), "r": (0, 2, 5, 10, 20, np.inf)}
UNIT = {"t": "mm", "r": "deg"}


def norm(x):
    return np.linalg.norm(x, axis=-1)


def rms(x):
    return np.sqrt(np.mean(np.square(x)))


def defined(x, stat=np.mean):
    valid = x[np.isfinite(x)]
    return stat(valid) if valid.size else np.nan


def relative(c):
    """Retain the scene-wide length scale and remove just the initial pose."""
    paths = c.reshape(-1, N, 4, 4)
    return (np.linalg.inv(paths[:, :1]) @ paths).reshape(-1, 4, 4)


def validate(c):
    assert c.shape[1:] == (4, 4) and len(c) % N == 0 and np.isfinite(c).all()
    r = c[:, :3, :3]
    np.testing.assert_allclose(
        c[:, 3], np.broadcast_to([0, 0, 0, 1], (len(c), 4)), atol=1e-7
    )
    np.testing.assert_allclose(
        r.swapaxes(1, 2) @ r, np.broadcast_to(np.eye(3), r.shape), atol=1e-4
    )
    np.testing.assert_allclose(np.linalg.det(r), 1, atol=1e-4)


def cosine(g, d, tol):
    ng, nd = norm(g), norm(d)
    use = (ng > tol) & (nd > tol)
    return np.clip(
        np.divide(
            (g * d).sum(-1),
            ng * nd,
            out=np.full_like(ng, np.nan, dtype=float),
            where=use,
        ),
        -1,
        1,
    )


def rotvec(b, c):
    r = b[:, :3, :3].swapaxes(1, 2) @ c[:, :3, :3]
    return np.rad2deg(Rotation.from_matrix(r).as_rotvec())


def changes(g, b, p):
    """Body-frame angular logs share the initial rotation at the same time index."""
    t0, r0 = errors(g, b)
    t, r = errors(g, p)
    u = 1e3 * (g[:, :3, 3] - b[:, :3, 3])
    d = 1e3 * (p[:, :3, 3] - b[:, :3, 3])
    ru, rd = rotvec(b, g), rotvec(b, p)
    # Post-hoc oracle on the actual centre displacement, never on a twist.
    # Exact zero updates admit any fraction; select zero for reproducibility.
    q = (d * d).sum(1)
    dot = (d * u).sum(1)
    alpha = np.clip(np.divide(dot, q, out=np.zeros_like(dot), where=q > 0), 0, 1)
    oracle = norm(u - alpha[:, None] * d)
    assert np.all(oracle <= np.minimum(t0, t) * 1e3 + 1e-7)
    np.testing.assert_allclose(2 * dot - q, (t0**2 - t**2) * 1e6, rtol=1e-9, atol=1e-6)
    out = dict(alpha=alpha, oracle_mm=oracle)
    for a, u, d, x, y in [("t", u, d, 1e3 * t0, 1e3 * t), ("r", ru, rd, r0, r)]:
        v = UNIT[a]
        out.update(
            {
                a + "_" + v: y,
                "initial_" + a + "_" + v: x,
                "gain_" + v: x - y,
                "update_" + v: norm(d),
                a + "_cos": cosine(u, d, EPS[a]),
                a + "_near_target": norm(u) <= EPS[a],
                a + "_near_update": norm(d) <= EPS[a],
            }
        )
    return out


def direction_counts(a, frame, active):
    """Near-zero vectors have no direction and are tabulated separately."""
    v = UNIT[a]
    c = frame[a + "_cos"][active]
    gain = frame["gain_" + v][active]
    move = frame["update_" + v][active]
    goal = frame["initial_" + a + "_" + v][active]
    near_u = frame[a + "_near_target"][active]
    near_d = frame[a + "_near_update"][active]
    valid = np.isfinite(c)
    assert np.array_equal(valid, ~(near_u | near_d))
    n = int(valid.sum())
    out = {"valid": n, "cos": defined(c), "cos_median": defined(c, np.median)}
    flags = {
        "near_target": near_u,
        "near_update": near_d,
        "near_both": near_u & near_d,
        "undefined": ~valid,
        "forward": c > 0,
        "opposite": c < 0,
        "orthogonal": c == 0,
        "overshoot": (c > 0) & (gain < -EPS[a]),
        "exceeds_target": move > goal + EPS[a],
        "improved": gain > EPS[a],
        "worse": gain < -EPS[a],
        "tie": np.abs(gain) <= EPS[a],
    }
    for key, f in flags.items():
        out[key] = int(f.sum())
        out[key + "_rate"] = f.mean()
    for key in ("forward", "opposite", "orthogonal", "overshoot"):
        out[key + "_valid_rate"] = out[key] / n if n else np.nan
    out["overshoot_forward_rate"] = (
        out["overshoot"] / out["forward"] if out["forward"] else np.nan
    )
    assert out["opposite"] + out["forward"] + out["orthogonal"] == n
    assert out["improved"] + out["worse"] + out["tie"] == len(c)
    return {a + "_" + k: v for k, v in out.items()}


def lag_errors(g, p):
    g, p = (x.reshape(-1, N, 4, 4) for x in (g, p))
    result = {}
    for k in LAGS:
        # Separate leading path axis prevents crossing any sequence boundary.
        a, b = (np.linalg.inv(x[:, :-k]) @ x[:, k:] for x in (g, p))
        t, r = errors(a, b)
        angle = np.rad2deg(
            np.arccos(cosine(1e3 * a[:, :, :3, 3], 1e3 * b[:, :, :3, 3], EPS["t"]))
        )
        assert t.shape == (len(g), N - k)
        result[k] = 1e3 * t, r, angle
    return result


def shape_and_radius(x):
    v = x[:, :3, 3].reshape(-1, N, 3) * 1e3
    radius = np.sqrt((v**2).sum(-1).mean(1))
    ref = np.where(radius > EPS["t"], radius, np.nan)
    return (v / ref[:, None, None]).reshape(-1, 3), radius


def bins(meta, frame):
    for a, bounds in BINS.items():
        unit = UNIT[a]
        x = frame["initial_" + a + "_" + unit]
        for lo, hi in zip(bounds, bounds[1:]):
            take = (x >= lo) & (x < hi)
            before, after = x[take], frame[a + "_" + unit][take]
            gain = before - after
            yield dict(
                **meta,
                axis="translation_mm" if a == "t" else "rotation_deg",
                low=lo,
                high=hi if np.isfinite(hi) else None,
                frames=len(before),
                active=int((~frame["anchor"][take]).sum()),
                initial_mean=defined(before),
                final_mean=defined(after),
                initial_rmse=defined(before, rms),
                final_rmse=defined(after, rms),
                gain_mean=defined(gain),
                gain_median=defined(gain, np.median),
                update_mean=defined(frame["update_" + unit][take]),
                improved=int((gain > EPS[a]).sum()),
                worsened=int((gain < -EPS[a]).sum()),
                ties=int((np.abs(gain) <= EPS[a]).sum()),
            )


def score(meta, g, b, p):
    """Return one block's summary, per-path scores, frame arrays and bins."""
    assert p.shape == g.shape == b.shape and len(g) % N == 0
    gl, bl, pl = map(relative, (g, b, p))
    delta = changes(g, b, p)
    local = changes(gl, bl, pl)
    gs, gr = shape_and_radius(gl)
    _, br = shape_and_radius(bl)
    ps, pr = shape_and_radius(pl)
    dimensionless = norm(gs - ps)
    ratio = np.divide(pr, br, out=np.full_like(pr, np.nan), where=br > EPS["t"])
    lag = lag_errors(g, p)
    names = np.array([f"{meta['dataset']}{j:02d}" for j in range(len(gr))])
    ids = np.arange(len(g))
    anchor = ids % N == 0
    columns = dict(
        **meta,
        trajectory=np.repeat(names, N),
        frame=ids,
        within=ids % N,
        anchor=anchor,
        **delta,
        shape=dimensionless,
        local_mm=local["t_mm"],
        local_deg=local["r_deg"],
    )
    columns.update(
        {"local_" + key: v for key, v in local.items() if key not in ("t_mm", "r_deg")}
    )
    for j, k in enumerate("xyz"):
        columns[k] = p[:, j, 3]
        columns["initial_" + k] = b[:, j, 3]
        columns["gt_" + k] = g[:, j, 3]
    track_rows = []
    for i in range(len(gr) + 1):
        pooled = i == len(gr)
        path = slice(None) if pooled else slice(i, i + 1)
        use = slice(None) if pooled else slice(i * N, (i + 1) * N)
        active = ~anchor
        if not pooled:
            active &= ids // N == i
        improved_both = (delta["gain_mm"] > EPS["t"]) & (delta["gain_deg"] > EPS["r"])
        win = improved_both[use]
        row = dict(
            **meta,
            frames=len(win),
            active=int(active.sum()),
            both_better=int(win.sum()),
            both_better_rate=win.mean(),
            both_better_active_rate=improved_both[active].mean(),
            ate=rms(delta["t_mm"][use]) / 1000,
            oracle_mm=rms(delta["oracle_mm"][use]),
            local_oracle_mm=rms(local["oracle_mm"][use]),
            local_mm=rms(local["t_mm"][use]),
            local_deg=rms(local["r_deg"][use]),
            initial_local_mm=rms(local["initial_t_mm"][use]),
            initial_local_deg=rms(local["initial_r_deg"][use]),
            shape=defined(dimensionless[use], rms),
            shape_frames=int(np.isfinite(dimensionless[use]).sum()),
            radius_before_mm=rms(br[path]),
            radius_after_mm=rms(pr[path]),
            radius_gt_mm=rms(gr[path]),
            ratio=defined(ratio[path], np.median),
            ratio_paths=int(np.isfinite(ratio[path]).sum()),
            ratio_min=defined(ratio[path], np.min),
            ratio_max=defined(ratio[path], np.max),
        )
        for a, v in UNIT.items():
            k = a + "_" + v
            e = delta[k][use]
            gain = delta["gain_" + v][use]
            row[k] = rms(e)
            row["initial_" + k] = rms(delta["initial_" + k][use])
            row["mean_update_" + v] = delta["update_" + v][active].mean()
            row["max_update_" + v] = delta["update_" + v][active].max()
            row["gain_" + v] = row["initial_" + k] - row[k]
            for q, label in zip([50, 90, 95, 100], ["median", "p90", "p95", "max"]):
                row[k + "_" + label] = np.percentile(e, q)
            for what, indicator in [
                ("better", gain > EPS[a]),
                ("worse", gain < -EPS[a]),
                ("ties", abs(gain) <= EPS[a]),
            ]:
                row[k + "_" + what] = int(indicator.sum())
                row[k + "_" + what + "_rate"] = indicator.mean()
            row.update(direction_counts(a, delta, active))
            row.update(
                {
                    "local_" + key: v
                    for key, v in direction_counts(a, local, active).items()
                }
            )
        for k, (t, r, angle) in lag.items():
            row[f"rpe{k}_pairs"] = t[path].size
            row[f"rpe{k}_mm"] = rms(t[path])
            row[f"rpe{k}_deg"] = rms(r[path])
            row[f"direction{k}_deg"] = defined(angle[path])
            row[f"direction{k}_pairs"] = int(np.isfinite(angle[path]).sum())
        row["direction_deg"] = row["direction1_deg"]
        row["direction_pairs"] = row["direction1_pairs"]
        if pooled:
            return row, track_rows, columns, list(bins(meta, columns))
        track_rows.append(dict(trajectory=names[i], **row))
