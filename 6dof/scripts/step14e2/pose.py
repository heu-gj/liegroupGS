"""Independent post-seal TRAIN geometry evaluation. No VAL data or fitting per track."""

import hashlib
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr
from step14a.metrics import errors
from step14e1.sim3 import pose_metrics
from step14e1.evaluate import gauges
from step14e1.geometry import errors as projection
from step14e1.paths import split
from .common import W, R, H, HR, read, write, sha, table, train_ids, pose_seal

LAGS = (1, 2, 3, 5, 8, 10)
MODES = ("P2_shared", "P2", "P0", "P1")
NAMES = ["R0"] + [f"C{i}-R{j}" for i in range(1, 4) for j in range(1, 4)]
CAP = 20.0
norm = lambda x: np.linalg.norm(x, axis=-1)
rms = lambda x: float(np.sqrt(np.mean(np.square(x))))


def cosine(a, b):
    d = norm(a) * norm(b)
    v = np.sum(a * b, axis=-1)
    return np.clip(
        np.divide(v, d, out=np.full_like(v, np.nan), where=d > 1e-12), -1.0, 1.0
    )


def rotvec(src, dst):
    return np.degrees(
        Rotation.from_matrix(
            src[:, :3, :3].transpose(0, 2, 1) @ dst[:, :3, :3]
        ).as_rotvec()
    )


def finite_mean(x):
    ok = np.isfinite(x)
    return np.mean(x[ok]) if ok.any() else None


def directions(a, b):
    return np.degrees(np.arccos(cosine(a, b)))


def pairs(tracks, k):
    tracks = np.asarray(tracks)
    assert len(set(tracks)) == 1 + int((tracks[1:] != tracks[:-1]).sum())
    i = np.flatnonzero(tracks[:-k] == tracks[k:])
    return i, i + k


def movement(x, i, j):
    return np.linalg.inv(x[i]) @ x[j]


def frame_local(x, tracks):
    out = np.empty_like(x)
    shape = np.zeros((len(x), 3))
    for key in np.unique(tracks):
        group = np.flatnonzero(tracks == key)
        out[group] = np.linalg.inv(x[group[0]]) @ x[group]
        v = out[group, :3, 3]
        shape[group] = v / max(1e-12, rms(norm(v)))
    return out, shape


def aligned_stats(pred, gt, tracks):
    """Same keys as Step14E1 pose_metrics, augmented by the missing lags. Input in one common gauge."""
    p, g = np.asarray(pred, float), np.asarray(gt, float)
    tracks = np.asarray(tracks)
    d = pose_metrics(p, g, tracks)
    _, ps = frame_local(p, tracks)
    _, gs = frame_local(g, tracks)
    d["shape"] = rms(norm(ps - gs))
    for k in LAGS:
        i, j = pairs(tracks, k)
        if not len(i):
            d.update({f"rpe{k}_pairs": 0, f"rpe{k}_t": None, f"rpe{k}_r": None})
            continue
        a, b = movement(g, i, j), movement(p, i, j)
        t, r = errors(a, b)
        d.update({f"rpe{k}_pairs": len(i), f"rpe{k}_t": rms(t), f"rpe{k}_r": rms(r)})
        if k == 1:
            angle = directions(a[:, :3, 3], b[:, :3, 3])
            d.update(
                direction_deg=finite_mean(angle),
                direction_pairs=np.isfinite(angle).sum(),
            )
    return d


def visual_stats(p, d, k, m, cross, cases):
    e, z, good, world = projection(p, d, k, m)
    idx = m[:, :2].astype(int)
    gap = norm(world[:, 0] - world[:, 1])
    out = {}
    masks = dict(all=np.ones(len(e), bool), cross=cross, within=~cross)
    for name, subset in cases.items():
        if name == "all210":
            continue
        masks[name] = subset[idx].any(axis=1)
    for label, mask in masks.items():
        v = good & mask
        ok = v & (e < 5)
        covered = np.unique(idx[ok])
        focus = cases.get(label, np.ones(210, dtype=bool))

        def stats(data, q):
            return np.percentile(data[v], q) if v.any() else None

        out[label] = dict(
            subset_cameras=focus.sum(),
            supported_cameras=focus[np.unique(idx[mask])].sum(),
            covered_subset_cameras=focus[covered].sum(),
            associations=int(mask.sum()),
            valid=int(v.sum()),
            positive_fraction=float(v.sum() / mask.sum()) if mask.any() else None,
            median_px=stats(e, 50),
            p90_px=stats(e, 90),
            within5=int(ok.sum()),
            within5_fraction=ok.sum() / mask.sum() if mask.any() else None,
            camera_coverage=len(np.unique(idx[ok])),
            camera_coverage_fraction=len(np.unique(idx[ok])) / 210,
            median_abs_log_z=stats(z, 50),
            p90_abs_log_z=stats(z, 90),
            median_3d_gap_units=stats(gap, 50),
            p90_3d_gap_units=stats(gap, 90),
        )
    return out


def depth_metric(z, gt, scale):
    good = np.isfinite(gt) & (gt > 0)
    assert np.all(np.isfinite(z) & (z > 0))
    n = good.sum((1, 2))
    assert (n > 0).all()
    a = np.divide(z, gt, out=np.zeros_like(gt, dtype=float), where=good)
    return np.sum(np.where(good, abs(a * scale - 1), 0.0), (1, 2)) / n, n


def groups(names, ids):
    q = names == "traj_015"
    late = np.isin(ids, np.arange(232, 240))
    np.testing.assert_array_equal(ids[q], np.arange(225, 240))
    return dict(
        all210=np.ones(210, bool),
        **{n: names == n for n in np.unique(names)},
        first7=q & ~late,
        last8=late,
        other202=~late,
    )


def describe(t, r):
    return {
        f"{key}_{n}": y
        for x, key in [(t, "t_mm"), (r, "r_deg")]
        for y, n in zip(
            np.percentile(x, [50, 90, 95, 100]), ["median", "p90", "p95", "max"]
        )
    }


def compare(a, b):
    # Each error matrix stores per-frame position [mm] and angular [degrees] norm.
    diff = a - b
    eps = np.array([1e-4, 1e-6])
    win = diff < -eps
    loss = diff > eps
    row = dict(
        frames=len(a),
        both_better=int(win.all(axis=1).sum()),
        both_worse=int(loss.all(axis=1).sum()),
        both_better_rate=win.all(axis=1).mean(),
        both_worse_rate=loss.all(axis=1).mean(),
    )
    for i, v in enumerate(("t_mm", "r_deg")):
        row.update(
            {
                v + "_delta_rmse": rms(a[:, i]) - rms(b[:, i]),
                v + "_mean_gain": -np.mean(diff[:, i]),
                v + "_better": int(win[:, i].sum()),
                v + "_worse": int(loss[:, i].sum()),
                v + "_ties": int((~(win | loss)[:, i]).sum()),
                v + "_better_rate": win[:, i].mean(),
                v + "_worse_rate": loss[:, i].mean(),
            }
        )
    return row


def physical_change(base, p, g):
    t = (p[:, :3, 3] - base[:, :3, 3]) * 1e3
    t_goal = (g[:, :3, 3] - base[:, :3, 3]) * 1e3
    r = rotvec(base, p)
    r_goal = rotvec(base, g)
    return dict(
        update_mm=norm(t),
        update_deg=norm(r),
        max_axis_deg=abs(r).max(1),
        target_max_axis_deg=abs(r_goal).max(1),
        t_alignment=cosine(t, t_goal),
        r_alignment=cosine(r, r_goal),
        t_exceeds_initial=norm(t) > norm(t_goal) + 1e-4,
        r_exceeds_initial=norm(r) > norm(r_goal) + 1e-6,
        lower_bound_deg=np.maximum(0.0, norm(r_goal) - np.sqrt(3) * CAP),
        rotation_unreachable=(abs(r_goal).max(1) > CAP + 1e-5),
        saturated=(abs(r).max(1) > 0.95 * CAP),
    )


def path_change(cam, base, tracks):
    # Fit one radial component per track using only the native prediction and its correction.
    rows = []
    for n in np.unique(tracks):
        sel = tracks == n
        x, y = (z[sel, :3, 3] - z[sel, :3, 3][:1] for z in [base, cam])
        delta = y - x
        a = (delta * x).sum() / (x * x).sum()
        size = np.sum(delta * delta)
        radial = np.square(a * x).sum()
        rows.append(
            dict(
                trajectory=n,
                before=rms(norm(x)),
                after=rms(norm(y)),
                ratio=rms(norm(y)) / rms(norm(x)),
                radial_coefficient=a,
                update_sq=size,
                radial_sq=radial,
                radial_fraction=radial / size if size > 1e-16 else None,
            )
        )
    return rows


def fold(g, x, tracks):
    # Positive chord coordinate means progress along the actual full-track GT displacement.
    progress = np.zeros(len(g))
    angle = np.full(len(g), np.nan)
    for n in np.unique(tracks):
        sel = tracks == n
        v = g[sel, :3, 3]
        d = v[-1] - v[0]
        y = x[sel, :3, 3]
        progress[sel] = ((y - y[0]) @ d) / max(1e-12, d @ d)
        angle[np.flatnonzero(sel)[1:]] = directions(
            np.diff(v, axis=0), np.diff(y, axis=0)
        )
    return progress, angle


def main():
    from .common import digest

    seal = pose_seal()
    assert (
        digest(train_ids()) == seal["ids"]
        and sha(R / "protocol.md") == seal["protocol_sha"]
    )
    with np.load(W / "poses.npz") as z:
        np.testing.assert_array_equal(z["ids"], train_ids())
        pred = {name: z[name].astype(float) for name in NAMES}
        for name in NAMES:
            assert digest(z[name]) == seal["arrays"][name]
    for key in ("E5a", "Oracle"):
        assert sha(H / f"{key}.npz") == read(HR / f"{key}_init.json")["scene_sha"]
    ids = train_ids()
    names = np.concatenate(
        [np.repeat(n, len(seq)) for n, seq in sorted(split()["split"]["train"].items())]
    )
    cases = groups(names, ids)
    with np.load(H / "Oracle.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        g = z["c2w"].astype(float)
        truth = z["depth"].astype(float)
    with np.load(H / "E5a.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        base = z["c2w"]
        d, k = z["depth"].astype(float), z["K"]
    np.testing.assert_allclose(base, pred["R0"], rtol=0, atol=1e-7)
    assert sha(H / "matches.npz") == read(HR / "matches.json")["sha"]
    with np.load(H / "matches.npz") as a:
        hold = a["held"]
        m, cross = a["m"][hold], a["cross"][hold]
    overview = []
    tracks = []
    rpes = []
    frames = []
    details = []
    comparisons = []
    bins = []
    corr = []
    changes = []
    geo = []
    rpe_delta = []
    aligned = {}
    native_stats = {}
    maps = {}
    visual = {}
    g_local, shape_g = frame_local(g, names)
    gt_progress, _ = fold(g, g, names)
    assert np.isfinite(d).all()
    for key, cam in pred.items():
        assert np.isfinite(cam).all()
        np.testing.assert_allclose(cam[::15], base[::15], atol=1e-7, rtol=0)
        visual[key] = visual_stats(cam, d, k, m, cross, cases)
        for label, row in visual[key].items():
            geo.append(dict(method=key, held=label, **row))
        radius = path_change(cam, base, names)
        changes.extend([dict(method=key, **r) for r in radius])
        ns = sum(row["update_sq"] for row in radius)
        native_stats[key] = dict(
            radius_before=rms([row["before"] for row in radius]),
            radius_after=rms([row["after"] for row in radius]),
            radius_ratio_median=np.median([row["ratio"] for row in radius]),
            radial_fraction=(
                sum(row["radial_sq"] for row in radius) / ns if ns > 1e-16 else None
            ),
        )
        maps[key] = gauges(g, cam, base, names)
    assert all(
        maps[x]["P2_shared"].as_dict() == maps["R0"]["P2"].as_dict() for x in NAMES
    )
    depth_ref, n = depth_metric(d, truth, maps["R0"]["P2_shared"].scale)
    d_cache = {}
    for mode in MODES:
        for key, cam in pred.items():
            q = maps[key][mode]
            p = q.poses(cam)
            b = q.poses(base)
            aligned[mode, key] = p
            local, s = frame_local(p, names)
            lt, lr = errors(g_local, local)
            shape = norm(s - shape_g)
            t, r = errors(g, p)
            e = np.column_stack([t * 1000, r])
            update = physical_change(b, p, g)
            if q.scale not in d_cache:
                d_cache[q.scale] = depth_metric(d, truth, q.scale)[0]
            depth = d_cache[q.scale]
            prog, angle = fold(g, p, names)
            for i, index in enumerate(ids):
                frames.append(
                    dict(
                        method=key,
                        protocol=mode,
                        trajectory=names[i],
                        frame=index,
                        within=i % 15,
                        t_mm=e[i, 0],
                        r_deg=r[i],
                        local_mm=lt[i] * 1000,
                        local_deg=lr[i],
                        shape=shape[i],
                        depth_absrel=depth[i],
                        depth_absrel_shared=depth_ref[i],
                        progress=prog[i],
                        gt_progress=gt_progress[i],
                        motion_deg=angle[i],
                        x=p[i, 0, 3],
                        y=p[i, 1, 3],
                        z=p[i, 2, 3],
                        gt_x=g[i, 0, 3],
                        gt_y=g[i, 1, 3],
                        gt_z=g[i, 2, 3],
                        **{k: v[i] for k, v in update.items()},
                    )
                )
            for label, mask in cases.items():
                row = dict(
                    method=key, protocol=mode, subset=label, frames=int(mask.sum())
                )
                y = e[mask]
                u = {name: v[mask] for name, v in update.items()}
                summary = dict(
                    **row,
                    ate=rms(y[:, 0]) / 1e3,
                    t_mm=rms(y[:, 0]),
                    r_deg=rms(y[:, 1]),
                    **describe(y[:, 0], y[:, 1]),
                    local_mm=rms(lt[mask]) * 1000,
                    local_deg=rms(lr[mask]),
                    shape=rms(shape[mask]),
                    t_sse_fraction=y[:, 0] @ y[:, 0] / (e[:, 0] @ e[:, 0]),
                    r_sse_fraction=y[:, 1] @ y[:, 1] / (e[:, 1] @ e[:, 1]),
                    depth_absrel=np.average(depth[mask], weights=n[mask]),
                    depth_absrel_shared=np.average(depth_ref[mask], weights=n[mask]),
                    change_mm=rms(u["update_mm"]),
                    change_deg=rms(u["update_deg"]),
                    max_axis_deg=u["max_axis_deg"].max(),
                    max_update_deg=u["update_deg"].max(),
                    exceeds_rotation_box=u["rotation_unreachable"].sum(),
                    near_rotation_cap=u["saturated"].sum(),
                    update_exceeds_initial_t=u["t_exceeds_initial"].sum(),
                    update_exceeds_initial_r=u["r_exceeds_initial"].sum(),
                    rotation_bound_rmse_deg=rms(u["lower_bound_deg"]),
                    t_cos=finite_mean(u["t_alignment"]),
                    r_cos=finite_mean(u["r_alignment"]),
                    t_cos_count=np.isfinite(u["t_alignment"]).sum(),
                    r_cos_count=np.isfinite(u["r_alignment"]).sum(),
                    t_forward=(u["t_alignment"] > 0).sum(),
                    r_forward=(u["r_alignment"] > 0).sum(),
                    incoming_reverse_steps=(angle[mask] > 90).sum(),
                    incoming_count=np.isfinite(angle[mask]).sum(),
                    incoming_direction_deg=finite_mean(angle[mask]),
                )
                details.append(summary)
                if label in ("all210", *np.unique(names)):
                    stats = aligned_stats(p[mask], g[mask], names[mask])
                    if label == "all210":
                        overview.append(
                            dict(
                                **summary,
                                **native_stats[key],
                                **visual[key]["all"],
                                **{a: v for a, v in stats.items() if a not in summary},
                            )
                        )
                    else:
                        tracks.append(dict(**row, **stats))
                    for lag in LAGS:
                        rpes.append(
                            dict(
                                **row,
                                k=lag,
                                pairs=stats[f"rpe{lag}_pairs"],
                                rpe_mm=1000 * stats[f"rpe{lag}_t"],
                                rpe_deg=stats[f"rpe{lag}_r"],
                            )
                        )
            if key == "R0":
                continue
            ref = aligned[mode, "R0"]
            baseline = np.stack(errors(g, ref), axis=1) * [1e3, 1]
            for j, (field, limits) in enumerate(
                [
                    ("translation_mm", [0, 50, 100, 200, 500, np.inf]),
                    ("rotation_deg", [0, 2, 5, 10, 20, np.inf]),
                ]
            ):
                err = baseline[:, j]
                gain = err - e[:, j]
                upd = update["update_mm" if j == 0 else "update_deg"]
                for lo, hi in zip(limits, limits[1:]):
                    sel = (err >= lo) & (err < hi)
                    bins.append(
                        dict(
                            method=key,
                            protocol=mode,
                            axis=field,
                            low=lo,
                            high=hi if np.isfinite(hi) else "",
                            frames=int(sel.sum()),
                            initial_mean=finite_mean(err[sel]),
                            gain_mean=finite_mean(gain[sel]),
                            update_mean=finite_mean(upd[sel]),
                            improved=int(
                                (gain[sel] > (1e-4 if j == 0 else 1e-6)).sum()
                            ),
                        )
                    )
                for sub in ("all210", "last8", "other202"):
                    mask = cases[sub]
                    corr.append(
                        dict(
                            method=key,
                            protocol=mode,
                            axis=field,
                            subset=sub,
                            n=mask.sum(),
                            spearman_initial_vs_gain=spearmanr(
                                err[mask], gain[mask]
                            ).statistic,
                            spearman_initial_vs_update=spearmanr(
                                err[mask], upd[mask]
                            ).statistic,
                        )
                    )
        for c in (1, 2, 3):
            for i, j in [(1, 0), (2, 0), (3, 0), (3, 1), (3, 2)]:
                left = f"C{c}-R{i}"
                right = f"C{c}-R{j}" if j else "R0"
                a, b = (
                    np.stack(errors(g, aligned[mode, x]), axis=1) * [1e3, 1]
                    for x in (left, right)
                )
                for sub, mask in cases.items():
                    comparisons.append(
                        dict(
                            protocol=mode,
                            candidate=left,
                            reference=right,
                            subset=sub,
                            **compare(a[mask], b[mask]),
                        )
                    )
                for lag in LAGS:
                    a, b = (
                        [
                            q
                            for q in rpes
                            if q["protocol"] == mode
                            and q["method"] == x
                            and q["subset"] == "all210"
                            and q["k"] == lag
                        ][0]
                        for x in (left, right)
                    )
                    rpe_delta.append(
                        dict(
                            protocol=mode,
                            candidate=left,
                            reference=right,
                            k=lag,
                            pairs=a["pairs"],
                            delta_rpe_mm=a["rpe_mm"] - b["rpe_mm"],
                            delta_rpe_deg=a["rpe_deg"] - b["rpe_deg"],
                        )
                    )
    assert len(overview) == 40 and len(frames) == 8400
    ref = overview[0]
    assert abs(ref["t_mm"] - 171.46) < 0.1 and abs(ref["r_deg"] - 5.7587) < 0.001
    assert (
        abs(ref["depth_absrel"] - 0.0828) < 0.001
        and abs(ref["median_px"] - 0.741) < 0.002
    )
    assert all(
        row["pairs"] == (14 if row["subset"] == "all210" else 1) * (15 - row["k"])
        for row in rpes
    )
    assert all(row["max_axis_deg"] < 20.001 for row in details)
    assert all(
        row["t_mm_better"] + row["t_mm_worse"] + row["t_mm_ties"] == row["frames"]
        for row in comparisons
    )
    for key, rows in dict(
        summary=overview,
        trajectory=tracks,
        rpe=rpes,
        frames=frames,
        subsets=details,
        pairs=comparisons,
        bins=bins,
        correlations=corr,
        radius=changes,
        geometry=geo,
        rpe_pairs=rpe_delta,
    ).items():
        # Empty cells are undefined angles (first step or zero direction) or absent bin observations.
        for row in rows:
            for field, value in row.items():
                if isinstance(value, (float, np.floating)) and not np.isfinite(value):
                    assert field in (
                        "motion_deg",
                        "t_alignment",
                        "r_alignment",
                        "spearman_initial_vs_gain",
                        "spearman_initial_vs_update",
                    )
                    row[field] = None
        table("pose_" + key + ".csv", rows)
    write(
        R / "pose_audit.json",
        dict(
            gt_sha256=sha(H / "Oracle.npz"),
            predictions_sha256=sha(W / "poses.npz"),
            matches_sha256=sha(H / "matches.npz"),
            shared_centres_sha256=hashlib.sha256(
                np.ascontiguousarray(base[:, :3, 3])
            ).hexdigest(),
            mapping={
                k: {mode: m.as_dict() for mode, m in v.items()} for k, v in maps.items()
            },
            samples="TRAIN diagnostics only after pose seal. Prior same-scene TRAIN supervision. GT from E1 TRAIN-only Oracle scene. No per-track fits.",
            units="ATE and *_t are metres under each protocol. P0 assumes 1 E5a unit per metre. P1 uses the first TRAIN trajectory of unmodified E5a. P2 refits globally per candidate. P2_shared fixes R0 transform.",
            depth="AbsRel over positive GT optical z. No predicted depth changed. Per-method P2 may change the evaluation scale only. depth_absrel_shared fixes R0 camera-to-GT scale.",
            motion="Local transforms are relative to the real trajectory start. Shape RMS uses local centre vectors divided by each path RMS radius. Direction uses consecutive body translations within each track. Lagged errors in each track use inverse(T_i) @ T_(i+k).",
            reversal="incoming_reverse_steps counts consecutive displacements >90 deg from GT in the common world, indexed by destination frame. progress is displacement projected on the full GT end-to-start chord divided by its squared norm.",
            update="Physical change and alignment compare the updated camera versus R0 in the same candidate map. Cosines compare camera-centre changes with GT target displacements and body rotation-log vectors with desired body rotations. Omit zero vectors. P2 global errors include changed gauge.",
            rotation_limit="Each H1 twist component is bounded by 20 degrees, norm <=34.641 degrees. Targets outside the box cannot be corrected exactly in one step. Near cap uses >95% of any component. Norm-only lower bound max(0, target degrees - sqrt(3)*20) is conservative. Updates larger than initial errors are counted separately from error regressions.",
            radius="Native unaligned centres relative to each predicted first frame. Per-track radial component is the projection of the 45D change on the corresponding baseline path. Pooled share sums energies over all tracks first.",
            counts="Win if error decreases by >1e-4 mm or >1e-6 degrees. Gains use reference minus candidate errors. Delta RMSE uses candidate minus reference. Equality counts in denominators.",
            held="E1 withheld image pairs only. One match contributes the mean of two projections. Require positive depth both ways. Camera coverage counts endpoints of matches within 5px. 3D gap between two backprojections in native E5a units. Subset rows include matches touching at least one camera in that subset. Such rows overlap and covered_subset_cameras restricts the count to the subset.",
            reference_checks=[
                "171.46 mm",
                "5.7587 degrees",
                "8.28 percent depth AbsRel",
                "0.741 px held median",
            ],
        ),
    )
    pose_seal()
    for row in overview[:10]:
        print(
            row["method"],
            *(
                round(row[k], 5)
                for k in [
                    "t_mm",
                    "r_deg",
                    "local_mm",
                    "local_deg",
                    "median_px",
                    "shape",
                ]
            ),
        )


if __name__ == "__main__":
    main()
