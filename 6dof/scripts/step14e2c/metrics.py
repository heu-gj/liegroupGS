"""Offline TRAIN-trajectory diagnostics of sealed Step14E-2C predictions.

Never import in the trainer. The E2 shared reference is historical, for
comparability only. The fold reference is fitted using training tracks only.
Neither reference is applied to the projection test or the exported poses.
"""

from collections import defaultdict

import numpy as np
from scipy.stats import rankdata

from step14a.metrics import errors
from step14e1.sim3 import Similarity, fit
from step14e2.pose import (
    LAGS,
    aligned_stats,
    compare,
    depth_metric,
    describe,
    directions,
    finite_mean,
    fold,
    frame_local,
    groups,
    movement,
    norm,
    pairs,
    path_change,
    physical_change,
    rms,
    visual_stats,
)
from .common import E, ER, H, HR, R, W, DOMAINS, digest, read, sha, table, write

BINS = ((0, 50, 100, 200, 500, np.inf), (0, 2, 5, 10, 20, np.inf))
N = 210
ANCHOR = np.arange(N) % 15 == 0


def whole_tracks(ids, names, folds):
    """Verify one fold per trajectory, and no overlapping frame identities."""
    assert ids.shape == names.shape == folds.shape == (N,)
    assert len(set(ids)) == N and np.issubdtype(folds.dtype, np.integer)
    unique, ix, counts = np.unique(names, return_index=True, return_counts=True)
    assert len(unique) == 14 and (counts == 15).all()
    np.testing.assert_array_equal(ix, np.arange(0, N, 15))
    np.testing.assert_array_equal(folds, np.repeat(folds[::15], 15))
    np.testing.assert_array_equal(names, np.repeat(unique, 15))


def fit_training_maps(base, gt, names, folds):
    """Fit exactly one Sim(3) per fold. A held camera never enters fit()."""
    transforms = {}
    audit = []
    for f in np.unique(folds):
        val = folds == f
        train = ~val
        assert train.any() and val.any() and not set(names[train]) & set(names[val])
        tr = fit(base[train, :3, 3], gt[train, :3, 3])
        transforms[int(f)] = tr
        audit.append(
            dict(
                fold=int(f),
                train_tracks=sorted(set(names[train])),
                held_tracks=sorted(set(names[val])),
                train_count=int(train.sum()),
                source_sha=digest(base[train, :3, 3]),
                target_sha=digest(gt[train, :3, 3]),
                **tr.as_dict(),
            )
        )
    assert sum(len(a["held_tracks"]) for a in audit) == 14
    return transforms, audit


def align(poses, folds, maps):
    out = np.empty_like(poses, dtype=float)
    scales = np.empty(N, dtype=float)
    for f in np.unique(folds):
        take = folds == f
        tr = maps[int(f)]
        out[take] = tr.poses(poses[take])
        scales[take] = tr.scale
    return out, scales


def rank_corr(x, y):
    """Descriptive Spearman rho. No p-values computed for correlated frames."""
    if len(x) < 3 or np.ptp(x) < 1e-12 or np.ptp(y) < 1e-12:
        return None
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def gate_stats(gate, ref, gain, update, mask, severe_threshold):
    """Ignore the locked first camera of each trajectory in gate summaries."""
    active = mask & ~ANCHOR
    v = gate[active]
    assert len(v)
    low, high = v <= 0.01, v >= 0.99
    # The top historical bin is a descriptive target only. Area under ROC
    # uses average ranks for ties and is undefined if either class is absent.
    severe = ref[active] >= severe_threshold
    pos = int(severe.sum())
    neg = len(v) - pos
    auroc = (
        ((rankdata(v)[severe].sum() - pos * (pos + 1) / 2) / (pos * neg))
        if pos and neg
        else None
    )
    return dict(
        n=len(v),
        severe_threshold=severe_threshold,
        severe_n=pos,
        gate_severe_auroc=auroc,
        gate_mean=v.mean(),
        gate_all_mean=gate[mask].mean(),
        gate_std=v.std(),
        gate_min=v.min(),
        gate_max=v.max(),
        gate_p05=np.percentile(v, 5),
        gate_median=np.median(v),
        gate_p95=np.percentile(v, 95),
        gate_low_rate=low.mean(),
        gate_high_rate=high.mean(),
        gate_saturated_rate=(low | high).mean(),
        gate_constant=bool(np.ptp(v) < 1e-6),
        gate_spearman_initial=rank_corr(v, ref[active]),
        gate_spearman_gain=rank_corr(v, gain[active]),
        gate_spearman_update=rank_corr(v, update[active]),
        initial_spearman_update=rank_corr(ref[active], update[active]),
        initial_spearman_gain=rank_corr(ref[active], gain[active]),
    )


def error_bins(identifier, base, e, delta, gates):
    for j, axis in enumerate(("translation_mm", "rotation_deg")):
        for lo, hi in zip(BINS[j], BINS[j][1:]):
            ref = base[:, j]
            mask = (ref >= lo) & (ref < hi)
            gain = (ref - e[:, j])[mask]
            tol = (1e-4, 1e-6)[j]
            yield dict(
                **identifier,
                axis=axis,
                low=lo,
                high=hi if np.isfinite(hi) else None,
                frames=int(mask.sum()),
                initial_mean=finite_mean(ref[mask]),
                final_mean=finite_mean(e[mask, j]),
                gain_mean=finite_mean(gain),
                gain_median=np.median(gain) if len(gain) else None,
                update_mean=finite_mean(delta[mask, j]),
                improved=int((gain > tol).sum()),
                worsened=int((gain < -tol).sum()),
                ties=int((np.abs(gain) <= tol).sum()),
                gate_mean=finite_mean(gates[mask & ~ANCHOR, j]),
            )


def lag_values(p, g, names):
    data = {}
    for k in LAGS:
        i, j = pairs(names, k)
        assert (j - i == k).all() and len(i) == 14 * (15 - k)
        a, b = movement(g, i, j), movement(p, i, j)
        t, r = errors(a, b)
        angle = directions(a[:, :3, 3], b[:, :3, 3])
        data[k] = i, j, t, r, angle
    return data


def motion_scores(data, sel):
    """For subsets, retain only pairs with both endpoints in the subset."""
    out = {}
    for k, (i, j, t, r, angle) in data.items():
        use = sel[i] & sel[j]
        out.update(
            {
                f"rpe{k}_pairs": int(use.sum()),
                f"rpe{k}_t": rms(t[use]) if use.any() else None,
                f"rpe{k}_r": rms(r[use]) if use.any() else None,
            }
        )
        if k == 1:
            ok = angle[use]
            out.update(
                direction_deg=finite_mean(ok),
                direction_pairs=int(np.isfinite(ok).sum()),
            )
    return out


def radial_summary(rows, cam, base, sel):
    # These are per-track statistics in the original visual units.
    u = sum(q["update_sq"] for q in rows)
    radial = sum(q["radial_sq"] for q in rows)
    rb = rms([q["before"] for q in rows])
    ra = rms([q["after"] for q in rows])
    ratios = [q["ratio"] for q in rows]
    med = np.median(ratios)

    def spread(x):
        c = x[sel, :3, 3]
        return rms(norm(c - c.mean(0)))

    ratio = spread(cam) / spread(base)
    return dict(
        radius_before=rb,
        radius_after=ra,
        ratio=med,
        radius_ratio_median=med,
        radius_ratio_p05=np.percentile(ratios, 5),
        radius_ratio_p95=np.percentile(ratios, 95),
        path_scale_drift=ra / rb - 1,
        scene_scale_ratio=ratio,
        scene_scale_drift=ratio - 1,
        radial_fraction=radial / u if u > 1e-16 else None,
        nonradial_fraction=max(0.0, 1 - radial / u) if u > 1e-16 else None,
        radial_rms_units=np.sqrt(radial / sel.sum()),
        nonradial_rms_units=np.sqrt(max(0.0, u - radial) / sel.sum()),
    )


def native_geometry(cam, base, names, d, k, m, cross, cases):
    visual = visual_stats(cam, d, k, m, cross, cases)
    path = path_change(cam, base, names)
    radius = {}
    for q in path:
        f = q["radial_fraction"]
        q["nonradial_fraction"] = None if f is None else max(0.0, 1 - f)
        q["nonradial_sq"] = max(0.0, q["update_sq"] - q["radial_sq"])
    for name, sel in cases.items():
        if name in ("first7", "last8", "other202"):
            continue
        inside = set(names[sel])
        rows = [q for q in path if q["trajectory"] in inside]
        assert len(rows) * 15 == sel.sum()
        radius[name] = radial_summary(rows, cam, base, sel)
    return visual, path, radius


def incoming(p, g, names):
    """Incoming-step speed relative to GT, and internal heading changes."""
    speed = np.full(N, np.nan)
    turn = np.full(N, np.nan)
    gt_turn = np.full(N, np.nan)
    for key in np.unique(names):
        ix = np.flatnonzero(names == key)
        v, w = (np.diff(a[ix, :3, 3], axis=0) for a in (p, g))
        speed[ix[1:]] = norm(v) / np.maximum(norm(w), 1e-12)
        for a, buf in [(v, turn), (w, gt_turn)]:
            buf[ix[2:]] = directions(a[:-1], a[1:])
    return speed, turn, gt_turn


def evaluate(rows, tag, names, ids, folds, gt, p, b, gates, visual, radius, depth, n):
    """All errors use immutable pose stacks. No per-path optimal transform."""
    local, s = frame_local(p, names)
    gt_local, sg = frame_local(gt, names)
    lt, lr = errors(gt_local, local)
    shape = norm(s - sg)
    e = np.stack(errors(gt, p), axis=1) * [1e3, 1]
    ref = np.stack(errors(gt, b), axis=1) * [1e3, 1]
    gain = ref - e
    u = physical_change(b, p, gt)
    delta = np.column_stack((u["update_mm"], u["update_deg"]))
    progress, angle = fold(gt, p, names)
    expected, _ = fold(gt, gt, names)
    speed, turn, gt_turn = incoming(p, gt, names)
    lags = lag_values(p, gt, names)
    rows["bins"].extend(error_bins(tag, ref, e, delta, gates))
    for i, index in enumerate(ids):
        rows["frames"].append(
            dict(
                **tag,
                frame=index,
                trajectory=names[i],
                within=i % 15,
                fold=folds[i],
                anchor=bool(ANCHOR[i]),
                g_t=gates[i, 0],
                g_r=gates[i, 1],
                initial_t_mm=ref[i, 0],
                initial_r_deg=ref[i, 1],
                t_mm=e[i, 0],
                r_deg=e[i, 1],
                local_mm=lt[i] * 1e3,
                local_deg=lr[i],
                gain_mm=gain[i, 0],
                gain_deg=gain[i, 1],
                shape=shape[i],
                depth_absrel=depth[i],
                progress=progress[i],
                gt_progress=expected[i],
                motion_deg=angle[i],
                speed_ratio=speed[i],
                turn_deg=turn[i],
                gt_turn_deg=gt_turn[i],
                x=p[i, 0, 3],
                y=p[i, 1, 3],
                z=p[i, 2, 3],
                gt_x=gt[i, 0, 3],
                gt_y=gt[i, 1, 3],
                gt_z=gt[i, 2, 3],
                update_mm=delta[i, 0],
                update_deg=delta[i, 1],
                max_axis_deg=u["max_axis_deg"][i],
                t_alignment=u["t_alignment"][i],
                r_alignment=u["r_alignment"][i],
                target_max_axis_deg=u["target_max_axis_deg"][i],
                exceeds_old_rotation_box=bool(u["rotation_unreachable"][i]),
            )
        )
    for name, sel in subsets(names, ids).items():
        sub = dict(**tag, subset=name)
        active = sel & ~ANCHOR
        mask = sel & ANCHOR
        stats = motion_scores(lags, sel)
        for k in LAGS:
            t = stats[f"rpe{k}_t"]
            rows["rpe"].append(
                dict(
                    **sub,
                    k=k,
                    pairs=stats[f"rpe{k}_pairs"],
                    rpe_mm=None if t is None else t * 1e3,
                    rpe_deg=stats[f"rpe{k}_r"],
                )
            )
        for j, axis in enumerate("tr"):
            details = gate_stats(
                gates[:, j], ref[:, j], gain[:, j], delta[:, j], sel, BINS[j][-2]
            )
            rows["gates"].append(dict(**sub, axis=axis, **details))
        err = e[sel]
        flags = compare(err, ref[sel])
        good = np.isfinite(speed[sel])
        degree = angle[sel]
        t_cos, r_cos = (u[k][sel] for k in ("t_alignment", "r_alignment"))
        held = visual["all" if name == "all210" else name]
        info = dict(
            **sub,
            **flags,
            **describe(err[:, 0], err[:, 1]),
            ate=rms(err[:, 0]) / 1e3,
            t_mm=rms(err[:, 0]),
            r_deg=rms(err[:, 1]),
            t_rmse=rms(err[:, 0]) / 1e3,
            rot_rmse=rms(err[:, 1]),
            initial_t_mm=rms(ref[sel, 0]),
            initial_r_deg=rms(ref[sel, 1]),
            gain_mm=rms(ref[sel, 0]) - rms(err[:, 0]),
            gain_deg=rms(ref[sel, 1]) - rms(err[:, 1]),
            anchor_t=rms(e[mask, 0]) / 1e3 if mask.any() else None,
            anchor_r=rms(e[mask, 1]) if mask.any() else None,
            local_mm=rms(lt[sel]) * 1e3,
            local_deg=rms(lr[sel]),
            shape=rms(shape[sel]),
            depth_absrel=np.average(depth[sel], weights=n[sel]),
            change_mm=rms(delta[sel, 0]),
            change_deg=rms(delta[sel, 1]),
            mean_update_mm=delta[sel, 0].mean(),
            mean_update_deg=delta[sel, 1].mean(),
            max_update_mm=delta[sel, 0].max(),
            max_update_deg=delta[sel, 1].max(),
            max_axis_deg=u["max_axis_deg"][sel].max(),
            exceeds_old_rotation_box=u["rotation_unreachable"][sel].sum(),
            update_exceeds_initial_t=u["t_exceeds_initial"][sel].sum(),
            update_exceeds_initial_r=u["r_exceeds_initial"][sel].sum(),
            t_cos=finite_mean(t_cos),
            r_cos=finite_mean(r_cos),
            t_cos_count=np.isfinite(t_cos).sum(),
            r_cos_count=np.isfinite(r_cos).sum(),
            t_forward=(t_cos > 0).sum(),
            r_forward=(r_cos > 0).sum(),
            incoming_reverse_steps=(degree > 90).sum(),
            incoming_count=np.isfinite(degree).sum(),
            incoming_direction_deg=finite_mean(degree),
            incoming_speed_ratio_median=np.median(speed[sel][good]),
            incoming_speed_anomalies=((speed[sel] < 0.5) | (speed[sel] > 2)).sum(),
            path_turns_over90=(turn[sel] > 90).sum(),
            gt_turns_over90=(gt_turn[sel] > 90).sum(),
            g_t_mean=gates[active, 0].mean(),
            g_r_mean=gates[active, 1].mean(),
            g_t_std=gates[active, 0].std(),
            g_r_std=gates[active, 1].std(),
            gate_abs_diff=np.abs(gates[active, 0] - gates[active, 1]).mean(),
            gate_axis_corr=rank_corr(gates[active, 0], gates[active, 1]),
            **stats,
            **radius.get(name, {}),
            **held,
        )
        rows["subsets"].append(info)
        if name == "all210":
            # Reconcile the assembled rows with the unchanged historical evaluator.
            against = aligned_stats(p, gt, names)
            for k in ("ate", "rot_rmse", "shape", "anchor_t", "anchor_r", *stats):
                np.testing.assert_allclose(info[k], against[k], rtol=1e-9, atol=1e-9)
            rows["summary"].append(info)
        elif name.startswith("traj_"):
            rows["trajectory"].append(dict(**info, trajectory=name, fold=folds[sel][0]))


def subsets(names, ids):
    return dict(**groups(names, ids), no015=names != "traj_015")


def load_inputs():
    """Read only historical TRAIN references, after checking the prediction bank."""
    seal = read(R / "prediction_seal.json")
    assert sha(W / "predictions.npz") == seal["sha256"]
    source = read(R / "data.json")
    assert sha(W / "data.npz") == source["file"]["sha256"]
    assert sha(R / "folds.json") == source["folds"]
    assert sha(R / "plan.json") == source["plan"]
    assert source["domain_order"] == DOMAINS
    historical = read(ER / "pose_audit.json")
    for name in ("E5a", "Oracle"):
        assert sha(H / f"{name}.npz") == read(HR / f"{name}_init.json")["scene_sha"]
    assert sha(E / "S5.npz") == read(ER / "S5_init.json")["scene_sha"]
    with np.load(W / "data.npz") as z:
        ids = z["ids"]
        names = z["tracks"].astype(str)
        gt = z["gt"].astype(float)
        base = z["pose"].astype(float)
        depth = z["depth"]
        k = z["K"]
    assert (
        base.shape == (3, N, 4, 4)
        and k.shape == (3, N, 3, 3)
        and depth.shape == (3, N, 120, 160)
    )
    assert np.isfinite(depth).all() and (depth > 0).all()
    with np.load(H / "Oracle.npz") as z:
        np.testing.assert_array_equal(ids, z["ids"])
        np.testing.assert_allclose(gt, z["c2w"], rtol=0, atol=1e-9)
        truth = z["depth"].astype(float)
    with np.load(H / "E5a.npz") as z:
        np.testing.assert_array_equal(ids, z["ids"])
        np.testing.assert_array_equal(base[0], z["c2w"])
    assert digest(base[0, :, :3, 3]) == historical["shared_centres_sha256"]
    with np.load(E / "S5.npz") as z:
        np.testing.assert_array_equal(ids, z["ids"])
        s5 = (z["c2w"], z["depth"], z["K"])
    assert sha(H / "matches.npz") == historical["matches_sha256"]
    with np.load(H / "matches.npz") as a:
        m = a["m"]
        hold = a["held"]
        i, j = m[:, :2].astype(int).T
        assert (i < j).all() and (i >= 0).all() and (j < N).all()
        pair = i * N + j
        assert not set(pair[hold]) & set(pair[~hold])
        assert len(set(pair[hold])) == 522 and hold.sum() == 13453
        matches = m[hold]
        cross = a["cross"][hold]
        np.testing.assert_array_equal(cross, names[i[hold]] != names[j[hold]])
    locked = historical["mapping"]["R0"]["P2_shared"]
    shared = Similarity(
        locked["scale"], np.array(locked["rotation"]), np.array(locked["translation"])
    )
    return seal, ids, names, gt, base, depth, k, truth, s5, matches, cross, shared


def check_predictions(tag, ids, names, pred, base, gate, folds):
    whole_tracks(ids, names, folds)
    nfold = {"pilot": 3, "oof": 14, "stability": 14, "mix": 14, "full": 1}[tag["phase"]]
    assert len(np.unique(folds)) == nfold and (
        (folds == -1).all() if nfold == 1 else (folds >= 0).all()
    )
    assert pred.shape == (N, 4, 4) and np.isfinite(pred).all()
    rot = pred[:, :3, :3]
    np.testing.assert_allclose(np.linalg.det(rot), 1, atol=1e-5)
    np.testing.assert_allclose(
        rot.transpose(0, 2, 1) @ rot, np.broadcast_to(np.eye(3), (N, 3, 3)), atol=1e-5
    )
    np.testing.assert_allclose(pred[:, 3], np.tile([0, 0, 0, 1], (N, 1)), atol=1e-6)
    assert (
        gate.shape == (N, 2)
        and np.isfinite(gate).all()
        and gate.min() >= 0
        and gate.max() <= 1
    )
    if tag["method"] != "S5":
        np.testing.assert_allclose(pred[ANCHOR], base[ANCHOR], rtol=0, atol=1e-7)
    if tag["method"] == "A0":
        np.testing.assert_array_equal(pred, base)


def normalize_rows(rows):
    """Preserve full RMS inputs, and omit only undefined angular statistics."""
    for src in rows:
        row = src.copy()
        for k, v in row.items():
            if isinstance(v, (float, np.floating)):
                if not np.isfinite(v):
                    assert np.isnan(v) and k in (
                        "motion_deg",
                        "speed_ratio",
                        "turn_deg",
                        "gt_turn_deg",
                        "t_alignment",
                        "r_alignment",
                    ), (k, v)
                    row[k] = None
                elif k not in ("t_mm", "r_deg") and not k.startswith("rpe"):
                    row[k] = f"{v:.10g}"
        yield row


def baseline_checks(rows):
    checked = {}
    for q in rows["summary"]:
        method = q["method"]
        if (
            q["protocol"] != "P2_shared"
            or q["domain"] != "high"
            or method not in ("A0", "A1", "S5")
        ):
            continue
        hist = {
            "A0": [171.46345, 5.75874, 0.74091],
            "A1": [1016.97656, 6.22204, 14.08817],
            "S5": [157.9192, 5.69380, 0.43293],
        }[method]
        scores = [q["t_mm"], q["r_deg"], q["median_px"]]
        np.testing.assert_allclose(scores, hist, rtol=0, atol=1e-3)
        checked[method] = scores
    assert len(checked) == 3
    return checked


def main():
    seal, ids, names, gt, base, depth, k, truth, s5, m, cross, shared = load_inputs()
    plan = read(R / "plan.json")
    gold = {(v["phase"], v["fold"]): v["mapping"] for v in read(R / "folds.json")}
    np.testing.assert_array_equal(names, np.repeat(plan["tracks"], 15))
    np.testing.assert_array_equal(ids, read(R / "history.json")["train_ids"])
    data_sha = sha(W / "data.npz")
    seen = set()
    masks = subsets(names, ids)
    audits = {}
    rows = defaultdict(list)
    transform_cache = {}
    depth_cache = {}
    legal = dict(anchors=0.0, fixed_centres=0.0, fixed_rotations=0.0)
    with np.load(W / "predictions.npz") as bank:
        for entry in seal["rows"]:
            key = entry["key"]
            tag = {k: entry[k] for k in ("phase", "domain", "method", "step")}
            assert tuple(tag.values()) not in seen
            seen.add(tuple(tag.values()))
            method = tag["method"]
            dom = tag["domain"]
            ix = DOMAINS.index(dom)
            phase = tag["phase"]
            pred = bank[key + "__pose"].astype(float)
            gate = bank[key + "__gate"].astype(float)
            folds = bank[key + "__fold"]
            original = base[ix]
            check_predictions(tag, ids, names, pred, original, gate, folds)
            assigned = plan["folds"]["oof" if phase == "stability" else phase]
            np.testing.assert_array_equal(folds, np.repeat(assigned, 15))
            if method == "S5":
                assert dom == "high"
                np.testing.assert_allclose(pred, s5[0], rtol=0, atol=1e-7)
                d, ki = s5[1:]
            else:
                err = float(np.abs(pred[ANCHOR] - original[ANCHOR]).max())
                legal["anchors"] = max(legal["anchors"], err)
                d, ki = depth[ix], k[ix]
            if method in ("D1", "D1M"):
                err = float(np.abs(pred[:, :3, 3] - original[:, :3, 3]).max())
                legal["fixed_centres"] = max(legal["fixed_centres"], err)
                assert err < 1e-10
            if method == "D2":
                err = float(np.abs(pred[:, :3, :3] - original[:, :3, :3]).max())
                legal["fixed_rotations"] = max(legal["fixed_rotations"], err)
                assert err < 1e-10
            if method == "C1":
                np.testing.assert_allclose(gate[:, 0], gate[:, 1], atol=1e-7)
            visual, path, radius = native_geometry(
                pred, original, names, d, ki, m, cross, masks
            )
            scheme = dom + "_" + ("pilot" if phase == "pilot" else "loo")
            if phase != "full" and scheme not in transform_cache:
                transform_cache[scheme], audits[scheme] = fit_training_maps(
                    original, gt, names, folds
                )
                if dom == "high":
                    family = "pilot" if phase == "pilot" else "oof"
                    for idx, tr in transform_cache[scheme].items():
                        assert tr.as_dict() == gold[family, idx]
            for protocol in (
                ("P2_shared",) if phase == "full" else ("fold_train", "P2_shared")
            ):
                cfg = plan["config"].get("F3" if method == "M0" else method, {})
                keys = dict(**tag, protocol=protocol, gate_type=cfg.get("gate", 0))
                if protocol == "P2_shared":
                    p, b = shared.poses(pred), shared.poses(original)
                    scales = shared.scale
                else:
                    maps = transform_cache[scheme]
                    p, scales = align(pred, folds, maps)
                    b, _ = align(original, folds, maps)
                    scales = scales[:, None, None]
                depkey = (dom, method == "S5", protocol, scheme)
                if depkey not in depth_cache:
                    depth_cache[depkey] = depth_metric(d, truth, scales)
                rows["radius"].extend(dict(**keys, **q) for q in path)
                rows["geometry"].extend(
                    dict(**keys, held=name, **vals) for name, vals in visual.items()
                )
                evaluate(
                    rows,
                    keys,
                    names,
                    ids,
                    folds,
                    gt,
                    p,
                    b,
                    gate,
                    visual,
                    radius,
                    *depth_cache[depkey],
                )
    assert len(seen) == len(seal["rows"])
    nsum = sum(1 if q["phase"] == "full" else 2 for q in seal["rows"])
    for field, factor in dict(
        summary=1,
        trajectory=14,
        radius=14,
        subsets=19,
        geometry=21,
        frames=210,
        rpe=19 * 6,
        gates=19 * 2,
        bins=10,
    ).items():
        assert len(rows[field]) == nsum * factor, (
            field,
            len(rows[field]),
            nsum * factor,
        )
    checked = baseline_checks(rows)
    assert (
        sha(W / "predictions.npz") == seal["sha256"] and sha(W / "data.npz") == data_sha
    )
    outputs = {}
    for name, items in rows.items():
        path = f"pose_{name}.csv"
        table(path, normalize_rows(items))
        outputs[path] = dict(rows=len(items), sha256=sha(R / path))
    write(
        R / "pose_audit.json",
        dict(
            prediction_bank_sha256=seal["sha256"],
            data_sha256=data_sha,
            held_matches_sha256=sha(H / "matches.npz"),
            gt_train_sha256=sha(H / "Oracle.npz"),
            S5_sha256=sha(E / "S5.npz"),
            shared_centres_sha256=digest(base[0, :, :3, 3]),
            shared_transform=shared.as_dict(),
            fold_transforms=audits,
            states=len(seen),
            reference_checks=checked,
            locked_motion_max_abs=legal,
            files=outputs,
            units="ATE, anchor_t and rpe*_t in metres. Translation columns with mm in millimetres. Rotation in degrees. Visual-radius columns in native normalized scene units.",
            evaluation="TRAIN only, after prediction seal. fold_train uses only uncorrected training-fold centres of the given domain for one common Sim(3) per split. The whole held track is evaluated in that fixed map. P2_shared reuses historical E5a alignment of all 210 TRAIN centres for post-hoc comparison only. FULL is in-sample. A1 and S5 are descriptive references, not newly fitted OOF models.",
            geometry="Independent historical E1 matches, 13,453 observations from 522 ordered image pairs disjoint from fitting pairs. Bidirectional projection in the original 160x120 prediction grid. The same intrinsic diagnostic is repeated for both protocols with no GT transform. Pooled OOF poses can come from different fitted heads. Cross-track local predictions are anchored by the high-resolution volume. Treat cross-fold geometry as a diagnostic of the assembled scene.",
            coverage="Pixel and absolute log-depth quantiles use positive depth in both directions. Within 5 px counts all held matches in the denominator. Coverage is the fraction of 210 cameras with such matches. A subset includes any match touching it, so subsets overlap. covered_subset_cameras is restricted to the subset.",
            comparison="Paired gains are uncorrected minus corrected error. Positive gains are better. Frame win/loss tolerances are 0.0001 mm and 0.000001 degrees. Error bins inherit Step14E-2 thresholds and include lower bounds.",
            gates="Gate correlations are descriptive across non-anchor frames of each subset. Exclude the forced first frame. Gate means, quantiles, Spearman rho with initial error, error gain, and physical update are reported separately by axis. Gate type 0 means no trained gate and all its statistics are nominal. Types 1, 2, 3 mean shared, separate, and separate with visual reliability. High gates should rank severe errors higher if they detect risk. AUROC uses average ranks and the top historical bins (500 mm or 20 degrees) after inference only. No threshold selection. Saturation uses <=0.01 or >=0.99, constant uses range <1e-6. Empty correlation means insufficient variation.",
            motion="Each RPE pair stays within one real trajectory. Subset RPE requires both frames inside. Incoming reversals count steps >90 degrees from the GT displacement, indexed by the destination. Internal turns use consecutive predicted motions. Speed flags use a displacement ratio outside [0.5,2] as a descriptive diagnostic. Frame-local errors reference each trajectory start. Shape uses local vectors divided by per-path RMS radius. The old box flag tests a required rotation-vector component above 20 degrees and does not indicate the new cap.",
            radius="Project each track's 45-dimensional change vector onto the uncorrected first-relative path. Sum energies before forming radial and nonradial fractions. Ratio denotes the median per-track RMS radius multiplier. Scene scale uses camera centres about their global centroid. Fractions at zero change and directions of zero vectors are undefined.",
        ),
    )
    print(
        len(seen),
        "sealed pose states,",
        nsum,
        "protocol rows,",
        len(rows["frames"]),
        "frame rows",
        flush=True,
    )


if __name__ == "__main__":
    main()
