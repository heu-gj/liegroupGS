"""Consume a *sealed* prediction registry, once the caller has verified its lock.

Only the test baseline is aligned here. Its single offline map, its inputs
and all scores are recorded. Retries must use this same map. No training,
inference, checkpoint ranking, label conversion or per-path fit is done.
"""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from step14e1.sim3 import Similarity, fit
from step14e2c.pairs import band, counts, differences, empirical, pct
from .common import R, read, write, SETS as SIZES, STEPS, sha
from .eval_pose import LAGS, EPS, N, rms, score, validate

METHODS = ("R0", "R1", "R2", "R3", "R4")
CONTRASTS = {
    "structure": [("R2", "R1"), ("R4", "R3")],
    "data": [("R4", "R2"), ("R3", "R1")],
    "baseline": [(m, "R0") for m in METHODS[1:]],
}
SEED = 401
DRAWS = 10000


def fingerprint(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype="<f8").tobytes()).hexdigest()


def check_registry(registry, gt):
    expected = {("R0", 0)} | {(m, k) for m in METHODS[1:] for k in STEPS}
    assert set(registry) == set(gt) == set(SIZES)
    ids = {}
    for dataset, n in SIZES.items():
        block = registry[dataset]
        assert set(block) == expected
        assert gt[dataset].shape == (n * N, 4, 4)
        validate(gt[dataset])
        base = block["R0", 0]
        for (_, step), p in block.items():
            assert p.shape == gt[dataset].shape
            validate(p)
            np.testing.assert_allclose(p[::N], base[::N], rtol=0, atol=1e-7)
            if step == 0:
                np.testing.assert_allclose(p, base, rtol=0, atol=1e-7)
        ids[dataset] = dict(
            gt=fingerprint(gt[dataset]),
            prediction={f"{m}_{k}": fingerprint(block[m, k]) for m, k in sorted(block)},
        )
    return ids


def transforms(registry, gt, inputs):
    path = R / "pose_alignment.json"
    train = read(R / "data.json")["maps"]
    fixed = {k: train[k] for k in ("A", "B", "Dev")}
    if path.exists():
        old = read(path)
        assert (
            old["inputs"] == inputs
        ), "Inconsistent registry. Never refit the test map."
        assert all(old["maps"][k] == fixed[k] for k in fixed)
        fixed = old["maps"]
    else:
        base = registry["C"]["R0", 0]
        fixed["C"] = fit(base[:, :3, 3], gt["C"][:, :3, 3]).as_dict()
        write(
            path,
            dict(
                inputs=inputs,
                maps=fixed,
                protocol="Reuse the A, B and Dev maps. Fit C once from R0 centres to all C reference centres after the predictions are sealed. Apply unchanged to every method and step.",
                fingerprint="SHA256 of C-contiguous little-endian float64 camera arrays [n,4,4].",
            ),
        )
    return {
        k: Similarity(v["scale"], np.array(v["rotation"]), np.array(v["translation"]))
        for k, v in fixed.items()
    }


def generalization(summary):
    """A and B have equal path and frame counts. Pool their squared errors."""
    index = {(s["method"], s["step"], s["dataset"]): s for s in summary}
    rows = []
    for method in METHODS:
        expanded = method in ("R3", "R4")
        for step in STEPS:
            blocks = {d: index[method, step, d] for d in SIZES}
            row = dict(
                method=method,
                step=step,
                train_domain="A+B" if expanded else "A",
                training=method != "R0",
                train_paths=28 if expanded else 14,
            )
            for key, v in [
                ("t_mm", "mm"),
                ("r_deg", "deg"),
                ("local_mm", "local_mm"),
                ("local_deg", "local_deg"),
                ("shape", "shape"),
            ]:
                a, b, dev, test = (blocks[d][key] for d in SIZES)
                if key == "shape":
                    # A purely rotational reference can have exactly zero radius.
                    valid = [k for k in ("A", "B") if blocks[k]["shape_frames"]]
                    count = sum(blocks[k]["shape_frames"] for k in valid)
                    ss = sum(
                        blocks[k][key] ** 2 * blocks[k]["shape_frames"] for k in valid
                    )
                    ab = np.sqrt(ss / count) if count else np.nan
                else:
                    ab = rms([a, b])
                train = ab if expanded else a
                row.update(
                    {
                        "train_" + v: train,
                        "a_" + v: a,
                        "b_" + v: b,
                        "train_ab_" + v: ab,
                        "dev_" + v: dev,
                        "test_" + v: test,
                        "gap_" + v: test - train,
                        "dev_gap_" + v: dev - train,
                    }
                )
            rows.append(row)
    return rows


def resamples(n):
    """Use the same sampled path multiplicities for each method in one domain."""
    rng = np.random.default_rng(SEED)
    draws = rng.integers(n, size=(DRAWS, n))
    weights = np.zeros((DRAWS, n))
    np.add.at(weights, (np.arange(DRAWS)[:, None], draws), 1)
    assert (weights.sum(1) == n).all()
    return weights / n


def paired(dataset, arms):
    n = SIZES[dataset]
    w = resamples(n)
    delete = (1 - np.eye(n)) / (n - 1)
    fields = ["t_mm", "r_deg"] + [f"rpe{k}_{v}" for k in LAGS for v in ("mm", "deg")]
    rmse = {}
    rows = {k: [] for k in ("summary", "trajectory", "sensitivity", "rpe")}
    for m, (summary, tracks, frames) in arms.items():
        assert len(tracks) == n and len(frames["t_mm"]) == N * n
        assert all(r[f"rpe{k}_pairs"] == N - k for r in tracks for k in LAGS)
        values = np.array([[r[key] for key in fields] for r in tracks])
        names = np.array([r["trajectory"] for r in tracks])
        np.testing.assert_array_equal(np.repeat(names, N), frames["trajectory"])
        frame_err = np.column_stack((frames["t_mm"], frames["r_deg"]))
        np.testing.assert_allclose(
            values[:, :2],
            np.sqrt(np.mean(frame_err.reshape(n, N, 2) ** 2, axis=1)),
            atol=1e-8,
        )

        def pooled(weights):
            return np.sqrt(weights @ (values**2)).reshape(len(weights), -1, 2)

        full = pooled(np.ones((1, n)) / n)[0]
        np.testing.assert_allclose(
            full.reshape(-1), [summary[k] for k in fields], atol=1e-8
        )
        rmse[m] = (
            values.reshape(n, -1, 2),
            full,
            pooled(w),
            pooled(delete),
            frame_err,
            names,
        )
    for family, pairs in CONTRASTS.items():
        for a, b in pairs:
            meta = dict(
                dataset=dataset, step=1000, candidate=a, reference=b, family=family
            )
            av, af, ab, ad, ae, tracks = rmse[a]
            bv, bf, bb, bd, be, names = rmse[b]
            np.testing.assert_array_equal(tracks, names)
            ci = np.percentile(ab - bb, [2.5, 97.5], axis=0)
            rel = np.percentile(pct(ab, bb), [2.5, 97.5], axis=0)
            for j, k in enumerate((0, *LAGS)):
                row = dict(
                    **meta,
                    **differences(af[j], bf[j]),
                    **empirical(av[:, j], bv[:, j], tracks),
                    **band(ci[:, j], rel[:, j]),
                )
                if k:
                    rows["rpe"].append(dict(**row, k=k, pairs=n * (N - k)))
                else:
                    row.update(counts(ae, be, "frames_"))
                    for axis, v in enumerate("tr"):
                        change = ad[:, 0, axis] - bd[:, 0, axis]
                        row[v + "_delete_min"] = change.min()
                        row[v + "_delete_max"] = change.max()
                        row[v + "_delete_wins"] = int((change < -EPS[v]).sum())
                        row[v + "_delete_losses"] = int((change > EPS[v]).sum())
                    for field in (
                        "local_mm",
                        "local_deg",
                        "shape",
                        "direction_deg",
                        "ratio",
                        "oracle_mm",
                        "t_opposite_rate",
                        "r_opposite_rate",
                        "t_forward_rate",
                        "r_forward_rate",
                    ):
                        row["delta_" + field] = arms[a][0][field] - arms[b][0][field]
                    rows["summary"].append(row)
            for i, t in enumerate(tracks):
                part = slice(i * N, (i + 1) * N)
                rows["trajectory"].append(
                    dict(
                        **meta,
                        trajectory=t,
                        **differences(av[i, 0], bv[i, 0]),
                        **counts(ae[part], be[part], "frames_"),
                    )
                )
                rows["sensitivity"].append(
                    dict(
                        **meta,
                        omitted=t,
                        retained_paths=n - 1,
                        **differences(ad[i, 0], bd[i, 0]),
                    )
                )
    return rows


def evaluate(registry, gt):
    """Main post-seal entry. Registry keys are dataset and (method, step)."""
    if not __debug__:
        raise RuntimeError("Do not disable evaluation assertions")
    frame_path = R / "frame_manifest.csv"
    assert sha(frame_path) == read(R / "sources.json")["frames"]
    manifest = pd.read_csv(frame_path)
    assert len(manifest) == sum(SIZES.values()) * N and manifest.frame.is_unique
    inputs = check_registry(registry, gt)
    maps = transforms(registry, gt, inputs)
    tables = {
        k: []
        for k in (
            "pose_summary",
            "pose_trajectory",
            "pose_bins",
            "pose_rpe",
            "paired_summary",
            "paired_trajectory",
            "paired_sensitivity",
            "paired_rpe",
        )
    }
    frames = []
    for d, n in SIZES.items():
        g = np.asarray(gt[d], dtype=float)
        base = maps[d].poses(registry[d]["R0", 0])
        source = manifest[manifest.dataset == d]
        assert len(source) == n * N
        np.testing.assert_array_equal(
            source.track, np.repeat([f"{d}{j:02d}" for j in range(n)], N)
        )
        np.testing.assert_array_equal(source.within, np.tile(np.arange(N), n))
        endpoint = {}
        for step in STEPS:
            for m in METHODS:
                # A single frozen R0 input serves as the static reference at all steps.
                p = base if m == "R0" else maps[d].poses(registry[d][m, step])
                meta = dict(dataset=d, method=m, step=step)
                overall, paths, samples, binned = score(meta, g, base, p)
                tables["pose_summary"].append(overall)
                tables["pose_trajectory"].extend(paths)
                samples["source_frame"] = source.frame.to_numpy()
                frames.append(pd.DataFrame(samples))
                tables["pose_bins"].extend(binned)
                for k in LAGS:
                    tables["pose_rpe"].append(
                        dict(
                            **meta,
                            k=k,
                            pairs=overall[f"rpe{k}_pairs"],
                            rpe_mm=overall[f"rpe{k}_mm"],
                            rpe_deg=overall[f"rpe{k}_deg"],
                            direction_deg=overall[f"direction{k}_deg"],
                            direction_pairs=overall[f"direction{k}_pairs"],
                        )
                    )
                if step == 1000:
                    endpoint[m] = overall, paths, samples
        for key, rows in paired(d, endpoint).items():
            tables["paired_" + key].extend(rows)
    tables["generalization"] = generalization(tables["pose_summary"])
    tables["pose_frames"] = pd.concat(frames, ignore_index=True)
    nrows = sum(SIZES.values()) * len(STEPS) * len(METHODS)
    assert (
        len(tables["pose_trajectory"]) == nrows
        and len(tables["pose_frames"]) == nrows * N
    )
    assert len(tables["paired_summary"]) == 8 * len(SIZES)
    files = {}
    for key, rows in tables.items():
        path = R / (key + ".csv")
        pd.DataFrame(rows).to_csv(path, index=False, lineterminator="\n")
        files[path.name] = dict(rows=len(rows), sha256=sha(path))
    audit = dict(
        files=files,
        alignment_sha256=sha(R / "pose_alignment.json"),
        frame_manifest_sha256=sha(frame_path),
        indexing="frame is a zero-based index within each dataset. source_frame is the globally unique original frame ID in frame_manifest.csv.",
        scripts={
            p.name: sha(p) for p in sorted(Path(__file__).parent.glob("eval*.py"))
        },
        explicit_units="OpenCV C2W. ATE and xyz centres in metres. All length errors and radii in mm. Rotations in degrees.",
        scoring="All 15 cameras enter RMSE and win counts. Corrections leave the first fixed. The 1000-step scores are primary. R0 is repeated only for presentation across checkpoints.",
        scope="A and B each contain 14 paths. R1/R2 fit A. R3/R4 fit A+B. R0 has no training. Its train columns are baseline references on A, train_ab gives the A+B reference. Gap = test minus training RMSE.",
        relative="local_ evaluates inv(T0) @ T on both prediction and GT after the same global alignment. No scale per track. Shape is trajectory-radius-normalized local centre RMSE. Ratio is the median per-path multiplier in RMS radius about each first centre.",
        motion="RPE uses within-path inv(Ti) @ Tj, centre-distance and SO(3) angle of the corresponding error. direction_deg averages nonzero-both motion angles for k=1 in their initial camera coordinates. Each lag records valid direction counts.",
        direction="Non-anchor cameras only. Compare actual centre changes with GT minus original VGGT. Rotation vectors use Log(R0^T R) at the same frame. The _rate columns use all active cameras. _valid_rate uses only directions defined on both sides. Near-zero vectors are counted separately and their cosines are blank. Forward = positive cosine, opposite = negative. Overshoot = forward yet worse error. Improved = actual error reduction.",
        tolerance=dict(translation_mm=EPS["t"], rotation_deg=EPS["r"]),
        oracle="Offline only. alpha = clip(dot(goal, displacement) / squared displacement, 0, 1). Set alpha=0 for zero displacement. oracle_mm is the resulting minimum centre error on this segment, aggregated by RMSE including fixed anchors.",
        bins="Half-open bins of initial global error. The last interval is open-ended. All frames included. Empty bins retained with blank statistics.",
        paired=dict(
            draws=DRAWS,
            seed=SEED,
            percentiles=[2.5, 97.5],
            protocol="Matched complete 15-frame paths sampled with replacement. Pool squared errors before the root. Conditional on the fixed R0 alignment, one scene and trained models. No fitting is repeated. Descriptive intervals. Delta = candidate minus reference. Gain = reference minus candidate.",
        ),
    )
    write(R / "pose_audit.json", audit)
    print("Offline evaluation checked", {k: v["rows"] for k, v in files.items()})
    return audit
