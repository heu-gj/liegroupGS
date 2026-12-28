"""Step14C. Hash every model output before the first scoring label is accessed."""

from itertools import combinations
from pathlib import Path
import time
import sys
import numpy as np
import pandas as pd
import torch
from step14b.scoring import _scores, _position_decomposition, _pooled, FIELDS, TOL
from step14a.metrics import relative, checked
from .fit import reload
from .run import (
    b,
    assets,
    OUT,
    OLD,
    W,
    H,
    source,
    DEV,
    MAIN,
    MASKS,
    ARMS,
    SCALE,
    read,
    write,
    sha,
    digest,
    train,
)

METHODS = ["R0", *ARMS]
SPLITS = ["TRAIN", "VAL"]
MANIFEST = OUT / "frozen_prediction_manifest.json"
T, R, S, MT, MR, MS = FIELDS
FULL = "R-D1-V0"
HIST = {"R0": "R0", "R-M1-V0": "R-M1", "R-D1-V0": "R-D1"}


@torch.inference_mode()
def time_one(m, x):
    """Median time for one trajectory over 5 blocks of 20 synchronized forwards."""
    for _ in range(10):
        m(x)
    costs = []
    for _ in range(5):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(20):
            m(x)
        torch.cuda.synchronize()
        costs.append((time.perf_counter() - start) * 50)
    return dict(inference_ms=np.median(costs), block_ms=costs)


@torch.no_grad()
def freeze():
    assert not MANIFEST.exists()
    pilot = read(OUT / "pilot_metrics.json")
    assert set(pilot) == set(ARMS) and all(
        v["steps"] == 1000 and v["passed"] for v in pilot.values()
    )
    d = b.data()[2]
    models = {k: reload(info, d) for k, info in pilot.items()}
    items = {}
    costs = {}
    checks = {}
    matches = {}
    factors = {}
    for s in SPLITS:
        raw = source(s)
        names = sorted(raw)
        x = train.tensor(raw, DEV)
        predictions = {"R0": raw}
        for a, m in models.items():
            assert not m.training and not any(p.requires_grad for p in m.parameters())
            y, delta = m(x)
            assert torch.equal(y[:, 0], x[:, 0])
            checks[s + "_" + a] = train.equivariance(m, x)
            assert checks[s + "_" + a]["passed"]
            if a == SCALE:
                # Apply the predicted positive float scalar to the original doubles.
                # Preserve the exact input rotations and first centre.
                scales = delta.flatten().cpu().tolist()
                assert len(scales) == len(raw) and min(scales) > 0
                factors[s] = dict(zip(names, scales))
                rows = {}
                for n, scale in zip(names, scales):
                    arr = raw[n].copy()
                    pos = arr[:, :3, 3]
                    pos[:] = pos[:1] + scale * (pos - pos[:1])
                    rows[n] = arr
                torch.testing.assert_close(train.tensor(rows, DEV), y)
                predictions[a] = rows
            else:
                predictions[a] = dict(zip(names, y.cpu().numpy()))
            if s == "VAL":
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
                costs[a] = time_one(m, x[:1])
                costs[a]["forward_extra_MB"] = (
                    torch.cuda.max_memory_allocated() - base
                ) / 1e6
            assert digest(m.state_dict()) == pilot[a]["state"]
        for a, paths in predictions.items():
            key = f"{s}_{a}"
            file = W / (key + ".npz")
            for n, p in paths.items():
                checked(p)
                np.testing.assert_allclose(p[0], np.eye(4), atol=1e-6)
            if a in HIST:
                ref = H / f"{s}_{HIST[a]}.npz"
                assert sha(ref) == read(OLD / "frozen.json")["files"][ref.name]
                with np.load(ref) as z:
                    matches[key] = float(
                        max(np.max(abs(z[n] - paths[n])) for n in names)
                    )
            if file.exists():
                with np.load(file) as z:
                    for n in names:
                        np.testing.assert_array_equal(z[n], paths[n])
            else:
                np.savez(file, **paths)
            items[file.name] = sha(file)
    write(
        MANIFEST,
        dict(
            directory=str(W),
            files=items,
            costs=costs,
            eq=checks,
            historical_max_abs=matches,
            residual_scale=factors,
            checkpoint_sha=sha(OUT / "checkpoint_manifest.json"),
            timing="Median of 5 x 20 single-sequence forwards after 10 warmups, synchronous block boundaries. Excludes VGGT and frozen scale estimation.",
        ),
    )
    print("Maximum absolute differences vs Step14B", matches)


def frozen_arrays():
    manifest = read(MANIFEST)
    assert manifest["checkpoint_sha"] == sha(OUT / "checkpoint_manifest.json")
    files = manifest["files"]
    assert set(files) == {f"{s}_{a}.npz" for s in SPLITS for a in METHODS}
    data = {}
    for filename, value in files.items():
        path = W / filename
        assert sha(path) == value
        with np.load(path) as z:
            data[path.stem] = {n: checked(z[n]) for n in z.files}
    return data


def labels(arrays, split):
    assert split in SPLITS
    frozen = frozen_arrays()
    assert set(frozen) == set(arrays)
    for k, rows in frozen.items():
        assert set(rows) == set(arrays[k])
        for n, x in rows.items():
            np.testing.assert_array_equal(x, arrays[k][n])
    entry, _ = assets.history(b.ROOT)
    gt = assets.labels(Path(entry["root"]), entry, split.lower())
    return {k: relative(v) for k, v in gt.items()}


def parameter_counts():
    cfg = read(OUT / "model_config.json")
    for a in ARMS:
        item = cfg[a]
        # Computational count includes masked multiplications. Connected count
        # excludes weights structurally disconnected by the fixed input mask.
        item["connected"] = item["active"]
        if a.endswith("MaskAll"):
            item["connected"] -= 208 * 64 + 6032 + 120
        if a.endswith("ResidualOnly"):
            item["connected"] -= 16 * 64
        if a.endswith("ZOnly"):
            item["connected"] -= 192 * 64
    return cfg


def audit_history():
    errors = {}
    for stem in [
        "train_pose_metrics",
        "val_pose_metrics",
        "per_trajectory_metrics",
        "multihorizon_rpe",
        "scale_decomposition",
    ]:
        d, old = [pd.read_csv(root / (stem + ".csv")) for root in [OUT, OLD]]
        cols = [k for k in ("split", "trajectory", "k") if k in old]
        for a, hist in HIST.items():
            left = d[d.method == a].sort_values(cols).reset_index(drop=True)
            right = old[old.method == hist].sort_values(cols).reset_index(drop=True)
            assert len(left) == len(right) > 0
            diffs = {}
            for k in right.columns:
                if k in ("method", "train_s", "inference_ms"):
                    continue
                if pd.api.types.is_numeric_dtype(right[k]):
                    diffs[k] = float((left[k] - right[k]).abs().max())
                else:
                    assert left[k].equals(right[k]), (k, a)
            errors[stem + "_" + a] = max(diffs.values())
    write(
        OUT / "history_replay.json",
        dict(
            max_abs=errors,
            exact_within_1e_9=max(errors.values()) < 1e-9,
            excluded="Wall times and method aliases. Compare all TRAIN/VAL pooled, per-path, horizon, decomposition and parameter fields.",
        ),
    )
    print("Worst archived metric difference", max(errors.values()))


def score():
    arrays = frozen_arrays()
    pilot = read(OUT / "pilot_metrics.json")
    meta = parameter_counts()
    timing = read(MANIFEST)["costs"]
    pathrows = []
    hrows = []
    decomp = []
    updates = []
    frame_updates = []
    pairs = []
    stability = []
    for s in SPLITS:
        truth = labels(arrays, s)
        names = sorted(truth)
        g = np.stack([truth[k] for k in names])

        def stack(a):
            paths = arrays[s + "_" + a]
            assert set(paths) == set(names)
            return np.stack([paths[n] for n in names])

        x = stack("R0")
        totals = []
        scores = {}
        for a in METHODS:
            y = stack(a)
            by, krows = _scores(names, g, y)
            scores[a] = by
            tag = dict(split=s, method=a, unit="estimated metric")
            stats = _pooled(by, names)
            for k in FIELDS:
                values = [by[n][k] for n in names]
                stats["median_" + k] = np.median(values)
                stats["worst_" + k] = max(values)
                stats["wins_vs_R0_" + k] = sum(
                    by[n][k] < scores["R0"][n][k] - TOL[k] for n in names
                )
            cfg = meta.get(a, {})
            totals.append(
                dict(
                    **tag,
                    **stats,
                    parameters=cfg.get("params", 0),
                    inference_parameters=cfg.get("active", 0),
                    connected_parameters=cfg.get("connected", 0),
                    train_s=pilot.get(a, {}).get("seconds", 0),
                    inference_ms=timing.get(a, {}).get("inference_ms", 0),
                    train_peak_MB=pilot.get(a, {}).get("peak_MB", 0),
                    forward_extra_MB=timing.get(a, {}).get("forward_extra_MB", 0),
                )
            )
            pathrows.extend(dict(**tag, trajectory=n, **by[n]) for n in names)
            hrows.extend(
                dict(**tag, trajectory=n, k=k, **v) for (n, k), v in krows.items()
            )
            # Uniform nonnegative scale with fixed origin, post hoc only.
            dec = _position_decomposition(g, y, names)
            if a == "R0":
                base = dec
            for n, row in dec.items():
                original = base[n]
                total = original[T] ** 2 - row[T] ** 2
                rem = original["removable_rms_mm"] ** 2 - row["removable_rms_mm"] ** 2
                res = original["residual_rms_mm"] ** 2 - row["residual_rms_mm"] ** 2
                np.testing.assert_allclose(total, rem + res, atol=1e-6)
                decomp.append(
                    dict(
                        **tag,
                        trajectory=n,
                        **row,
                        **{f: by[n][f] for f in FIELDS[1:]},
                        gain_mse=total,
                        scale_gain_mse=rem,
                        residual_gain_mse=res,
                        scale_share_pct=(
                            100 * rem / total if abs(total) > 1e-7 else None
                        ),
                    )
                )
            from step14a.metrics import errors

            t, r = errors(x[:, 1:], y[:, 1:])
            t *= 1000
            for i, n in enumerate(names):
                for j in range(14):
                    frame_updates.append(
                        dict(
                            **tag,
                            trajectory=n,
                            frame=j + 1,
                            position_mm=t[i, j],
                            angle_deg=r[i, j],
                        )
                    )
            for label, v in [("position_mm", t), ("angle_deg", r)]:
                updates.append(
                    dict(
                        **tag,
                        quantity=label,
                        rms=np.mean(v * v) ** 0.5,
                        mean=v.mean(),
                        std=v.std(),
                        **{
                            f"p{k}": np.percentile(v, k)
                            for k in [0, 25, 50, 75, 90, 95, 100]
                        },
                    )
                )
        pd.DataFrame(totals).to_csv(OUT / f"{s.lower()}_pose_metrics.csv", index=False)
        for group, a, ref in comparisons():
            by, baseline = scores[a], scores[ref]
            for field in FIELDS:
                d = np.array([baseline[n][field] - by[n][field] for n in names])
                gain = baseline["ALL"][field] - by["ALL"][field]
                obs = dict(
                    split=s, group=group, candidate=a, reference=ref, metric=field
                )

                def improves(key):
                    return baseline["ALL"][key] - by["ALL"][key] > TOL[key]

                pairs.append(
                    dict(
                        **obs,
                        gain=gain,
                        percent=100 * gain / baseline["ALL"][field],
                        improved=(d > TOL[field]).sum(),
                        worse=(d < -TOL[field]).sum(),
                        tied=(abs(d) <= TOL[field]).sum(),
                        both=improves(T) and improves(R),
                        shape=improves(S),
                        both_paths=sum(
                            all(baseline[n][f] - by[n][f] > TOL[f] for f in (T, R))
                            for n in names
                        ),
                        **{n: val for n, val in zip(names, d)},
                    )
                )
                if s == "VAL":
                    for omit in names:
                        # All paths have equal frame and valid-pair counts per span.
                        res, old = [
                            np.mean([z[n][field] ** 2 for n in names if n != omit])
                            ** 0.5
                            for z in [by, baseline]
                        ]
                        stability.append(
                            dict(
                                **obs,
                                omitted=omit,
                                candidate_rmse=res,
                                reference_rmse=old,
                                gain=old - res,
                                percent=100 * (old - res) / old,
                                improves=old - res > TOL[field],
                            )
                        )
    for key, rows in dict(
        per_trajectory_metrics=pathrows,
        multihorizon_rpe=hrows,
        scale_decomposition=decomp,
        correction_distribution=updates,
        frame_updates=frame_updates,
        paired_comparison=pairs,
        trajectory_stability=stability,
    ).items():
        pd.DataFrame(rows).to_csv(OUT / (key + ".csv"), index=False)
    table = pd.DataFrame(pairs)
    for group, subset in table.groupby("group"):
        subset.to_csv(OUT / (group + "_ablation.csv"), index=False)
    audit_history()


def comparisons():
    for a in ARMS:
        yield "vs_input", a, "R0"
    for v in range(6):
        g, m, d = [f"R-{a}1-V{v}" for a in "GMD"]
        yield "latent", m, g
        yield "latent", d, g
        yield "lie_structure", d, m
        for a in [g, m, d]:
            yield "scale_only", a, SCALE
    yield "scale_only", SCALE, "R0"
    masks = ["R-D1-" + k for k in MASKS] + [FULL]
    for ref, a in combinations(masks, 2):
        yield "feature_mask", a, ref
    for k in "GMD":
        names = [f"R-{k}1-V{v}" for v in range(6)]
        for i in range(3):
            yield "gradient_balance", names[i + 3], names[i]
        for i in [0, 3]:
            for ref, a in combinations(names[i : i + 3], 2):
                yield "correction_regularization", a, ref
        for a in names[1:]:
            yield "vs_v0", a, names[0]


if __name__ == "__main__":
    {"freeze": freeze, "score": score}[sys.argv[1]]()
