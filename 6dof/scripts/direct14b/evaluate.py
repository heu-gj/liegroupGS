"""Freeze all predictions before obtaining validation labels. No alignment in scores."""

from .run import (
    OUT,
    WORK,
    DEV,
    STRESS,
    data,
    source,
    read,
    write,
    sha,
    train,
    reload_model,
    ARMS,
    checked,
    relative,
    assets,
    save_csv,
    Path,
    np,
    torch,
    time,
    OLD,
)
from step14b.scoring import _scores, _position_decomposition, _pooled, FIELDS, TOL, RPE
import pandas as pd
from itertools import combinations

BASE = ["U0", "R0", "L0"]
TEST_ARMS = ["U-G1", "U-M1", "U-D1", "U-D6"]
SPLITS = ["TRAIN", "VAL"]


def benchmark(m, x):
    # Warm up CUDA and measure synchronized amortized time for 15 frames.
    for _ in range(5):
        m(x)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(50):
        m(x)
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - start) / (50 * len(x))


@torch.no_grad()
def freeze():
    _, _, d1 = data()
    pilot = read(OUT / "pilot_metrics.json")
    assert set(pilot) == set(ARMS)
    models = {a: reload_model(pilot[a], d1, DEV) for a in ARMS}
    files = {}
    audit = {}

    def store(key, rows):
        f = WORK / (key + ".npz")
        assert not f.exists()
        for p in rows.values():
            checked(p)
            np.testing.assert_allclose(p[0], np.eye(4), atol=1e-6)
        np.savez(f, **rows)
        files[f.name] = sha(f)

    for s in SPLITS:
        for b in BASE:
            rows = source(s, b[0])
            store(s + "_" + b, rows)
            arms = {a: m for a, m in models.items() if a[0] == b[0]}
            pred, eq = train.predict(arms, rows, DEV)
            audit[s + b] = eq
            for a in arms:
                store(s + "_" + a, pred[a])
    timing = {}
    for a, m in models.items():
        x = train.tensor(source("VAL", a[0]), DEV)
        timing[a] = benchmark(m, x)
        if a not in TEST_ARMS:
            continue
        for scale in STRESS:
            z = x.clone()
            z[..., :3, 3] *= scale
            pred = m(z)[0].cpu().numpy()
            store(f"stress_{a}_{scale}", dict(zip(sorted(source("VAL", "U")), pred)))
    write(OUT / "frozen.json", dict(files=files, timing_ms=timing, equivariance=audit))


def frozen_arrays():
    files = read(OUT / "frozen.json")["files"]
    expected = [s + "_" + a for s in SPLITS for a in BASE + ARMS] + [
        f"stress_{a}_{k}" for a in TEST_ARMS for k in STRESS
    ]
    assert {a + ".npz" for a in expected} == set(files)
    arrays = {}
    for key in expected:
        f = WORK / (key + ".npz")
        assert sha(f) == files[f.name]
        with np.load(f) as z:
            arrays[key] = {n: checked(z[n]) for n in z.files}
    return arrays


def score():
    arrays = frozen_arrays()
    entry, g, _ = data()
    val = assets.labels(Path(entry["root"]), entry, "val")
    cfg = read(OUT / "model_config.json")
    pilot = read(OUT / "pilot_metrics.json")
    timing = read(OUT / "frozen.json")["timing_ms"]
    tables = {
        k: []
        for k in [
            "per_trajectory_metrics",
            "multihorizon_rpe",
            "scale_decomposition",
            "paired_comparison",
            "scale_robustness",
        ]
    }
    for s, labels in zip(SPLITS, [g, val]):
        names = sorted(labels)
        gt = np.stack([relative(labels[k]) for k in names])

        def stack(key):
            p = arrays[key]
            assert set(p) == set(names)
            return np.stack([p[n] for n in names])

        totals = []
        all_scores = {}
        for a in BASE + ARMS:
            p = stack(s + "_" + a)
            by, krows = _scores(names, gt, p)
            all_scores[a] = by
            meta = dict(
                split=s,
                method=a,
                unit="native assumed 1m" if a == "U0" else "estimated metric",
            )
            stats = _pooled(by, names)
            for field in FIELDS:
                v = [by[n][field] for n in names]
                stats["median_" + field] = np.median(v)
                stats["worst_" + field] = max(v)
            totals.append(
                dict(
                    **meta,
                    **stats,
                    parameters=cfg.get(a, {}).get("parameters", 0),
                    train_s=pilot.get(a, {}).get("train_seconds", 0),
                    inference_ms=timing.get(a, 0),
                )
            )
            for n in names:
                tables["per_trajectory_metrics"].append(
                    dict(**meta, trajectory=n, **by[n])
                )
            for (n, k), v in krows.items():
                tables["multihorizon_rpe"].append(dict(**meta, trajectory=n, k=k, **v))
            for n, v in _position_decomposition(gt, p, names).items():
                tables["scale_decomposition"].append(dict(**meta, trajectory=n, **v))
        save_csv(OUT / f"{s.lower()}_pose_metrics.csv", totals)
        # Cross-check accumulated errors against published baselines.
        old = read(OLD / "per_frame_radius_replay.json")["direct_rmse_mm"][s]
        for a, k in [("U0", "B0"), ("R0", "B0-R"), ("L0", "B0-L")]:
            for n in names:
                prev = (
                    old[n][k]
                    if a != "L0"
                    else (
                        read(OLD / "train_scale_gate.json")["learned"]["per_path_mm"][n]
                        if s == "TRAIN"
                        else None
                    )
                )
                if prev is not None:
                    np.testing.assert_allclose(
                        all_scores[a][n][FIELDS[0]], prev, rtol=0, atol=1e-5
                    )
        pairs = [(a, a[0] + "0") for a in ARMS]
        for prefix in "URL":
            pairs.extend(
                (prefix + "-" + a, prefix + "-" + b)
                for a, b in [("D1", "M1"), ("D6", "M6"), ("D6", "D1"), ("M6", "M1")]
            )
        pairs.extend(
            ("U-" + a, "U-" + b)
            for a, b in [
                ("M1", "G1"),
                ("D1", "G1"),
                ("M6", "G6"),
                ("D6", "G6"),
                ("G6", "G1"),
                ("D1", "D1-H0"),
                ("M1", "M1-H0"),
            ]
        )
        for key in ["0", "-D1", "-M1", "-M6", "-D6"]:
            pairs.extend(
                (a + key, b + key) for a, b in [("R", "U"), ("L", "U"), ("R", "L")]
            )
        for a, b in pairs:
            for field in FIELDS:
                u, v = all_scores[a], all_scores[b]
                d = {n: v[n][field] - u[n][field] for n in names}
                ref = v["ALL"][field]
                gain = ref - u["ALL"][field]
                tables["paired_comparison"].append(
                    dict(
                        split=s,
                        candidate=a,
                        reference=b,
                        metric=field,
                        gain=gain,
                        percent=100 * gain / ref if ref else None,
                        improved=sum(z > TOL[field] for z in d.values()),
                        worse=sum(z < -TOL[field] for z in d.values()),
                        by_path_gain=str(d),
                        by_path_percent=str(
                            {
                                n: 100 * z / v[n][field] if v[n][field] else None
                                for n, z in d.items()
                            }
                        ),
                    )
                )
    for a in TEST_ARMS:
        for scale in STRESS:
            p = stack(f"stress_{a}_{scale}")
            if scale == 1:
                np.testing.assert_array_equal(p, stack("VAL_" + a))
            by, _ = _scores(names, gt, p)
            for n, v in by.items():
                tables["scale_robustness"].append(
                    dict(method=a, multiplier=scale, trajectory=n, **v)
                )
    for key, rows in tables.items():
        save_csv(OUT / (key + ".csv"), rows)
    paired = pd.DataFrame(tables["paired_comparison"])
    paired[paired.reference.str.endswith("H0")].to_csv(
        OUT / "head_range_ablation.csv", index=False
    )
    write(
        OUT / "decision.json",
        dict(
            status="pilot_complete",
            trained=16,
            smoke=100,
            pilot=1000,
            scope="office_2/401 exploratory VAL",
            expand=False,
            start_3dgs=False,
        ),
    )


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "freeze":
        freeze()
    elif sys.argv[1] == "score":
        score()
