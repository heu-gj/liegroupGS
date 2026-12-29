"""Post hoc matched TRAIN diagnostics on frozen initializations, no GT or model fitting.

Compare the exact same source-point / target-camera index pairs for all groups.
An in-bounds depth sample does not guarantee absence of occlusion.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

from step14e2d2.cloud import _observe
from step14e2d2.run import D1, E1, checked
from .tables import G, R, W, GROUPS, read


def measure():
    assert read(G / "sealed.json")["preflight"]
    pre = read(G / "preflight.json")
    src = read(D1 / "sources.json")["sources"]["A"]["poses"]
    path = Path(os.getenv("E5A_DIR", str(Path(src["path"]).parent))) / "E5a.npz"
    with np.load(
        checked(path, read(E1 / "E5a_init.json")["scene_sha"]), allow_pickle=False
    ) as scene:
        k, rgb, depth = (scene[key] for key in ("K", "rgb", "depth"))
    with np.load(checked(W / "clouds.npz", pre["clouds"]), allow_pickle=False) as cloud:
        i = cloud["i"]
        source = cloud["rgb"].astype(float)
        xyz = {g: cloud[g] for g in GROUPS}
    all_values = []
    for g in GROUPS:
        info = read(checked(G / f"{g}_init.json", pre["init_records"][g]))
        with np.load(
            checked(W / f"{g}.npz", info["scene_sha"]), allow_pickle=False
        ) as bank:
            cam = bank["c2w"]
        vals = []
        for lag in (-6, -5, -4, 4, 5, 6):
            ok, j, v, u, z, pred = _observe(cam, k, depth, i, xyz[g], lag)
            x, y = u.astype(int), v.astype(int)
            a, b = u - x, v - y
            cols = np.stack(
                [
                    rgb[j, y, x],
                    rgb[j, y, x + 1],
                    rgb[j, y + 1, x],
                    rgb[j, y + 1, x + 1],
                ],
                axis=1,
            )
            weights = np.column_stack(
                [(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b]
            )
            obs = np.einsum("nk,nkc->nc", weights, cols)
            dz = np.abs(np.log(z / np.maximum(pred, 1e-9)))
            dc = np.abs(obs - source).mean(axis=1) / 255.0
            vals.append(np.where(ok[:, None], np.column_stack([dz, dc]), np.nan))
        all_values.append(np.concatenate(vals))
    scores = np.stack(all_values)
    valid = np.isfinite(scores).all(axis=2)
    for a, b in [(2, 3), (0, 4)]:
        both = valid[a] & valid[b]
        ref = read(G / f"G{b}_init.json")["held_offsets"]
        assert int(both.sum()) == ref["common"]
        np.testing.assert_allclose(
            np.median(scores[[a, b]][:, both, 0], axis=1),
            ref["median_abs_log_z_before_after"],
            atol=1e-10,
        )
    common = valid.all(axis=0)
    track = np.tile(i // 15, 6)
    names = sorted(
        read(
            R.parent
            / "step9_preflight_replica_recovery_v1/train_val_split_manifest.json"
        )["scenes"]["office_2"]["split"]["train"]
    )
    rows = []
    for j, t in enumerate(["all"] + names):
        mask = common if j == 0 else common & (track == j - 1)
        for g, d in zip(GROUPS, scores):
            row = dict(group=g, trajectory=t, common=int(mask.sum()))
            for m, v in zip(["abs_log_depth", "rgb_l1"], d[mask].T):
                row.update(
                    {
                        m + "_median": np.median(v),
                        m + "_mean": np.mean(v),
                        m + "_p90": np.percentile(v, 90),
                    }
                )
            rows.append(row)
    result = pd.DataFrame(rows)
    print(result.head().to_string(index=False))
    result.to_csv(R / "matched_consistency.csv", index=False)


if __name__ == "__main__":
    measure()
