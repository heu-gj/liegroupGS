"""Offline diagnostic in the same first-camera coordinate system used to train. No fitting."""

import numpy as np
from .common import table
from .eval_pose import changes, direction_counts, relative, rms


def analyze(registry, gt, maps):
    rows = []
    detail = []
    for split, arms in registry.items():
        base = relative(maps[split].poses(arms["R0", 0]).reshape(-1, 15, 4, 4)).reshape(
            -1, 4, 4
        )
        g = relative(gt[split].reshape(-1, 15, 4, 4)).reshape(-1, 4, 4)
        active = np.arange(len(g)) % 15 != 0
        for m in ["R0", "R1", "R2", "R3", "R4"]:
            p = relative(
                maps[split]
                .poses(arms[m, 0 if m == "R0" else 1000])
                .reshape(-1, 15, 4, 4)
            ).reshape(-1, 4, 4)
            change = changes(g, base, p)
            rows.append(
                dict(
                    dataset=split,
                    method=m,
                    n_active=int(active.sum()),
                    local_mm=rms(change["t_mm"]),
                    local_deg=rms(change["r_deg"]),
                    oracle_mm=rms(change["oracle_mm"]),
                    **direction_counts("t", change, active),
                    **direction_counts("r", change, active),
                )
            )
            for i in np.flatnonzero(active):
                detail.append(
                    dict(
                        dataset=split,
                        method=m,
                        track=f"{split}{i//15:02d}",
                        within=i % 15,
                        **{k: v[i] for k, v in change.items() if np.ndim(v) == 1},
                    )
                )
    table("local_direction.csv", rows)
    table("local_frames.csv", detail)
