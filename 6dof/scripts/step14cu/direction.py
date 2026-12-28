"""Post hoc only. Separate trajectory size and displacement direction after sealing.

Use only original, first-frame coordinates. No pose or scale is fitted.
Angles are for centre displacement vectors, distinct from SO(3) RPE.
"""

from .run import OUT, np, pd, b
from .evaluate import METHODS, SPLITS, frozen_arrays, labels


def main():
    arrays = frozen_arrays()
    detail = []
    for split in SPLITS:
        truth = labels(arrays, split)
        for a in METHODS:
            pairs = {}
            for n, g in truth.items():
                y = arrays[split + "_" + a][n][:, :3, 3]
                x = g[:, :3, 3]
                for k in b.HORIZONS:
                    u, v = x[k:] - x[:-k], y[k:] - y[:-k]
                    lu, lv = [np.linalg.norm(z, axis=-1) for z in [u, v]]
                    assert min(lu.min(), lv.min()) > 1e-10
                    angle = np.rad2deg(
                        np.arctan2(
                            np.linalg.norm(np.cross(u, v), axis=-1), (u * v).sum(-1)
                        )
                    )
                    pairs.setdefault(k, []).append((lu, lv, angle))
                    detail.append(
                        dict(
                            split=split,
                            method=a,
                            trajectory=n,
                            k=k,
                            pairs=len(u),
                            direction_rms_deg=np.mean(angle**2) ** 0.5,
                            direction_median_deg=np.median(angle),
                            sum_length_ratio=lv.sum() / lu.sum(),
                            rms_center_size_ratio=np.linalg.norm(y) / np.linalg.norm(x),
                        )
                    )
            for k, rows in pairs.items():
                lu, lv, ang = [np.concatenate(t) for t in zip(*rows)]
                detail.append(
                    dict(
                        split=split,
                        method=a,
                        trajectory="ALL",
                        k=k,
                        pairs=len(lu),
                        direction_rms_deg=np.mean(ang**2) ** 0.5,
                        direction_median_deg=np.median(ang),
                        sum_length_ratio=lv.sum() / lu.sum(),
                        rms_center_size_ratio=np.linalg.norm(
                            [t[:, :3, 3] for t in arrays[split + "_" + a].values()]
                        )
                        / np.linalg.norm([t[:, :3, 3] for t in truth.values()]),
                    )
                )
    pd.DataFrame(detail).to_csv(OUT / "motion_direction.csv", index=False)


if __name__ == "__main__":
    main()
