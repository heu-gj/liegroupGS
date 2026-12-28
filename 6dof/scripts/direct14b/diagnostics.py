"""Post hoc audits only, after every prediction has been sealed."""

import numpy as np
import pandas as pd
from .run import OUT, ARMS, save_csv, read, torch, data, reload_model, train, source
from .evaluate import frozen_arrays, SPLITS
from step14b.scoring import FIELDS


@torch.no_grad()
def main():
    arrays = frozen_arrays()
    _, _, d = data()
    pilot = read(OUT / "pilot_metrics.json")
    rows = []
    for a in ARMS:
        m = reload_model(pilot[a], d, "cuda")
        for s in SPLITS:
            xmap = source(s, a[0])
            x = train.tensor(xmap, "cuda")
            y, t = m(x)
            expected = np.stack([arrays[s + "_" + a][k] for k in sorted(xmap)])
            np.testing.assert_array_equal(y.cpu().numpy(), expected)
            rho = t[:, 1:, :3].cpu().numpy()
            phi = t[:, 1:, 3:].cpu().numpy()
            pos = (y[:, 1:, :3, 3] - x[:, 1:, :3, 3]).norm(dim=-1).cpu().numpy()
            rows.append(
                dict(
                    method=a,
                    split=s,
                    n=len(pos) * 14,
                    max_abs_component_m=np.abs(rho).max(),
                    above_H0_frames=(np.abs(rho).max(-1) > 0.200001).sum(),
                    near_H0_frames=(np.abs(rho).max(-1) >= 0.19).sum(),
                    position_update_rms_mm=np.mean(pos**2) ** 0.5 * 1000,
                    rotation_update_rms_deg=np.rad2deg(
                        np.mean((phi**2).sum(-1)) ** 0.5
                    ),
                )
            )
    save_csv(OUT / "twist_ranges.csv", rows)
    paths = pd.read_csv(OUT / "per_trajectory_metrics.csv").query("split=='VAL'")
    rows = []
    for a, g in paths.groupby("method"):
        for n in g.trajectory:
            v = g[g.trajectory != n]
            rows.append(
                dict(
                    method=a,
                    omitted=n,
                    **{k: np.mean(v[k] ** 2) ** 0.5 for k in FIELDS}
                )
            )
    save_csv(OUT / "leave_one_out.csv", rows)
    old = pd.read_csv(
        OUT.parents[0] / "step14AS_vggt_scale_deeplie_v1/pilot/val_pose_metrics.csv"
    )
    now = pd.read_csv(OUT / "val_pose_metrics.csv").set_index("method")
    for a, b in [("U0", "B0"), ("L0", "B0-L")]:
        r = old[(old.trajectory == "ALL") & (old.method == b)].iloc[0]
        for k in FIELDS:
            expected = r[k] if np.isfinite(r[k]) else r["native_as_m_" + k]
            np.testing.assert_allclose(expected, now.loc[a, k], atol=1e-6, rtol=0)


if __name__ == "__main__":
    main()
