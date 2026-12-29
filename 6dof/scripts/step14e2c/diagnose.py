"""Post-seal only. Compare update direction with the *training* target coordinate convention."""

import torch
import pandas as pd
from src.cameras.se3 import se3_log, inverse
from .common import *
from .data import relative


def main():
    seal = read(R / "prediction_seal.json")
    assert sha(W / "predictions.npz") == seal["sha256"] and seal[
        "training_data"
    ] == sha(R / "data.json")
    assert sha(W / "data.npz") == read(R / "data.json")["file"]["sha256"]
    with np.load(W / "data.npz") as data:
        gt = relative(data["gt"].reshape(14, 15, 4, 4))
        x = relative(data["pose"][0].reshape(14, 15, 4, 4))
        names = data["tracks"].reshape(-1).astype(str)
        ids = data["ids"].reshape(-1)
    s = np.asarray(
        [r["mapping"]["scale"] for r in read(R / "folds.json") if r["phase"] == "oof"]
    )
    assert s.shape == (14,)
    gt[:, :, :3, 3] /= s[:, None, None]

    def log(y):
        return (
            se3_log(inverse(torch.tensor(x)) @ torch.tensor(y)).reshape(-1, 6).numpy()
        )

    target = log(gt)

    def mag(a):
        return np.linalg.norm(a, axis=-1)

    def cos(a, b):
        n = mag(a) * mag(b)
        return np.divide(
            (a * b).sum(-1), n, out=np.full_like(n, np.nan), where=n > 1e-12
        )

    rho = mag(target[:, :3])
    phi = np.rad2deg(mag(target[:, 3:]))
    training = (
        pd.read_csv(R / "targets.csv")
        .query('phase=="oof" and domain=="high"')
        .groupby("fold")
    )
    limits = (
        training[["rho_norm", "phi_deg"]]
        .max()
        .sort_index()
        .to_numpy()
        .repeat(15, axis=0)
    )
    base = 1000 * np.repeat(s, 15)[:, None]
    goal = (gt[..., :3, 3] - x[..., :3, 3]).reshape(-1, 3) * base
    rows = []
    with np.load(W / "predictions.npz") as bank:
        for m in ["A3", "A4", "U1", "F1", "F2", "F3", "M1", "M2", "M3"]:
            phase = "mix" if m.startswith("M") else "oof"
            y = relative(bank[f"{phase}_{m}_1000_high__pose"].reshape(14, 15, 4, 4))
            d = (y[..., :3, 3] - x[..., :3, 3]).reshape(-1, 3) * base
            change = log(y)
            dot = (d * goal).sum(-1)
            gain = 2 * dot - mag(d) ** 2
            np.testing.assert_allclose(
                gain, mag(goal) ** 2 - mag(goal - d) ** 2, atol=1e-7
            )
            q = dict(
                method=np.repeat(m, 210),
                frame=ids,
                trajectory=names,
                fold=np.arange(210) // 15,
                rho_target=rho,
                phi_target_deg=phi,
                train_max_rho=limits[:, 0],
                train_max_phi_deg=limits[:, 1],
                rho_update=mag(change[:, :3]),
                phi_update_deg=np.rad2deg(mag(change[:, 3:])),
                initial_mm=mag(goal),
                final_mm=mag(goal - d),
                step_mm=mag(d),
                position_cos=cos(d, goal),
                rho_cos=cos(change[:, :3], target[:, :3]),
                phi_cos=cos(change[:, 3:], target[:, 3:]),
                twice_dot_mm2=2 * dot,
                cost_mm2=mag(d) ** 2,
                gain_mm2=gain,
            )
            rows.append(pd.DataFrame(q))
    d = pd.concat(rows, ignore_index=True)
    d.to_csv(R / "local_direction.csv", index=False, lineterminator="\n")
    agg = []
    for m, frames in d.groupby("method"):
        active = frames[frames.frame.isin(ids[np.arange(210) % 15 != 0])]
        tail = active.frame.between(232, 239)
        for name, f in [
            ("active196", active),
            ("tail8", active[tail]),
            ("other188", active[~tail]),
        ]:
            agg.append(
                dict(
                    method=m,
                    subset=name,
                    n=len(f),
                    opposite=int((f.position_cos < 0).sum()),
                    forward_overshoot=int(
                        ((f.position_cos > 0) & (f.gain_mm2 < 0)).sum()
                    ),
                    better=int((f.gain_mm2 > 0).sum()),
                    beyond_train_rho=int((f.rho_target > f.train_max_rho).sum()),
                    beyond_train_phi=int(
                        (f.phi_target_deg > f.train_max_phi_deg).sum()
                    ),
                    beyond_fixed_rho=int((f.rho_target > 0.8).sum()),
                    mean_cos=f.position_cos.mean(),
                    mean_twice_dot=f.twice_dot_mm2.mean(),
                    mean_cost=f.cost_mm2.mean(),
                    mean_gain=f.gain_mm2.mean(),
                )
            )
    table("local_direction_summary.csv", agg)


if __name__ == "__main__":
    main()
