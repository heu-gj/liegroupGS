"""Read-only asset and training checks, including H0's per-component reach."""

from .run import (
    OUT,
    ROOT,
    WORK,
    OLD,
    ARMS,
    sha,
    assets,
    source,
    data,
    Path,
    read,
    write,
    np,
    save_csv,
    relative,
)
import pandas as pd


def inventory():
    entry, gt, _ = data()
    groups = assets.capture_paths(Path(entry["root"]), entry)
    inventory = {}
    for folder in [
        *sorted((ROOT / "scripts").glob("step14[ab]*")),
        OLD,
        ROOT / "results/step14B_matched_pose_correction_v1/review",
    ]:
        for file in sorted(folder.rglob("*")):
            if file.is_file() and file.suffix in [".py", ".sh", ".json", ".md", ".csv"]:
                inventory[str(file.relative_to(ROOT))] = sha(file)
    prev = Path(read(OUT / "environment.json")["previous"])
    for arms in read(OLD / "correction_checkpoint_manifest.json")["phases"].values():
        for row in arms.values():
            f = prev / "checkpoints/metric" / row["checkpoint"]
            assert sha(f) == row["sha256"]
            inventory[str(f)] = sha(f)
    x = source("TRAIN", "U")
    err = np.stack([relative(gt[k])[:, :3, 3] - x[k][:, :3, 3] for k in x])
    # ||V(phi)rho|| <= ||rho|| <= sqrt(3)*0.2
    lb = (
        1000
        * np.mean(np.maximum(0, np.linalg.norm(err, axis=-1) - 0.2 * np.sqrt(3)) ** 2)
        ** 0.5
    )
    write(
        OUT / "historical_audit.json",
        dict(
            hashes=inventory,
            rgb_verified=sum(len(p) for s in groups.values() for p in s.values()),
            h0_train_lower_bound_mm=lb,
            formula="RMSE(max(0, norm(position error)-sqrt(3)*0.2))",
        ),
    )
    print("TRAIN H0 bound", lb)


def audit_training():
    records = []
    pilot = read(OUT / "pilot_metrics.json")
    smoke = read(OUT / "smoke_metrics.json")
    for a in ARMS:
        x = pd.read_csv(OUT / f"{a}_pilot.csv")
        y = pd.read_csv(OUT / f"{a}_smoke.csv")
        assert len(x) == 1000 and len(y) == 100
        assert smoke[a]["initial"] == pilot[a]["initial"]
        assert smoke[a]["calibration"] == pilot[a]["calibration"]
        w = pilot[a]["calibration"]["weights"]
        assert np.isfinite(x.values).all()
        weighted = [x["weighted_" + k] for k in w]
        np.testing.assert_allclose(sum(weighted), x.total, rtol=1e-5)
        values = dict(
            method=a,
            identical_prefix=x.head(100).equals(y),
            clip_fraction=(x.grad_before_clip > 1).mean(),
            median_grad=x.grad_before_clip.median(),
            mean_first100=x.total.head(100).mean(),
            mean_last100=x.total.tail(100).mean(),
        )
        for k in [
            "pose",
            "motion",
            "corr",
            "latent",
            "reconstruction",
            "metric",
            "variance_floor",
        ]:
            values[k + "_weighted_grad_median"] = (
                w[k] * x["grad_" + k].median() if k in w else None
            )
        records.append(values)
    save_csv(OUT / "training_audit.csv", records)


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "inventory":
        inventory()
    else:
        audit_training()
