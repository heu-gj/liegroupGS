"""Verify the exact parent, previously sealed runs and all inherited checksums."""

from .common import *
import subprocess


def git(p, *args):
    return subprocess.check_output(["git", "-C", str(p), *args], text=True).strip()


def run():
    assert git(OLD, "rev-parse", "HEAD") == BASE
    assert git(ROOT, "merge-base", "HEAD", BASE) == BASE
    assert (
        git(
            ROOT,
            "ls-remote",
            "origin",
            "refs/heads/exp/step14e2c-adaptive-deeplie-refinement",
        ).split()[0]
        == BASE
    )
    subprocess.run(
        ["python", "-m", "step14e2c.verify"],
        cwd=OLD,
        check=True,
        env={
            **__import__("os").environ,
            "PYTHONPATH": str(OLD) + ":" + str(OLD / "scripts"),
        },
    )
    from step14a.vggt import OFFICIAL_WEIGHTS, COMMIT
    from step14e1.vggt_audit import REPO, WEIGHTS

    assert git(REPO, "rev-parse", "HEAD") == COMMIT
    assert sha(WEIGHTS) == OFFICIAL_WEIGHTS[WEIGHTS.name]
    o = OLD / "results/step14E2C"
    inherited = read(o / "history.json")
    h = read(OLD / "results/step14E1/vggt_high.json")
    assert sha(E1 / "vggt_high160.npz") == h["files"]["vggt_high160.npz"]
    checked(D1)
    paths = [
        "scripts/step12a/refine.py",
        "src/se3_deeplie_v1/representation.py",
        "scripts/step14cu/inference.py",
        "scripts/direct14b/model.py",
        "scripts/step14e1/global_vggt.py",
        "scripts/step14e1/highres_capture.py",
        "scripts/step14e1/prepare.py",
        "scripts/step14e2c/network.py",
        "scripts/step14e2c/objective.py",
        "scripts/step14e2c/data.py",
        "results/step14E2C/diagnosis.md",
        "results/step14E2C/folds.json",
        "results/step14E2C/verification.json",
    ]
    for path in paths:
        assert sha(OLD / path) == sha(ROOT / path)
    write(
        R / "history.json",
        dict(
            parent=BASE,
            files={p: sha(OLD / p) for p in paths},
            inherited_verified=len(inherited["files"]),
            verified_checkpoints=sum(
                1 for _ in csv.DictReader((o / "model_sha256.csv").open())
            ),
            prior=D1,
            exposure=inherited["prior_exposure"],
            vggt=COMMIT,
            weights=artifact(WEIGHTS),
            A_pose_cache=artifact(E1 / "vggt_high160.npz"),
            A_train_rgb=artifact(E1 / "highres_train.npz"),
            A_gt_cache=artifact(E1 / "Oracle.npz"),
            devices=inherited["devices"],
            packages=inherited["packages"],
        ),
    )
    write(
        R / "plan.json",
        dict(
            seed=401,
            sets=SETS,
            methods=MODELS,
            steps=STEPS,
            main=1000,
            smoke=100,
            batch=14,
            lr=0.001,
            lags=LAGS,
            loss=[1, 0.35, 0.6],
            protocol=sha(R / "protocol.md"),
        ),
    )


if __name__ == "__main__":
    run()
