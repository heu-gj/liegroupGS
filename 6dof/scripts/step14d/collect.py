"""Collect authenticated TRAIN logs and require a complete seal for evaluation."""

import sys
import numpy as np
import torch
from .common import W, ROOT, OUT, RUNS, read, sha, write, table, require, digest
from .initialize import artifact


def smoke():
    q = {n: read(W / (n + ".json")) for n in ("smoke", "boundary")}
    assert (
        q["smoke"]["steps"] == 30
        and q["boundary"]["steps"] == 602
        and q["boundary"]["first_camera_update_step"] == 601
    )
    write(OUT / "smoke_metrics.json", q)


def collect(mode):
    require(
        mode in ("F", "J") and not (OUT / "frozen_manifest.json").exists(),
        "Already sealed or invalid mode",
    )
    init = read(OUT / "initial_gaussians_manifest.json")
    starts = init["snapshots"]
    curves = []
    updates = []
    reports = []
    endpoints = {}
    checks = {}
    for m in RUNS:
        if m[0] == "J" and mode == "F":
            continue
        path = W / (m + ".json")
        r = read(path)
        assert (
            r["run"] == m
            and r["steps"] == 3000
            and r["anchor_unchanged"]
            and r["reloaded"]
            and r["frozen_unchanged"]
        )
        assert r["initial_sha256"] == starts[m[2]]["sha256"]
        assert (
            r["config"] == init["trainer"]
            and r["scene_sha256"] == init["scene"]["sha256"]
        )
        assert r["schedule_sha256"] == init["schedule"]["sha256"]
        assert r["trainer_sha256"] == sha(ROOT / "scripts/step14d/train.py")
        assert r["checkpoint_sha256"] == sha(r["checkpoint"])
        z = torch.load(r["checkpoint"], weights_only=True, map_location="cpu")
        assert z["run"] == m and z["step"] == 3000
        endpoints[m] = z["c2w"].numpy()
        assert digest(endpoints[m]) == r["final_camera_sha256"]
        assert r["optimize_pose"] == r["pose_in_optimizer"] == (m[0] == "J")
        if m[0] == "J":
            assert r["frozen_steps"] == 600 and r["pose_steps"] == 2400
            assert (
                r["first_pose_gradient_step"] == r["first_camera_update_step"] == 601
                and r["changed_cameras"] > 0
            )
            assert (
                r["initial_camera_sha256"]
                == read(W / ("F" + m[1:] + ".json"))["initial_camera_sha256"]
            )
        else:
            assert (
                r["changed_cameras"] == 0
                and r["initial_camera_sha256"] == r["final_camera_sha256"]
            )
        c = r.pop("curves")
        assert (
            len(c) == 3000
            and digest(np.array([x["idx"] for x in c])) == r["schedule_sha256"]
        )
        curves.extend(dict(method=m, **x) for x in c)
        updates.extend(dict(method=m, **x) for x in r.pop("updates"))
        r.pop("method")
        r.pop("config")
        reports.append(
            dict(
                method=m,
                status="complete",
                **r,
                loss_1_600=np.mean([x["loss"] for x in c[:600]]),
                loss_auc=np.mean([x["loss"] for x in c]),
                loss_last500=np.mean([x["loss"] for x in c[-500:]])
            )
        )
        checks[m] = dict(
            **artifact(W / (m + ".pt")),
            log=artifact(path),
            steps=3000,
            gaussians={k: digest(t.numpy()) for k, t in z["gaussians"].items()},
            c2w=digest(endpoints[m])
        )
    table("training_curves.csv", curves)
    table("camera_updates.csv", updates)
    table("run_status.csv", reports)
    table(
        ("fixed" if mode == "F" else "joint") + "_training.csv",
        [r for r in reports if r["method"][0] == mode],
    )
    if mode == "J":
        np.savez(W / "endpoints.npz", **endpoints)
        inputs = [
            OUT / f
            for f in [
                "experiment_protocol.json",
                "registration_audit.json",
                "initial_gaussians_manifest.json",
                "camera_initialization.json",
                "input_manifest.json",
            ]
        ] + [
            W / f
            for f in [
                "vision.npz",
                "scene.npz",
                "registration.npz",
                "endpoints.npz",
                "A_gaussians.pt",
                "B_gaussians.pt",
                "cloud.npz",
            ]
        ]
        for key in ["scene", "registration", "cloud"]:
            assert sha(init[key]["path"]) == init[key]["sha256"]
        write(
            OUT / "frozen_manifest.json",
            dict(
                steps=48000,
                selection="all step 3000, no heldout reader in trainer",
                runs=checks,
                inputs=[artifact(p) for p in inputs],
            ),
        )
        sealed()


def sealed():
    f = OUT / "frozen_manifest.json"
    require(f.exists(), "Cannot score before seal")
    d = read(f)
    require(set(d["runs"]) == set(RUNS) and d["steps"] == 48000, "Incomplete endpoints")
    for q in list(d["runs"].values()) + d["inputs"]:
        require(
            q.get("steps", 3000) == 3000 and sha(q["path"]) == q["sha256"],
            "Artifact integrity failure",
        )
    return d


if __name__ == "__main__":
    if sys.argv[1] == "smoke":
        smoke()
    else:
        collect(sys.argv[1])
