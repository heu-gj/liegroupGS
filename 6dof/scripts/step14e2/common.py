"""Step14E-2 paths, artifact identities and separate evaluation gates."""

import csv, hashlib
from pathlib import Path
import numpy as np
from step14a.assets import read, write, sha, require, LOCK
from step14e1.paths import ROOT, train_ids, split, exclusive, D, DR

BASE = "b032b87b5680bd8d3b06d10f58508a0f7ced3391"
PARENT = "exp/step14e1-vggt-global-reconstruction"
BRANCH = "exp/step14e2-global-vggt-deeplie"
H = ROOT.parents[1] / "LiePoseGS-step14e1/6dof/outputs/step14E1"
HR = ROOT / "results/step14E1"
CU = ROOT / "results/step14CU_optimized_direct_refinement_v1"
W, R, FIG = (ROOT / x / "step14E2" for x in ["outputs", "results", "figures"])
for p in (W, R, FIG):
    p.mkdir(parents=True, exist_ok=True)
RUNS = [f"S{i}-{p}" for p in "FJ" for i in range(6)]
STEPS = [100, 300, 600, 1000, 1500, 2000, 2500, 3000]
ARMS = ["R0"] + [f"C{c}-R{i}" for c in range(1, 4) for i in range(1, 4)]
MODELS = ["U-" + k + "1-V4" for k in "GMD"]


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def artifact(p):
    return dict(path=str(p), sha256=sha(p), bytes=Path(p).stat().st_size)


def table(name, rows):
    rows = list(rows)
    with (R / name).open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(rows)


def checked_artifact(item):
    require(sha(item["path"]) == item["sha256"], "Changed " + item["path"])


def pose_seal():
    p = R / "pose_seal.json"
    require(p.is_file(), "Missing prediction seal")
    j = read(p)
    checked_artifact(j["poses"])
    require(set(j["arrays"]) == set(ARMS), "Incomplete predictions")
    return j


def sealed():
    p = R / "frozen_manifest.json"
    require(p.is_file(), "Missing training seal")
    j = read(p)
    require(set(j["runs"]) == set(RUNS + ["replay-F"]), "Incomplete training seal")
    for m, rec in j["runs"].items():
        require(set(map(int, rec["steps"])) == set(STEPS), "Missing checkpoint")
        for item in rec["steps"].values():
            checked_artifact(item)
    for item in j["inputs"]:
        checked_artifact(item)
    pose_seal()
    return j
