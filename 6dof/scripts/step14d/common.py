"""Step14D paths and manifest helpers. Never write outside the new run."""

import csv
import hashlib
from pathlib import Path
from step14a.assets import sha, read, write, require, SPLIT, LOCK

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
NAME = "step14D_vggt_deeplie_3dgs_v1"
W, OUT, FIG = (ROOT / p / NAME for p in ("outputs", "results", "figures"))
for p in W, OUT, FIG:
    p.mkdir(exist_ok=True, parents=True)
CU = RES / "step14CU_optimized_direct_refinement_v1"
C = RES / "step14C_latent_lie_pose_optimization_v1"
METHODS = [x + str(i) for x in "AB" for i in range(4)]
RUNS = [x + "-" + m for x in "FJ" for m in METHODS]
BASE = "7f68faa3604376e390e1e1e83aa76427e5d2178d"


def split():
    require(sha(RES / SPLIT) == LOCK, "Unexpected split")
    return read(RES / SPLIT)["scenes"]["office_2"]


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def table(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
