"""Paths for read-only historical assets and private E2C outputs."""

from pathlib import Path
import csv, hashlib
import numpy as np
from step14a.assets import read, write, sha, require, LOCK
from step14e1.paths import ROOT, train_ids, split, D, DR

BASE = "143e91f903c9fefb9955256e212bdf64101edf02"
BRANCH = "exp/step14e2c-adaptive-deeplie-refinement"
H = ROOT.parents[1] / "LiePoseGS-step14e1/6dof/outputs/step14E1"
E = ROOT.parents[1] / "LiePoseGS-step14e2/6dof/outputs/step14E2"
HR, ER = (ROOT / "results" / n for n in ("step14E1", "step14E2"))
CU = ROOT / "results/step14CU_optimized_direct_refinement_v1"
W, R, FIG = (ROOT / p / "step14E2C" for p in ("outputs", "results", "figures"))
for p in [W, R, FIG]:
    p.mkdir(parents=True, exist_ok=True)
DOMAINS = ["high", "low", "local"]
LAGS = (1, 2, 3, 5, 8, 10)


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def artifact(p):
    return dict(path=str(p), sha256=sha(p), bytes=Path(p).stat().st_size)


def table(name, rows):
    rows = list(rows)
    with (R / name).open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(rows)
