"""Experiment paths and immutable input/output helpers."""

from pathlib import Path
import hashlib, csv
import numpy as np
from step14a.assets import read, write, sha

ROOT = Path(__file__).resolve().parents[2]
S = Path(__file__).parent
W, R, FIG = (ROOT / k / "step14E2D1" for k in ("outputs", "results", "figures"))
for p in [W, R, FIG]:
    p.mkdir(exist_ok=True, parents=True)
BASE = "7c623e8ba533cf2bed55df99e6c41f179d614e04"
BRANCH = "exp/step14e2d1-direct-deeplie-generalization"
OLD = ROOT.parents[1] / "LiePoseGS-step14e2c/6dof"
E1 = ROOT.parents[1] / "LiePoseGS-step14e1/6dof/outputs/step14E1"
D1 = read(OLD / "results/step14E2/weights.json")["d1"]
STEPS = [0, 50, 100, 200, 300, 500, 1000]
LAGS = (1, 2, 3, 5, 8, 10)
SETS = {"A": 14, "B": 14, "Dev": 4, "C": 14}
MODELS = {
    "R1": ("MLP", "A"),
    "R2": ("DeepLie", "A"),
    "R3": ("MLP", "AB"),
    "R4": ("DeepLie", "AB"),
}


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def artifact(p):
    return dict(path=str(p), sha256=sha(p), bytes=Path(p).stat().st_size)


def checked(a):
    assert sha(a["path"]) == a["sha256"], a["path"]
    return Path(a["path"])


def save(p, **data):
    with Path(p).open("xb") as f:
        np.savez(f, **data)
    return artifact(p)


def table(name, rows):
    rows = list(rows)
    with (R / name).open("w", newline="") as f:
        wr = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
            lineterminator="\n",
        )
        wr.writeheader()
        wr.writerows(rows)
