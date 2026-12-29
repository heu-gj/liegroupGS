"""Locked experiment registry and exact structural aliases."""

from .common import *


def cfg(
    kind="D",
    gate=0,
    identity=0,
    scale=False,
    shape=False,
    corr=False,
    task="joint",
    span=4,
    cap="fixed",
    prior="D1",
    dimensionless=False,
    domains=(0,),
):
    return locals()


def full(kind="D", **opts):
    return cfg(kind, 3, 2, True, True, True, **opts)


CONFIG = dict(
    A2=cfg("G"),
    A3=cfg("M"),
    A4=cfg(),
    B1=cfg(identity=2),
    B2=cfg(corr=True),
    B3=cfg(scale=True),
    B4=cfg(identity=2, scale=True),
    B5=cfg(identity=2, scale=True, shape=True),
    U1=cfg(identity=1),
    C1=cfg(gate=1),
    C2=cfg(gate=2),
    C3=cfg(gate=2, identity=2),
    C4=cfg(gate=2, identity=2, scale=True),
    C5=cfg(gate=3),
    G2M=cfg("M", gate=2),
    V1=cfg("M", gate=3),
    D1=cfg(task="rot"),
    D1M=cfg("M", task="rot"),
    D2=cfg(task="trans"),
    D3=cfg(task="split"),
    D4=cfg(task="split", gate=2),
    E1=cfg(span=1),
    E2=cfg(span=2),
    E3=cfg(span=3),
    E5=cfg(span=5),
    X1=cfg(cap="none"),
    X2=cfg(cap="adaptive"),
    X3=cfg(dimensionless=True),
    X4=cfg(prior="tune"),
    F1=full("G"),
    F2=full("M"),
    F3=full(),
    N2=full("M", prior="random"),
    N3=full(prior="random"),
    M1=full(domains=(0, 1)),
    M2=full(domains=(0, 2)),
    M3=full(domains=(0, 1, 2)),
)
MAIN = [m for m in CONFIG if m[0] != "M"]
OOF = [m for m in MAIN if m != "X4"]
PILOT_D = [m for m in MAIN if m[0] in "ACFGVN"]
PILOT_E = [m for m in MAIN if m not in PILOT_D]


def folds(phase):
    tracks = np.arange(14)
    if phase == "full":
        return np.full(14, -1)
    if phase == "pilot":
        return tracks % 3
    return tracks


if __name__ == "__main__":
    write(
        R / "plan.json",
        dict(
            config=CONFIG,
            aliases=dict(E4="A4", M0="F3", F4="F2"),
            seed=401,
            phaseD=PILOT_D,
            phaseE=PILOT_E,
            outer=OOF,
            stable=["F2", "F3"],
            training=dict(
                lr=0.001,
                steps=1000,
                optimizer="Adam",
                weights=dict(
                    pose=1.0,
                    motion=0.35,
                    identity=0.6,
                    corr=0.025,
                    scale=0.3,
                    shape=0.15,
                ),
            ),
            folds={p: folds(p).tolist() for p in ["pilot", "oof", "full", "mix"]},
            tracks=sorted(split()["split"]["train"]),
        ),
    )
    table("registry.csv", [dict(method=m, **s) for m, s in CONFIG.items()])
    print(len(CONFIG), len(OOF))
