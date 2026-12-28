"""Locked Step14C. Workers receive TRAIN data only."""

import os, sys, time, subprocess, copy, itertools
from pathlib import Path
import numpy as np
import torch
from torch import nn
import pandas as pd
from direct14b import run as b
from direct14b.model import Direct, geometry, so3_log, inverse
from step14a import train, assets
from step14a.assets import read, write, sha, digest
from step14a.metrics import checked
from step14b.paired import _gradient_vector, _cosine

NAME = "step14C_latent_lie_pose_optimization_v1"
OUT, W, F = [b.ROOT / k / NAME for k in ["results", "outputs", "figures"]]
OLD = b.OUT
H = Path(read(OLD / "experiment_protocol.json")["work"])
MASKS = ["MaskAll", "ZOnly", "ResidualOnly"]
SCALE = "R-ScaleOnly"
MAIN = [f"R-{a}1-V{v}" for v in range(6) for a in "GMD"]
ARMS = MAIN + ["R-D1-" + k for k in MASKS] + [SCALE]
DEV = "cuda"


def source(s):
    f = H / f"{s}_R.npz"
    assert sha(f) == read(OLD / "experiment_protocol.json")["files"][f.name]
    with np.load(f) as d:
        return {k: checked(d[k]) for k in sorted(d.files)}


def schedule():
    f = H / "schedule.npy"
    assert sha(f) == read(OLD / "experiment_protocol.json")["files"][f.name]
    return torch.from_numpy(np.load(f)).to(DEV)


class ScaleOnly(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(12, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x):
        q = inverse(x[:, :1]) @ x
        f = q[..., :3, :].flatten(-2)
        a = self.head(f).mean(1, keepdim=True).exp()
        z = x.clone()
        z[..., :3, 3] = x[:, :1, :3, 3] + a * (x[..., :3, 3] - x[:, :1, :3, 3])
        return z, a

    def losses(self, x, y):
        return {
            "pose": (
                ((self(x)[0][:, 1:, :3, 3] - b.relative_tensor(y)[:, 1:, :3, 3]) / 0.05)
                ** 2
            )
            .sum(-1)
            .mean()
        }


def feature_mask(tag):
    mask = torch.ones(304)
    if tag != "ZOnly":
        mask[12:28] = 0
    if tag != "ResidualOnly":
        mask[28:].view(12, 23)[:, 6:22] = 0
    return mask


def model(name, d):
    torch.manual_seed(401)
    if name == SCALE:
        return ScaleOnly().to(DEV)
    m = Direct("U-G1" if name[2] == "G" else name[:4], d)
    tag = name.split("-")[-1]
    if tag in MASKS:
        m.head.register_buffer("mask", feature_mask(tag), persistent=False)
        m.head.register_forward_pre_hook(lambda h, args: (args[0] * h.mask,))
    return m.to(DEV)


def parts(m, x, y):
    p = m.chart(m(x)[0])[:, 1:]
    g = m.chart(y)[:, 1:]
    t = ((p[..., :3, 3] - g[..., :3, 3]) / m.units[:3]).square().sum(-1).mean()
    r = (
        (so3_log(g[..., :3, :3].transpose(-1, -2) @ p[..., :3, :3]) / m.units[3:])
        .square()
        .sum(-1)
        .mean()
    )
    return t, r


def calibration(m, x, y, w, v):
    if isinstance(m, ScaleOnly):
        return dict(weights={"pose": 1.0}, wr=1.0, c=1.0, balanced=False)
    p = tuple(m.parameters())
    gt, gr = [_gradient_vector(z, p, True) for z in parts(m, x, y)]
    ratio = float(gt.norm() / (gr.norm() + 1e-12))
    wr = float(np.clip(np.sqrt(ratio), 0.25, 4)) if v >= 3 else 1.0
    c = float((gt + gr).norm() / (gt + wr * gr).norm())
    weights = w.copy()
    weights["corr"] *= [1, 0.1, 0][v % 3]
    return dict(
        weights=weights,
        balanced=v >= 3,
        wr=wr,
        c=c,
        gt=float(gt.norm()),
        gr=float(gr.norm()),
        ratio=ratio,
        cos=_cosine(gt, gr),
        effective_t=c,
        effective_r=c * wr,
    )


def losses(m, x, y, cal, probe=False):
    terms = m.losses(x, y)
    if not isinstance(m, ScaleOnly) and (probe or cal["balanced"]):
        t, r = parts(m, x, y)
        if cal["balanced"]:
            terms["pose"] = cal["c"] * (t + cal["wr"] * r)
        if probe:
            terms.update(translation=t, rotation=r)
    return terms


def probe(net, x, y, cal, name, step):
    m = copy.deepcopy(net)
    terms = losses(m, x, y, cal, True)
    params = tuple(m.parameters())
    grads = {k: _gradient_vector(z, params, True) for k, z in terms.items()}
    weights = cal["weights"]
    total = sum(v * grads[k] for k, v in weights.items())
    grads["total"] = total
    factor = min(1.0, 1 / (float(total.norm()) + 1e-6))
    w = dict(weights, translation=cal["c"], rotation=cal["c"] * cal["wr"], total=1.0)
    rows = []
    pairs = []
    for k, g in grads.items():
        norms = {}
        for part, keys in [
            ("head", ["head."]),
            ("encoder", ["prior.encoder"]),
            ("transport", ["prior.motion", "prior.gauge"]),
        ]:
            blocks = [
                q
                for q, (key, _) in zip(
                    g.split([p.numel() for p in params]), m.named_parameters()
                )
                if any(key.startswith(j) for j in keys)
            ]
            norms[part] = float(torch.cat(blocks).norm()) if blocks else None
        value = (
            terms[k] if k in terms else sum(terms[j] * v for j, v in weights.items())
        )
        rows.append(
            dict(
                method=name,
                step=step,
                term=k,
                loss=float(value.detach()),
                weight=w[k],
                raw=float(g.norm()),
                weighted=float(g.norm()) * w[k],
                post_clip=float(g.norm()) * w[k] * factor,
                cos_pose=_cosine(g, grads["pose"]),
                **norms,
            )
        )
        for j, h in grads.items():
            pairs.append(
                dict(method=name, step=step, left=k, right=j, cos=_cosine(g, h))
            )
    return rows, pairs


def prepare():
    assert not W.exists()
    W.mkdir(parents=True)
    entry, g, d = b.data()
    b.verify_archive()
    assets.capture_paths(Path(entry["root"]), entry)
    hashes = {}
    for folder in [
        *sorted((b.ROOT / "scripts").glob("step14[ab]*")),
        b.ROOT / "scripts/direct14b",
        b.ROOT / "src/se3_deeplie_v1",
        *sorted((b.ROOT / "results").glob("step14[A-B]*")),
    ]:
        for f in folder.rglob("*"):
            if f.suffix in [".py", ".sh", ".json", ".csv", ".md"]:
                hashes[str(f.relative_to(b.ROOT))] = sha(f)
    for name, h in read(OLD / "frozen.json")["files"].items():
        assert sha(H / name) == h
    for key, r in read(OLD / "checkpoint_manifest.json").items():
        assert sha(r["checkpoint"]) == r["sha256"]
    for s in ["TRAIN", "VAL"]:
        with np.load(H / f"{s}_R0.npz") as z:
            for k, t in source(s).items():
                np.testing.assert_array_equal(t, z[k])
    schedule()
    ref = pd.read_csv(OLD / "val_pose_metrics.csv").set_index("method")
    for n, t, r in [
        ("U0", 445.60, 4.5551),
        ("U-G1", 419.70, 4.6629),
        ("U-M1", 413.27, 4.5404),
        ("U-D1", 418.80, 4.6653),
        ("R0", 220.03, 4.5551),
        ("R-M1", 184.02, 3.9519),
        ("R-D1", 172.74, 3.9701),
        ("L-D1", 219.20, 3.8491),
    ]:
        assert (
            abs(ref.loc[n, "translation_rmse_mm"] - t) < 0.0051
            and abs(ref.loc[n, "rotation_rmse_deg"] - r) < 0.000051
        )
    grad = pd.read_csv(OLD / "gradient_diagnostics.csv").query(
        "phase=='pilot' and step==1000 and method in ['R-D1','U-D1'] and term in ['translation','rotation','corr','pose']"
    )
    print(grad.to_string(index=False))
    write(
        OUT / "historical_audit.json",
        dict(
            hashes=hashes,
            gradient=grad.to_dict("records"),
            base="b67b1be68430ee9d9d3848a55b4154e9db71f709",
            source=str(H),
            inputs=read(OLD / "experiment_protocol.json")["files"],
            D1=sha(b.CK),
            D1_path=str(b.CK),
            all_32_checkpoint_hashes=True,
            all_62_exports=True,
        ),
    )
    write(
        OUT / "environment.json",
        dict(
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            python=sys.version,
            numpy=np.__version__,
            gpu=subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,uuid,name,driver_version,memory.total,memory.free,utilization.gpu",
                    "--format=csv",
                ],
                text=True,
            ),
        ),
    )
    write(
        OUT / "experiment_protocol.json",
        dict(
            models=ARMS,
            scene="office_2",
            seed=401,
            context=b.HORIZONS,
            supervision=[1],
            head="H1 right-local; anchor locked",
            input="historical R only",
            Adam=dict(lr=0.0003, batch=4, clip=1),
            steps=[100, 1000],
            restart=True,
            exploratory_VAL=True,
            work=str(W),
            scale_only="12 first-camera relative matrix values per frame -> Linear32 SiLU Linear1; average 15 logits and exponentiate; translation squared / 0.05^2, non-anchor frames",
        ),
    )
    x = train.tensor(source("TRAIN"), DEV)
    y = train.tensor(g, DEV)
    cfg = {}
    cals = {}
    base = {}
    for n in ARMS:
        m = model(n, d)
        i = n[2]
        if i not in base and n != SCALE:
            base[i] = train.calibrate(m, x, y)["weights"]
            if i != "G":
                old = read(OLD / "pilot_metrics.json")[n[:4]]
                assert (
                    old["initial"] == digest(m.state_dict())
                    and old["calibration"]["weights"] == base[i]
                )
        v = int(n[-1]) if n in MAIN else 0
        cals[n] = calibration(m, x, y, base.get(i, {}), v)
        total = sum(p.numel() for p in m.parameters())
        cfg[n] = dict(
            initial=digest(m.state_dict()),
            head=digest(m.head.state_dict()),
            params=total,
            active=total - (5833 if i in "MD" else 0),
            features=m.head[0].in_features,
            mode=n.split("-")[-1],
        )
    write(OUT / "model_config.json", cfg)
    write(OUT / "gradient_calibration.json", cals)
    write(
        OUT / "loss_configuration.json",
        dict(
            base=base,
            mask="unchanged full D V0 weights",
            P1="wr=clip(sqrt(gt/(gr+1e-12)),.25,4); c=norm(t+r)/norm(t+wr*r)",
            variants={f"V{v}": [v // 3, [1, 0.1, 0][v % 3]] for v in range(6)},
        ),
    )


if __name__ == "__main__":
    prepare()
