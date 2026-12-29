"""Training-fold inputs and separate, per-network reductions for vectorized LO(T)O."""

import math
import numpy as np
import torch
from src.cameras.se3 import se3_log, so3_log, so3_exp, hat, _coeff, inverse, se3_exp
from .network import Adaptive, prior, length
from .data import relative, radius, supervision
from .plan import *

TERMS = ["pose", "motion", "identity", "corr", "scale", "shape"]


def prior_for(cfg):
    state = None
    if cfg["prior"] != "random":
        ck = read(ER / "weights.json")["d1"]
        assert sha(ck["path"]) == ck["sha256"]
        state = torch.load(ck["path"], map_location="cpu", weights_only=True)["model"]
    return prior(state)


def assemble(data, phase, method, fs):
    cfg = CONFIG[method]
    batch = []
    caps = []
    te = []
    for f in fs:
        tr, hold, y, _ = supervision(data, phase, f, cfg["dimensionless"])
        te.append(hold)
        xs = []
        ys = []
        vs = []
        for d in cfg["domains"]:
            x = relative(data["pose"][d].reshape(14, 15, 4, 4)[tr])
            vis = data["visual"][d].reshape(14, 15, -1)[tr]
            xs.append(x)
            vs.append(vis)
            ys.append(y)
        x, y, v = map(np.concatenate, (xs, ys, vs))
        cx = torch.tensor(x)
        diff = se3_log(inverse(cx[:, :-1]) @ cx[:, 1:]).reshape(-1, 2, 3).norm(dim=-1)
        cap = (
            (torch.quantile(diff, 0.95, dim=0) * 6).clamp_min(0.01)
            if cfg["cap"] == "adaptive"
            else torch.tensor([0.8, math.pi / 3])
        )
        caps.append(cap)
        batch.append((x, y, v))
    # Pilot has folds of sizes 5,5,4. Zero-weight padding only repeats a training path.
    n = max(len(q[0]) for q in batch)

    def stack(idx):
        a = [q[idx] for q in batch]
        return torch.tensor(
            np.stack([x[np.arange(n) % len(x)] for x in a]),
            dtype=torch.float32,
            device="cuda",
        )

    mask = torch.tensor(
        np.array([np.arange(n) < len(q[0]) for q in batch]),
        device="cuda",
        dtype=torch.float32,
    )
    model = Adaptive(cfg, len(fs), prior_for(cfg), torch.stack(caps).float()).cuda()
    x, y, v = map(stack, [0, 1, 2])
    return model, Objective(cfg, x, y, v, mask), te


def compose_delta(x, d):
    # Same right exponential as the repository, using an existing homogeneous row
    # so no CPU scalar tensor is copied during CUDA Graph replay.
    p = d[..., 3:]
    _, b, c = _coeff(p)
    h = hat(p)
    V = torch.eye(3, device=x.device, dtype=x.dtype) + b * h + c * (h @ h)
    out = torch.cat([so3_exp(p), V @ d[..., :3, None]], -1)
    return x @ torch.cat([out, x[..., 3:4, :]], -2)


def inv(t):
    r = t[..., :3, :3].transpose(-1, -2)
    return torch.cat([torch.cat([r, -r @ t[..., :3, 3:]], -1), t[..., 3:4, :]], -2)


def path_radius(t):
    return t[..., :3, 3].square().sum(-1).mean(-1).clamp_min(1e-12).sqrt()


def normalized(x):
    return torch.cat(
        [
            torch.cat(
                [
                    x[..., :3, :3],
                    x[..., :3, 3:] / path_radius(x)[..., None, None, None],
                ],
                -1,
            ),
            x[..., 3:4, :],
        ],
        -2,
    )


def robust(q):
    return 2 * ((1 + q.square().sum(-1)).sqrt() - 1)


def divide(x):
    return x / length(x).unsqueeze(-1)


class Objective:
    def __init__(self, cfg, x, y, v, w):
        self.cfg = cfg
        self.x = x
        self.vis = v
        self.weights = w / w.sum(-1, keepdim=True)
        self.y = y
        self.start = normalized(x) if cfg["dimensionless"] else x
        self.initial = se3_log(inv(self.start) @ y)
        rel = self.initial.reshape(*x.shape[:3], 2, 3)
        self.units = x.new_tensor([0.1, math.radians(5)])
        self.idw = 1 / (1 + (length(rel) / self.units).square())
        if cfg["identity"] == 1:
            self.idw = torch.ones_like(self.idw)
        self.initial_radius = path_radius(x)
        self.i = torch.cat([torch.arange(15 - k, device="cuda") for k in LAGS])
        self.j = torch.cat([torch.arange(k, 15, device="cuda") for k in LAGS])
        self.gt_rel = inv(y[:, :, self.i]) @ y[:, :, self.j]
        self.gt_inv = inv(self.gt_rel)
        h = cfg["span"]
        mass = {
            1: [1, 0, 0, 0, 0, 0],
            2: [1 / 3] * 3 + [0] * 3,
            3: [1 / 6] * 6,
            4: [1 / 6] * 6,
            5: [0.7 / 3] * 3 + [0.3 / 3] * 3,
        }[h]
        self.mass = x.new_tensor(mass)
        self.pool = x.new_zeros(len(self.i), 6)
        self.norms = []
        target_mag = length(se3_log(self.gt_rel).reshape(*self.gt_rel.shape[:3], 2, 3))
        head = 0
        for a, k in enumerate(LAGS):
            stop = head + 15 - k
            self.pool[head:stop, a] = 1 / (15 - k)
            truth = target_mag[:, :, head:stop]
            rms = ((truth.square().mean(2) * self.weights[:, :, None]).sum(1)).sqrt()
            self.norms.append(
                torch.maximum(self.units, rms)
                if h >= 4
                else self.units.expand(len(x), 2)
            )
            head = stop
        self.norms = torch.stack(self.norms, 1)
        self.factor = torch.repeat_interleave(
            self.norms,
            torch.tensor([15 - k for k in LAGS], device=x.device),
            dim=1,
            output_size=len(self.i),
        )[:, None, :, :, None]
        self.lamb = x.new_tensor(
            [
                1,
                0.35,
                0.60 * bool(cfg["identity"]),
                0.025 * cfg["corr"],
                0.30 * cfg["scale"],
                0.15 * cfg["shape"],
            ]
        )
        self.zero = x.new_zeros(len(x))

    def avg(self, v):
        return (v * self.weights).sum(1)

    def components(self, d):
        pred = compose_delta(self.x, d)
        z = normalized(pred) if self.cfg["dimensionless"] else pred
        dt = z[:, :, 1:, :3, 3] - self.y[:, :, 1:, :3, 3]
        dr = so3_log(self.y[:, :, 1:, :3, :3].transpose(-2, -1) @ z[:, :, 1:, :3, :3])
        pose = self.avg(
            (robust(dt / self.units[0]) + robust(dr / self.units[1])).mean(2)
        )
        rel = inv(z[:, :, self.i]) @ z[:, :, self.j]
        e = se3_log(self.gt_inv @ rel)
        q = e.reshape(*e.shape[:3], 2, 3) / self.factor
        comps = robust(q)
        lags = (comps.sum(-1) @ self.pool * self.weights[:, :, None]).sum(1)
        motion = (lags * self.mass).sum(1)
        mag = (d.reshape(*d.shape[:3], 2, 3) / self.units[:, None]).square().sum(-1)
        identity = self.avg((mag * self.idw)[:, :, 1:].sum(-1).mean(2))
        corr = self.avg(mag[:, :, 1:].sum(-1).mean(2))
        scale = self.avg(
            (torch.log(path_radius(pred) / self.initial_radius) / 0.1).square()
        )
        # Compare unit-radius shape and the direction of adjacent world displacements.
        # Suppress protection on labels already far from their inputs.
        pos = pred[..., :3, 3]
        old = self.x[..., :3, 3]
        disp = pos[:, :, 1:] - pos[:, :, :-1]
        bef = old[:, :, 1:] - old[:, :, :-1]
        direction = (divide(disp) - divide(bef)).square().sum(-1)
        diff = (
            (
                pos / path_radius(pred)[..., None, None]
                - old / self.initial_radius[..., None, None]
            )
            .square()
            .sum(-1)
        )
        shape = self.avg(
            ((diff[:, :, 1:] / 0.01 + direction) * self.idw[:, :, 1:, 0]).mean(2)
        )
        terms = torch.stack([pose, motion, identity, corr, scale, shape], -1)
        return (terms * self.lamb).sum(-1), terms, lags
