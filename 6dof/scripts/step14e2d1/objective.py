"""Only A/B produce optimization targets. Dev is a separate diagnostic call."""

import torch
from src.cameras.se3 import so3_log, se3_log
from step14e2c.objective import compose_delta, inv, robust
from step14e1.sim3 import fit, Similarity
from .model import Direct, LAGS, chart
from .common import *


def build(lie):
    state = torch.load(checked(D1), map_location="cpu", weights_only=True)["model"]
    return Direct(lie, state).cuda()


def data(name):
    assert name in ["A", "B", "Dev"]
    with np.load(W / "train.npz") as z:
        return z[name + "_pose"], z[name + "_gt"]


def mapping(m):
    return Similarity(m["scale"], np.array(m["rotation"]), np.array(m["translation"]))


def transform(p, g, m):
    x, a = chart(torch.as_tensor(p, dtype=torch.double).view(-1, 15, 4, 4))
    gt = torch.as_tensor(g, dtype=torch.double).reshape(-1, 15, 4, 4)
    y = torch.linalg.inv(gt[:, :1]) @ gt
    y[..., :3, 3] /= a * m.scale
    y[:, 0] = torch.eye(4, dtype=y.dtype)
    return x, y, a


def prepare(model, split):
    maps = read(R / "data.json")["maps"]
    names = ["Dev"] if split == "Dev" else list(split)
    assert names in [["A"], ["A", "B"], ["Dev"]]
    xx, yy = [], []
    for name in names:
        p, g = data(name)
        x, y, _ = transform(p, g, mapping(maps[name]))
        xx.append(x)
        yy.append(y)
    x = torch.cat(xx).float().cuda()
    y = torch.cat(yy).float().cuda()
    with torch.no_grad():
        feat = model.features(x)
    return feat, Loss(x, y, model.unit)


class Loss:
    def __init__(self, x, y, unit):
        self.x, self.y, self.unit = x, y, unit
        self.i = torch.cat([torch.arange(15 - k, device=x.device) for k in LAGS])
        self.j = torch.cat([torch.arange(k, 15, device=x.device) for k in LAGS])
        self.w = x.new_tensor([1 / (6 * (15 - k)) for k in LAGS for _ in range(15 - k)])
        self.gt_inv = inv(inv(y[:, self.i]) @ y[:, self.j])

    def __call__(self, d, idx=slice(None)):
        z = compose_delta(self.x[idx], d)
        y = self.y[idx]
        dt = (z[:, 1:, :3, 3] - y[:, 1:, :3, 3]) / self.unit[:3]
        dr = (
            so3_log(y[:, 1:, :3, :3].transpose(-1, -2) @ z[:, 1:, :3, :3])
            / self.unit[3:]
        )
        pose = (robust(dt) + robust(dr)).mean()
        rel = inv(z[:, self.i]) @ z[:, self.j]
        e = se3_log(self.gt_inv[idx] @ rel) / self.unit
        motion = ((robust(e[..., :3]) + robust(e[..., 3:])) @ self.w).mean()
        identity = (d[:, 1:] / self.unit).square().sum(-1).mean()
        return torch.stack(
            [pose + 0.35 * motion + 0.60 * identity, pose, motion, identity]
        )
