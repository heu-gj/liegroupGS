"""Pose-only forward path. Takes one ordered global C2W batch with 15-frame boundaries."""

import torch, math, hashlib, io
from torch import nn
from pathlib import Path
from src.cameras.se3 import se3_exp, se3_log, inverse
from step14e2c.network import prior

LAGS = (1, 2, 3, 5, 8, 10)


def chart(c):
    assert c.ndim == 4 and tuple(c.shape[1:]) == (15, 4, 4)
    c = c.double()
    v = c[..., :3, 3]
    a = (v - v.mean((0, 1))).square().sum(-1).mean().sqrt()
    if not torch.isfinite(a) or a <= 1e-10:
        raise ValueError("degenerate pose batch")
    x = torch.linalg.inv(c[:, :1]) @ c
    x[..., :3, 3] /= a
    x[:, 0] = torch.eye(4, dtype=x.dtype, device=x.device)
    return x, a


def apply(c, d, a):
    delta = torch.cat([d[..., :3].double() * a, d[..., 3:].double()], -1)
    return c.double() @ se3_exp(delta)


class Direct(nn.Module):
    def __init__(self, lie, state=None):
        super().__init__()
        self.lie = lie
        base = prior(state)
        self.encoder = base.encoder
        self.register_buffer("basis", base.gauge().detach())
        self.register_buffer("scale", base.normalizer.scale.clone())
        j = torch.arange(15)[:, None] + torch.tensor(
            [s * k for k in LAGS for s in (-1, 1)]
        )
        self.register_buffer("valid", (j >= 0) & (j < 15))
        self.register_buffer("links", j.clamp(0, 14))
        self.register_buffer("unit", torch.tensor([0.1] * 3 + [math.radians(5)] * 3))
        self.register_buffer("cap", torch.tensor([0.8, math.pi / 3]).view(2, 1))
        self.register_buffer("anchor", torch.arange(15).ne(0)[:, None])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(401)
            self.head = nn.Sequential(
                nn.Linear(304, 64),
                nn.SiLU(),
                nn.Linear(64, 64),
                nn.SiLU(),
                nn.Linear(64, 6),
            )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def coords(self, x):
        return torch.cat([x[..., :3, 3] / self.scale, x[..., :3, :3].flatten(-2)], -1)

    def encode(self, x):
        return self.encoder(self.coords(x)) @ self.basis.T

    def transport(self, h, z):
        # D1 chart uses Q_i=Trans(c) X_i, cancelling the original normalizer's origin.
        g = h.clone()
        g[..., :3, 3] /= self.scale
        v = (z @ self.basis).reshape(*z.shape[:-1], 4, 4)
        return (v @ g.transpose(-1, -2)).flatten(-2) @ self.basis.T

    def features(self, x):
        z = self.encode(x)
        a = x[:, :, None]
        b = x[:, self.links]
        body = se3_log(inverse(a) @ b)
        moved = (
            self.transport(b @ inverse(a), z[:, :, None]) if self.lie else z[:, :, None]
        )
        edge = torch.cat(
            [
                body[..., :3] / self.scale,
                body[..., 3:],
                moved - z[:, self.links],
                torch.ones_like(body[..., :1]),
            ],
            -1,
        )
        edge = edge.masked_fill(~self.valid[..., None], 0).flatten(-2)
        return torch.cat([self.coords(x), z, edge], -1)

    def residual(self, feat):
        v = (self.head(feat) * self.unit).unflatten(-1, (2, 3))
        r = v.square().sum(-1, keepdim=True).clamp_min(1e-16).sqrt() / self.cap
        return (v * (r.tanh() / r)).flatten(-2) * self.anchor

    def forward(self, cameras):
        x, a = chart(cameras)
        d = self.residual(self.features(x.to(self.scale)))
        return apply(cameras, d, a), d


def load(path, expected, device="cuda"):
    buf = Path(path).read_bytes()
    if hashlib.sha256(buf).hexdigest() != expected:
        raise ValueError("checkpoint mismatch")
    rec = torch.load(io.BytesIO(buf), map_location="cpu", weights_only=True)
    model = Direct(rec["lie"])
    model.load_state_dict(rec["state"], strict=True)
    return model.eval().requires_grad_(False).to(device)
