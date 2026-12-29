"""Independent batched correction heads. No labels or dataset readers."""

import math
import torch
from torch import nn
from src.cameras.se3 import inverse, se3_exp, se3_log
from src.se3_deeplie_v1.representation import PoseRepresentation

K = (1, 2, 3, 5, 8, 10)


def length(v):
    return v.square().sum(-1).clamp_min(1e-16).sqrt()


def prior(state=None):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(401)
        p = PoseRepresentation("C", torch.zeros(3), 1.0)
    if state is not None:
        p.load_state_dict(state)
    del p.decoder
    return p.requires_grad_(False).eval()


def chart(x):
    a = torch.linalg.inv(x[..., :1, :, :]) @ x
    a[..., 0, :, :] = torch.eye(4, device=x.device, dtype=x.dtype)
    return a


class Linear(nn.Module):
    """One separate affine map per fold, identical seed and no parameter sharing."""

    def __init__(self, b, n, m, zero=False, source=None):
        super().__init__()
        l = source if source is not None else nn.Linear(n, m)
        self.w = nn.Parameter(l.weight.detach().T.contiguous().repeat(b, 1, 1))
        self.b = nn.Parameter(l.bias.detach().repeat(b, 1, 1))
        if zero:
            nn.init.zeros_(self.w)
            nn.init.zeros_(self.b)

    def forward(self, x):
        return torch.baddbmm(self.b, x.reshape(len(x), -1, x.shape[-1]), self.w).view(
            *x.shape[:-1], -1
        )


def mlp(b, n, w, m):
    return nn.Sequential(
        Linear(b, n, w),
        nn.SiLU(),
        Linear(b, w, w),
        nn.SiLU(),
        Linear(b, w, m, zero=True),
    )


class Adaptive(nn.Module):
    def __init__(self, cfg, b, prior_model, limit):
        super().__init__()
        self.cfg = cfg
        self.b = b
        geo = cfg["kind"] == "G"
        self.register_buffer("cap", limit.view(b, 1, 1, 2, 1))
        offsets = torch.tensor([s * k for k in K for s in (-1, 1)])
        j = torch.arange(15)[:, None] + offsets
        self.register_buffer("valid", (j >= 0) & (j < 15), persistent=False)
        self.register_buffer("links", j.clamp(0, 14), persistent=False)
        self.register_buffer(
            "anchor", torch.arange(15).ne(0).view(1, 1, 15, 1), persistent=False
        )
        self.register_buffer(
            "unit", torch.tensor([0.1] * 3 + [math.radians(5)] * 3), persistent=False
        )
        self.register_buffer(
            "mask",
            torch.tensor(
                [float(cfg["task"] != "rot")] * 3 + [float(cfg["task"] != "trans")] * 3
            ),
            persistent=False,
        )
        self.register_buffer("center", prior_model.normalizer.center.clone())
        self.register_buffer("scale", prior_model.normalizer.scale.clone())
        n = 96 if geo else 304
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(401)
            if cfg["task"] == "split":
                self.tower_t = mlp(b, n, 35, 3)
                self.tower_r = mlp(b, n, 35, 3)
            else:
                width = (131 if cfg["gate"] else 112) if geo else 64
                self.head = mlp(
                    b, n, width, 3 if cfg["task"] in ("rot", "trans") else 6
                )
            if cfg["gate"]:
                self.gates = nn.Sequential(
                    Linear(b, n + 4 + 8 * (cfg["gate"] == 3), 32),
                    nn.SiLU(),
                    Linear(b, 32, 1 if cfg["gate"] == 1 else 2),
                )
        if not geo:
            self.register_buffer("basis", prior_model.gauge().detach())
            if cfg["prior"] == "tune":
                self.encoder = nn.Sequential(
                    *[
                        (
                            Linear(b, 0, 0, source=l)
                            if isinstance(l, nn.Linear)
                            else nn.SiLU()
                        )
                        for l in prior_model.encoder
                    ]
                )
            else:
                self.encoder = prior_model.encoder

    def constants(self, x, vis):
        # Relative predictions only. x [fold,trajectory,15,4,4].
        t = x[..., :3, 3] / self.scale
        r = x[..., :3, :3]
        coords = torch.cat([t, r.flatten(-2)], -1)
        a = x.unsqueeze(-3)
        b = x[:, :, self.links]
        raw = se3_log(inverse(a) @ b)
        body = torch.cat([raw[..., :3] / self.scale, raw[..., 3:]], -1)
        # In the D1 chart Q_i=Trans(center) X_i. Conjugation by the D1
        # normalizer cancels center, leaving (R_j R_i^T, (u_j-Ru_i)/s).
        h = b @ inverse(a)
        trans = h[..., :3, 3] / self.scale
        motion = torch.cat(
            [torch.cat([h[..., :3, :3], trans[..., None]], -1), h[..., 3:4, :]], -2
        )
        diff = t[:, :, 1:] - t[:, :, :-1]
        v = torch.cat([torch.zeros_like(diff[:, :, :1]), diff], 2)
        prev = torch.cat([torch.zeros_like(v[:, :, :1]), v[:, :, :-1]], 2)
        ang = length(raw[..., 0, 3:])
        kinematic = torch.stack(
            [
                length(v),
                ang,
                length(v - prev),
                (v * prev).sum(-1) / (length(v) * length(prev)).clamp_min(1e-8),
            ],
            -1,
        )
        return coords, body, motion, kinematic, vis

    def features(self, constants):
        coords, body, h, kin, vis = constants
        edge = [body]
        parts = [coords]
        if self.cfg["kind"] != "G":
            z = self.encoder(coords) @ self.basis.T
            parts.append(z)
            if self.cfg["kind"] == "D":
                v = (z @ self.basis).reshape(*z.shape[:-1], 4, 4)
                moved = (v.unsqueeze(-3) @ h.transpose(-2, -1)).flatten(
                    -2
                ) @ self.basis.T
            else:
                moved = z.unsqueeze(-2)
            edge.append(moved - z[:, :, self.links])
        edge.append(torch.ones_like(body[..., :1]))
        parts.append(
            torch.cat(edge, -1)
            .masked_fill(~self.valid[None, None, ..., None], 0)
            .flatten(-2)
        )
        feat = torch.cat(parts, -1)
        extra = [kin] + ([vis] if self.cfg["gate"] == 3 else [])
        return feat, torch.cat([feat, *extra], -1)

    def prepare(self, x, vis):
        fixed = self.constants(x, vis)
        return fixed if self.cfg["prior"] == "tune" else self.features(fixed)

    def forward(self, inputs):
        feat, gate = self.features(inputs) if self.cfg["prior"] == "tune" else inputs
        if self.cfg["task"] == "split":
            raw = torch.cat([self.tower_t(feat), self.tower_r(feat)], -1)
        else:
            raw = self.head(feat)
            if self.cfg["task"] in ("rot", "trans"):
                raw = torch.cat([raw, raw], -1)
        g = (
            self.gates(gate).sigmoid().expand(*feat.shape[:-1], 2)
            if self.cfg["gate"]
            else torch.ones_like(feat[..., :2])
        )
        v = (raw * self.unit * self.mask).reshape(*raw.shape[:-1], 2, 3)
        if self.cfg["cap"] != "none":
            a = length(v).unsqueeze(-1) / self.cap
            v = v * (a.tanh() / a)
        delta = (v * g.unsqueeze(-1)).flatten(-2) * self.anchor
        return delta, g

    def output(self, cameras, vis):
        x = chart(cameras.double()).float()
        delta, g = self(self.prepare(x, vis))
        out = cameras.double() @ se3_exp(delta.double())
        return out, delta, g

    def counts(self):
        counts = {}
        for name, mod in self.named_children():
            counts[name] = sum(
                p.numel() // (self.b if p.requires_grad else 1)
                for p in mod.parameters()
            )
        fixed = counts.get("encoder", 0) if self.cfg["prior"] != "tune" else 0
        return dict(
            params=sum(counts.values()),
            trainable=sum(counts.values()) - fixed,
            frozen=fixed,
            modules=counts,
            stored_basis=self.cfg["kind"] != "G",
        )
