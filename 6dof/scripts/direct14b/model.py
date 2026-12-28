"""Direct pose refinement. Fixed D1 chart only. No per-path rescaling."""

import copy
import torch
from torch import nn
from step14a.model import (
    Corrector,
    HORIZONS,
    relative_right,
    inverse,
    se3_exp,
    so3_log,
    se3_log,
)
from step14b.paired import BASE, _set_single_span

ARMS = (
    ["U-G1", "U-G6"]
    + [f"{s}-{a}" for s in "URL" for a in BASE]
    + ["U-M1-H0", "U-D1-H0"]
)


class Geometry(nn.Module):
    def __init__(self, d1):
        super().__init__()
        self.normalizer = copy.deepcopy(d1.normalizer)


class Direct(Corrector):
    def __init__(self, name, d1):
        assert name in ARMS
        arm = name.split("-")[1]
        super().__init__(BASE.get(arm, "B3"), d1)
        self.name = name
        self.geo = arm.startswith("G")
        self.h0 = name.endswith("H0")
        if self.geo:
            self.prior = Geometry(d1)
            # Match active capacity (~30k) without latent inputs.
            self.head = nn.Sequential(
                nn.Linear(96, 130),
                nn.SiLU(),
                nn.Linear(130, 130),
                nn.SiLU(),
                nn.Linear(130, 6),
            )
            self.method = arm
        if arm.endswith("1"):
            _set_single_span(self, 1)
        assert self.horizons == ((1,) if arm.endswith("1") else HORIZONS)

    def twist(self, raw):
        bounded = 4 * self.units * torch.tanh(raw / 4)
        return (
            bounded
            if self.h0
            else torch.cat((self.units[:3] * raw[..., :3], bounded[..., 3:]), -1)
        )

    def forward(self, poses):
        if self.h0:
            return super().forward(poses)
        q = self.chart(poses)
        a, b = q[:, :, None], q[:, self.links]
        body = self._body(relative_right(a, b))
        pieces = [self.prior.normalizer.features(q)]
        edge = [body]
        if not self.geo:
            z = self.prior(q)
            pieces.append(z)
            zj = z[:, self.links]
            edge.append(self._predict(a, b, z[:, :, None].expand_as(zj), body) - zj)
        edge.append(torch.ones_like(body[..., :1]))
        pieces.append(
            torch.cat(edge, -1).masked_fill(~self.valid[None, ..., None], 0).flatten(-2)
        )
        delta = self.twist(self.head(torch.cat(pieces, -1)[:, 1:]))
        return torch.cat((poses[:, :1], poses[:, 1:] @ se3_exp(delta)), 1), torch.cat(
            (torch.zeros_like(delta[:, :1]), delta), 1
        )

    def losses(self, poses, gt):
        if not self.geo:
            return super().losses(poses, gt)
        pred, d = self(poses)
        x, y = self.chart(pred), self.chart(gt.detach())
        dt = x[:, 1:, :3, 3] - y[:, 1:, :3, 3]
        dr = so3_log(y[:, 1:, :3, :3].transpose(-1, -2) @ x[:, 1:, :3, :3])
        i, j = self.starts, self.ends
        e = se3_log(
            inverse(relative_right(y[:, i], y[:, j])) @ relative_right(x[:, i], x[:, j])
        )
        return dict(
            pose=(torch.cat((dt, dr), -1) / self.units).square().sum(-1).mean(),
            motion=self._balanced((e / self.units).square().sum(-1)),
            corr=(d[:, 1:] / self.units).square().sum(-1).mean(),
        )


# Adapted from Step14A. G checks the physical feature Jacobian.
def geometry(model, x):
    """Encoder differential in physical body coordinates at every corrected TRAIN pose."""
    with torch.no_grad():
        pred, delta = model(x)
        q = model.chart(pred).reshape(-1, 4, 4).double().cpu()
        prior = copy.deepcopy(model.prior).cpu().double().eval().requires_grad_(False)
        encode_pose = prior.normalizer.features if model.geo else prior
        z = encode_pose(q)
        centered = z - z.mean(0)
        spec = torch.linalg.svdvals(centered).square() / len(q)
        p = spec / spec.sum().clamp_min(1e-30)
        rank = torch.exp(-(p * p.clamp_min(1e-30).log()).sum())
        numeric = (
            torch.isfinite(pred).all()
            and torch.isfinite(delta).all()
            and torch.equal(pred[:, 0], x[:, 0])
            and (delta[..., 3:].abs() <= 4 * model.units[3:]).all()
            and (not model.h0 or (delta.abs() <= 4 * model.units).all())
        )
        result = dict(
            train_frames=len(q),
            latent_rms=float(spec.sum().sqrt()),
            effective_rank=float(rank),
            max_translation_twist_m=float(delta[..., :3].norm(dim=-1).max()),
            max_rotation_twist_rad=float(delta[..., 3:].norm(dim=-1).max()),
            finite_anchor_and_limits=bool(numeric),
            noncollapsed=bool(spec.sum() >= 1e-4 and rank > 1.05),
        )
        if model.geo:
            for key in ("latent_rms", "noncollapsed", "effective_rank"):
                del result[key]
        elif model.method != "B1":
            a, b, c = q.reshape(-1, 15, 4, 4)[:, (0, 4, 14)].unbind(1)
            g, h = b @ inverse(a), c @ inverse(b)
            M = prior.motion_matrix
            e = (M(h @ g) - M(h) @ M(g)).abs().max()
            result.update(composition_max_abs=float(e), group_passed=bool(e < 1e-8))

    # Each encoder output depends on just one input. Six JVPs give N independent 16x6 Jacobians.
    def encode(step):
        return encode_pose(q @ se3_exp(step))

    eps = 1e-5
    diff, fd = [], []
    for axis in torch.eye(6, dtype=q.dtype):
        diff.append(
            torch.autograd.functional.jvp(encode, torch.zeros_like(axis), axis)[1]
        )
        fd.append((encode(eps * axis) - encode(-eps * axis)) / (2 * eps))
    jac = torch.stack(diff, -1)
    err = (jac - torch.stack(fd, -1)).abs().max()
    sv = torch.linalg.svdvals(jac)
    ranks = (sv > sv[:, :1] * 1e-6).sum(1)
    result.update(
        min_rank=int(ranks.min()),
        min_singular_value=float(sv.min()),
        fd_max_abs=float(err),
        jacobian_passed=bool(ranks.min() == 6 and err < 1e-6),
    )
    return result
