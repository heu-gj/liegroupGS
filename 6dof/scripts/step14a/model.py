"""Step14A. Batched c2w trajectories, shared right-local correction interface.

B1 starts from the same D1 encoder and decoder as the structured arms. The
initial orthogonal basis is folded once into the encoder's last linear map,
so its initial embeddings match D1. It subsequently uses *only* an ordinary
residual MLP for motion prediction. There is no latent group action or gauge
parameter in B1. This controls for the initial representation but does not
test a prior trained from scratch without historical geometric supervision.

B2 and B3 share the full forward graph, including the six-span context.
Their ablation changes only the horizons supervised during correction training.
"""
import copy
import math

import torch
from torch import nn

from src.cameras.se3 import inverse, se3_exp, se3_log, so3_log
from src.se3_deeplie_v1.losses import representation_terms
from src.se3_deeplie_v1.representation import relative_left, relative_right


FRAMES = 15
HORIZONS = (1, 2, 3, 5, 8, 10)


class MLPPrior(nn.Module):
    def __init__(self, d1):
        super().__init__()
        self.normalizer = copy.deepcopy(d1.normalizer)
        self.encoder = copy.deepcopy(d1.encoder)
        self.decoder = copy.deepcopy(d1.decoder)
        self.latent_dim = 16
        with torch.no_grad():
            basis = d1.gauge()
            last = self.encoder[-1]
            last.weight.copy_(basis @ last.weight)
            last.bias.copy_(basis @ last.bias)
        self.motion = nn.Sequential(nn.Linear(22, 16), nn.SiLU(), nn.Linear(16, 16))

    def forward(self, poses):
        return self.encoder(self.normalizer.features(poses))

    def decode(self, z):
        return self.decoder(z)

    def predict(self, z, body):
        return z + self.motion(torch.cat((z, body), dim=-1))


class PoseCorrectionHead(nn.Sequential):
    """Pose features, latent and twelve ordered [motion, residual, valid] slots."""
    def __init__(self):
        dim = 12 + 16 + 2 * len(HORIZONS) * (6 + 16 + 1)
        super().__init__(
            nn.Linear(dim, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 6)
        )


class Corrector(nn.Module):
    def __init__(self, method, d1, translation_scale=0.05, rotation_scale=math.radians(5)):
        super().__init__()
        if method not in ("B1", "B2", "B3"):
            raise ValueError("B0 is the unchanged input, the learned arms are B1, B2, B3")
        if d1.kind != "C" or d1.latent_dim != 16 or d1.parameter_counts()["total"] != 11985:
            raise ValueError("Expected Step12A D1 (kind C, 16D, 11985 parameters)")
        if not all(math.isfinite(s) and s > 0 for s in (translation_scale, rotation_scale)):
            raise ValueError("Correction scales must be finite and positive")
        self.method = method
        self.horizons = (1,) if method == "B2" else HORIZONS
        # Initialize before the arm-specific motion MLP to pair the head RNG.
        self.head = PoseCorrectionHead()
        self.prior = MLPPrior(d1) if method == "B1" else copy.deepcopy(d1)
        self.register_buffer("units", torch.tensor([translation_scale] * 3 + [rotation_scale] * 3))
        offsets = torch.tensor([sign * k for k in HORIZONS for sign in (-1, 1)])
        links = torch.arange(FRAMES)[:, None] + offsets[None]
        valid = (links >= 0) & (links < FRAMES)
        self.register_buffer("valid", valid, persistent=False)
        self.register_buffer("links", links.clamp(0, FRAMES - 1), persistent=False)
        # Supervise each valid forward pair once, equal weight per horizon.
        starts = torch.cat([torch.arange(FRAMES - k) for k in self.horizons])
        ends = torch.cat([torch.arange(k, FRAMES) for k in self.horizons])
        self.register_buffer("starts", starts, persistent=False)
        self.register_buffer("ends", ends, persistent=False)
        self.to(d1.normalizer.center)

    def chart(self, poses):
        """Place the first camera at the fixed TRAIN centroid, with identity R.

        Q_i = Trans(c) inv(T_0) T_i. Q_i is invariant to a common world-left H.
        D1 then uses its original normalizer unchanged. Applying the same chart
        to the labels gives the correct conjugated left action in latent loss.
        """
        if poses.ndim != 4 or poses.shape[1:] != (FRAMES, 4, 4) or poses.shape[0] == 0:
            raise ValueError("Expected [batch,15,4,4] trajectories")
        q = inverse(poses[:, :1]) @ poses
        center = self.prior.normalizer.center
        top = torch.cat((q[..., :3, :3], q[..., :3, 3:] + center[:, None]), dim=-1)
        return torch.cat((top, q[..., 3:, :]), dim=-2)

    def _body(self, h):
        log = se3_log(h)
        return torch.cat((log[..., :3] / self.prior.normalizer.scale, log[..., 3:]), -1)

    def _predict(self, a, b, za, body):
        if self.method == "B1":
            return self.prior.predict(za, body)
        return self.prior.action(relative_left(a, b), za)

    def forward(self, poses):
        """RGB-derived poses only. No labels, scale fitting or cross-track context."""
        q = self.chart(poses)
        z = self.prior(q)
        a, b = q[:, :, None], q[:, self.links]
        body = self._body(relative_right(a, b))
        zj = z[:, self.links]
        residual = self._predict(a, b, z[:, :, None].expand_as(zj), body) - zj
        edge = torch.cat((body, residual, torch.ones_like(body[..., :1])), dim=-1)
        edge = edge.masked_fill(~self.valid[None, ..., None], 0).flatten(-2)
        features = torch.cat((self.prior.normalizer.features(q), z, edge), dim=-1)
        # Bound each twist component smoothly and lock the reference exactly.
        delta = 4 * self.units * torch.tanh(self.head(features[:, 1:]) / 4)
        corrected = poses[:, 1:] @ se3_exp(delta)
        return (torch.cat((poses[:, :1], corrected), dim=1),
                torch.cat((torch.zeros_like(delta[:, :1]), delta), dim=1))

    def _balanced(self, values):
        sizes = [FRAMES - k for k in self.horizons]
        return torch.stack([v.mean() for v in values.split(sizes, dim=1)]).mean()

    def losses(self, poses, gt):
        """Unweighted differentiable terms. The caller calibrates on TRAIN only."""
        if poses.shape != gt.shape:
            raise ValueError("Mismatched prediction and label trajectories")
        corrected, delta = self(poses)
        x, y = self.chart(corrected), self.chart(gt.detach())
        dr = so3_log(y[:, 1:, :3, :3].transpose(-1, -2) @ x[:, 1:, :3, :3])
        dt = x[:, 1:, :3, 3] - y[:, 1:, :3, 3]
        pose = (torch.cat((dt, dr), -1) / self.units).square().sum(-1).mean()
        corr = (delta[:, 1:] / self.units).square().sum(-1).mean()
        i, j = self.starts, self.ends
        h_ref = relative_right(y[:, i], y[:, j])
        h_hat = relative_right(x[:, i], x[:, j])
        errors = se3_log(inverse(h_ref) @ h_hat)
        motion = self._balanced((errors / self.units).square().sum(-1))
        z = self.prior(x)
        body = self._body(h_ref) if self.method == "B1" else None
        prediction = self._predict(y[:, i], y[:, j], z[:, i], body)
        latent = self._balanced((prediction - z[:, j]).square().mean(-1))
        # Keep the original adjacent reconstruction, metric and variance terms
        # on a clean TRAIN anchor independent of trainable pose corrections.
        # Discard the helper's weighted total. Return each raw term separately.
        weights = dict(reconstruction=1., metric=1., variance_floor=1.)
        _, parts, _, _ = representation_terms(
            self.prior, y[:, :-1].reshape(-1, 4, 4), y[:, 1:].reshape(-1, 4, 4),
            weights, variance_floor=0.01,
        )
        return dict(pose=pose, motion=motion, latent=latent, corr=corr,
                    **{key: parts[key] for key in weights})
