"""Frozen encoder pullback in scaled, right-local SE(3) coordinates."""
import math
import time

import numpy as np
import torch

from run_po3dgs_6dof import retract_pose
from src.cameras.se3 import inverse, se3_exp, se3_log

SCALE = [0.05] * 3 + [math.pi / 36] * 3
DAMPING = 0.1
BETA = 0.9
REFRESH = 25
FD_STEPS = (1e-2, 3e-3, 1e-3)


def right_jacobian(model, poses):
    scale = poses.new_tensor(SCALE)
    with torch.enable_grad():
        u = poses.new_zeros((len(poses), 6), requires_grad=True)
        latent = model(poses @ se3_exp(scale * u))
        # Individual cameras are independent along the batch axis. Sum that axis
        # to obtain each camera block in one batched reverse-mode evaluation.
        eye = torch.eye(latent.shape[-1], device=latent.device, dtype=latent.dtype)
        (j,) = torch.autograd.grad(latent.sum(0), u, grad_outputs=eye, is_grads_batched=True)
    return j.transpose(0, 1).detach()


def pullback(model, poses):
    j = right_jacobian(model, poses).double()
    raw = j.mT @ j
    raw = (raw + raw.mT) * 0.5
    trace = raw.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    normalized = 6.0 * raw / (trace[:, None, None] + 1e-8)
    if not (torch.isfinite(j).all() and torch.isfinite(normalized).all()):
        raise ValueError("Nonfinite right-local encoder Jacobian or pullback")
    eig = torch.linalg.eigvalsh(raw)
    normal_eig = torch.linalg.eigvalsh(normalized)
    damped = normalized + DAMPING * torch.eye(6, device=j.device, dtype=j.dtype)
    factor, info = torch.linalg.cholesky_ex(damped)
    if (info != 0).any() or (eig[:, 0] < -1e-10).any():
        raise ValueError("Invalid pullback PSD or damped Cholesky factor")
    singular = torch.linalg.svdvals(j)
    rank = (singular > singular[:, :1] * 1e-7).sum(dim=-1)
    condition = torch.where(eig[:, 0] > 0, eig[:, -1] / eig[:, 0], float("inf"))
    return factor, dict(raw_G=raw, normalized_G=normalized, singular=singular, raw_eig=eig,
                        normalized_eig=normal_eig, rank=rank, raw_trace=trace, condition=condition,
                        normalized_trace=normalized.diagonal(dim1=-2, dim2=-1).sum(-1),
                        damped_condition=(normal_eig[:, -1] + DAMPING) / (normal_eig[:, 0] + DAMPING))


def solve(factor, grad):
    return torch.cholesky_solve(grad.double().unsqueeze(-1), factor).squeeze(-1).to(grad.dtype)


def numerical_audit(model, poses, frame_ids):
    model = model.double()
    poses = poses.double()
    j = right_jacobian(model, poses)
    _, terms = pullback(model, poses)
    axes = torch.diag(poses.new_tensor(SCALE))
    rows = []
    with torch.no_grad():
        fd = {}
        for h in FD_STEPS:
            plus, minus = se3_exp(axes * h), se3_exp(-axes * h)
            fd[h] = (model(poses[:, None] @ plus) - model(poses[:, None] @ minus)).mT / (2 * h)
        left = (model(plus @ poses[:, None]) - model(minus @ poses[:, None])).mT / (2 * h)
        for i, frame_id in enumerate(frame_ids):
            denom = j[i].norm()
            errors = {str(h): float((j[i] - fd[h][i]).norm() / denom) for h in FD_STEPS}
            rows.append(dict(frame_id=frame_id, right_relative_frobenius=errors,
                left_relative_frobenius=float((j[i] - left[i]).norm() / denom),
                singular_values=terms["singular"][i].tolist(), raw_eigenvalues=terms["raw_eig"][i].tolist(),
                normalized_eigenvalues=terms["normalized_eig"][i].tolist(), rank=int(terms["rank"][i]),
                symmetric_max_abs=float((terms["raw_G"][i] - terms["raw_G"][i].T).abs().max()),
                damped_condition=float(terms["damped_condition"][i]), autograd=j[i].tolist(),
                finite_difference={str(h): fd[h][i].tolist() for h in FD_STEPS}))
    model.float()
    return rows


class PoseUpdate:
    def __init__(self, poses, eta=None, encoder=None):
        self.eta = eta
        self.encoder = encoder
        self.scale = poses.new_tensor(SCALE)
        self.velocity = poses.new_zeros((len(poses), 6))
        self.factor = None
        self.refreshes = []

    def refresh(self, pose, step):
        if self.encoder is None or (self.factor is not None and (step - 1) % REFRESH != 0):
            return
        torch.cuda.synchronize(pose.device)
        start = time.perf_counter()
        self.factor, terms = pullback(self.encoder, pose)
        cpu = {key: value.cpu().numpy() for key, value in terms.items()}
        self.refreshes.append(dict(step=step, seconds=time.perf_counter() - start, **cpu))

    @torch.no_grad()
    def step(self, pose, initial, tangent, cfg, adam=None):
        grad = tangent.grad
        if grad is None or not torch.isfinite(grad).all():
            raise ValueError("Nonfinite or absent physical pose gradient")
        gu = grad * self.scale
        before = pose.clone()
        if adam is not None:
            direction = gu
            adam.step()
            requested = tangent.detach().clone()
            requested[:, :3] *= cfg["pose_translation_lr"]
            requested[:, 3:] *= cfg["pose_rotation_lr"]
            requested = requested / self.scale
            restarted = 0
        else:
            direction = gu if self.factor is None else solve(self.factor, gu)
            self.velocity.mul_(BETA).add_(direction, alpha=1 - BETA)
            active = gu.square().sum(-1) > 0
            bad = active & ((gu * self.velocity).sum(-1) <= 0)
            self.velocity[bad] = (1 - BETA) * direction[bad]
            requested = -self.eta * self.velocity
            if ((gu * requested).sum(-1)[active] >= 0).any() or not torch.isfinite(requested).all():
                raise ValueError("Non-descending preconditioned pose proposal")
            restarted = int(bad.sum())
            tangent.copy_(self.scale * requested)
        # Reuse the historical right retraction and accumulated correction caps.
        update_cfg = cfg if adam is not None else dict(cfg, pose_translation_lr=1., pose_rotation_lr=1.)
        retract_pose(pose, initial, tangent, update_cfg)
        actual = se3_log(inverse(before) @ pose)
        current = se3_log(inverse(initial) @ pose)
        direction_norm = direction.norm(dim=-1)
        denom = gu.norm(dim=-1) * direction_norm
        active = denom > 0
        cos = (gu[active] * direction[active]).sum(-1) / denom[active]
        actual_u = actual / self.scale
        proposed_derivative = (gu * requested).sum(-1)
        actual_derivative = (gu * actual_u).sum(-1)
        if not (torch.isfinite(pose).all() and torch.isfinite(actual).all()):
            raise ValueError("Nonfinite pose update")
        return dict(
            pose_grad_u_l2=float(gu.norm()), active_cameras=int(active.sum()),
            preconditioned_gradient_angle_deg=float(torch.rad2deg(torch.acos(cos.clamp(-1., 1.))).mean()) if active.any() else 0.,
            applied_update_angle_deg=angle(gu, -actual_u),
            proposed_step_u_rms=float(requested.square().sum(-1).mean().sqrt()),
            applied_step_u_rms=float(actual_u.square().sum(-1).mean().sqrt()),
            applied_step_translation_max_m=float(actual[:, :3].norm(dim=-1).max()),
            applied_step_rotation_max_deg=float(torch.rad2deg(actual[:, 3:].norm(dim=-1)).max()),
            cumulative_translation_max_m=float(current[:, :3].norm(dim=-1).max()),
            cumulative_rotation_max_deg=float(torch.rad2deg(current[:, 3:].norm(dim=-1)).max()),
            proposed_directional_derivative=float(proposed_derivative.sum()),
            applied_directional_derivative=float(actual_derivative.sum()),
            non_descent_after_cap=int((actual_derivative[active] >= 0).sum()),
            momentum_restarts=restarted,
        )


def angle(a, b):
    denom = a.norm(dim=-1) * b.norm(dim=-1)
    use = denom > 0
    if not use.any():
        return 0.
    cos = (a[use] * b[use]).sum(-1) / denom[use]
    return float(torch.rad2deg(torch.acos(cos.clamp(-1., 1.))).mean())


def save_refreshes(path, rows, frame_ids):
    if rows:
        data = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
        np.savez_compressed(path, frame_ids=frame_ids, **data)
