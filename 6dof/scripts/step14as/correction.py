"""Step14A-S paired correction after the TRAIN-only scale decision.

Metric mode receives out-of-fold TRAIN inputs and uses the Step14A 6DoF model.
Rotation mode learns only a right-local SO(3) increment. Camera centres provide
dimensionless context. Its supervision depends on TRAIN rotations only.
"""
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.cameras.se3 import so3_log
from src.se3_deeplie_v1.losses import representation_terms
from src.se3_deeplie_v1.representation import relative_right
from step14a import assets, train
from step14a.assets import CELL, SEED, digest, read, require, sha, write
from step14a.metrics import checked
from step14a.model import Corrector, FRAMES, HORIZONS


class _RotationProjection(nn.Linear):
    """Exactly three trainable outputs. Zero padding uses the existing twist API."""
    def forward(self, features):
        return F.pad(super().forward(features), (3, 0))


class RotationCorrector(Corrector):
    def __init__(self, method, d1):
        super().__init__(method, d1)
        old = self.head[-1]
        projection = _RotationProjection(old.in_features, 3).to(old.weight)
        # Copy the paired RNG draw. B1's motion MLP consumes extra RNG.
        with torch.no_grad():
            projection.weight.copy_(old.weight[3:])
            projection.bias.copy_(old.bias[3:])
        self.head[-1] = projection

    def chart(self, poses):
        """Canonical camera axes and unit RMS displacement from the first centre.

        Re-embed the dimensionless positions into D1's fixed affine chart.
        Its normalizer maps them back to exactly the input trajectory shape.
        """
        require(poses.ndim == 4 and poses.shape[1:] == (FRAMES, 4, 4) and len(poses) > 0,
                "Expected [batch,15,4,4] trajectories")
        r0t = poses[:, :1, :3, :3].transpose(-1, -2)
        r = r0t @ poses[..., :3, :3]
        p = r0t @ (poses[..., :3, 3:] - poses[:, :1, :3, 3:])
        radius = torch.linalg.vector_norm(p, dim=(1, 2, 3), keepdim=True) / FRAMES**.5
        shape = p / torch.where(radius > 0, radius, torch.ones_like(radius))
        norm = self.prior.normalizer
        top = torch.cat((r, shape * norm.scale + norm.center[:, None]), dim=-1)
        return torch.cat((top, poses[..., 3:, :]), dim=-2)

    def losses(self, poses, gt):
        """Rotation supervision plus normalized geometric and latent anchors.

        The two references share the same detached, input-only trajectory shape.
        Neither the absolute nor relative orientation loss includes translation.
        """
        require(poses.shape == gt.shape, "Mismatched labels")
        corrected, delta = self(poses)
        x = self.chart(corrected)
        y = x.detach().clone()
        r = gt[..., :3, :3].detach()
        y[..., :3, :3] = r[:, :1].transpose(-1, -2) @ r
        units = self.units[3:]

        def squared(a, b):
            dr = so3_log(a[..., :3, :3].transpose(-1, -2) @ b[..., :3, :3])
            return (dr / units).square().sum(-1)

        pose = squared(y[:, 1:], x[:, 1:]).mean()
        corr = (delta[:, 1:, 3:] / units).square().sum(-1).mean()
        i, j = self.starts, self.ends
        ref = relative_right(y[:, i], y[:, j])
        motion = self._balanced(squared(ref, relative_right(x[:, i], x[:, j])))
        z = self.prior(x)
        body = self._body(ref) if self.method == "B1" else None
        expected = self._predict(y[:, i], y[:, j], z[:, i], body)
        latent = self._balanced((expected - z[:, j]).square().mean(-1))
        keys = dict(reconstruction=1., metric=1., variance_floor=1.)
        _, parts, _, _ = representation_terms(
            self.prior, y[:, :-1].reshape(-1, 4, 4), y[:, 1:].reshape(-1, 4, 4),
            keys, variance_floor=.01)
        return dict(pose=pose, motion=motion, latent=latent, corr=corr,
                    **{key: parts[key] for key in keys})


def _model_class(mode):
    require(mode in ("metric", "rotation"), "Unknown scale decision")
    return Corrector if mode == "metric" else RotationCorrector


def _check_train(inputs, targets):
    split = Path(__file__).resolve().parents[2] / "results" / assets.SPLIT
    require(sha(split) == assets.LOCK, "Frozen Step9 split changed")
    ids = set(read(split)["scenes"][assets.SCENE]["split"]["train"])
    require(len(ids) == 14 and set(inputs) == set(targets) == ids,
            "Expected all and only the 14 office_2 TRAIN trajectories")
    for name in ids:
        checked(inputs[name])
        checked(targets[name])


def _protocol(mode):
    rotation = mode == "rotation"
    return dict(
        cell=CELL, mode=mode, seed=SEED, smoke_steps=train.SMOKE, pilot_steps=train.PILOT,
        optimizer="fresh Adam per arm and phase", lr=train.LR, clip=train.CLIP,
        batch=train.BATCH, paired_schedule=True, split="TRAIN", tf32=False,
        initialization="Same verified D1, pilot restarts from D1 after all smoke gates",
        labels="TRAIN rotations only" if rotation else "TRAIN c2w",
        inputs=("First-camera coordinates, unit RMS radius about frame 0 over all 15 frames, "
                "static paths use zero shape" if rotation else "TRAIN out-of-fold calibrated poses"),
        update="R @ Exp(phi), t unchanged" if rotation else "T @ Exp([rho,phi])",
        twist_units=dict(rotation_deg=5, translation_m=None if rotation else .05),
        B1="D1 encoder with basis folded in, residual motion MLP, no explicit group action",
        B2="D1 latent group action with k=1 motion and latent losses",
        B3="D1 latent group action with balanced multi-horizon losses",
        context_horizons=list(HORIZONS), motion_and_latent_horizons=dict(
            B1=list(HORIZONS), B2=[1], B3=list(HORIZONS)),
        supervised_terms=("SO(3) geodesic pose and relative motion, rotation correction norm"
                          if rotation else "Translation and SO(3) geodesic pose, SE(3) motion, twist norm"),
        geometry_terms="Latent prediction, reconstruction, embedding metric and variance floor .01",
        geometry_targets=("Input trajectory shape with TRAIN orientations" if rotation else "TRAIN poses"),
        calibration="Initial full TRAIN gradients per arm. Inactive hinge shares metric coefficient",
        jacobian="Rank of the D1 chart encoder differential, independent of correction head dimension")


def _reload(d1, pilot, folder, device, mode):
    create = _model_class(mode)
    models = {}
    require(pilot["passed"] and pilot["identity"]["mode"] == mode, "Invalid pilot")
    for arm in train.ARMS:
        row = pilot["arms"][arm]
        ck = folder / row["checkpoint"]
        require(sha(ck) == row["sha256"], f"Corrupt pilot checkpoint for {arm}")
        state = torch.load(ck, map_location="cpu", weights_only=True)
        require(state["identity"] == pilot["identity"] and state["step"] == train.PILOT
                and state["method"] == arm, "Wrong pilot checkpoint identity")
        model = create(arm, d1)
        model.load_state_dict(state["model"], strict=True)
        require(digest(model.state_dict()) == row["model_sha256"], "Frozen reload mismatch")
        models[arm] = model.eval().requires_grad_(False).to(device)
    return models


def train_and_freeze(d1, train_input, train_gt, out, work, device, mode):
    """Fit the selected mode without VAL inputs and return strictly reloaded models."""
    create = _model_class(mode)
    _check_train(train_input, train_gt)
    out = Path(out)
    folder = Path(work) / "checkpoints" / mode
    folder.mkdir(parents=True, exist_ok=True)
    require(not any(folder.iterdir()), "Choose a fresh work directory for this mode")
    x, y = train.tensor(train_input, device), train.tensor(train_gt, device)
    if mode == "rotation":
        y[..., :3, 3] = 0  # Drop GT camera centres even from the supervision tensor digest.
    rng = np.random.default_rng(SEED)
    ids = np.stack([rng.choice(len(x), train.BATCH, replace=False)
                    for _ in range(train.PILOT)]).astype("<i8")
    schedule = torch.from_numpy(ids).to(device)
    np.save(folder / "train_schedule.npy", ids)
    identity = dict(experiment="step14as", cell=CELL, mode=mode, d1_state_sha256=digest(d1.state_dict()),
                    train_schedule_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
                    train_paths=sorted(train_input), train_tensor_sha256=digest({"x": x, "y": y}))
    protocol = _protocol(mode)
    write(out / "correction_protocol.json", protocol)
    manifest = dict(identity=identity, phases={}, frozen=False)
    for phase, n in (("smoke", train.SMOKE), ("pilot", train.PILOT)):
        info = dict(identity=identity, passed=False, arms={})
        for arm in train.ARMS:
            torch.manual_seed(SEED)
            model = create(arm, d1).to(device)
            calibration = train.calibrate(model, x, y)
            # Reuse Step14A's optimizer, gradient checks, Jacobian and group checks.
            row = train._run_arm(model, x, y, schedule[:n], calibration, phase, folder,
                                 out / f"{arm}_{phase}_training.csv", identity)
            row["parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
            if mode == "rotation":
                eq, geo = row["equivariance"], row["geometry"]
                eq["max_translation_native"] = eq.pop("max_translation_m")
                geo["max_translation_twist_native"] = geo.pop("max_translation_twist_m")
                row["gates"]["zero_translation"] = geo["max_translation_twist_native"] == 0
                row["passed"] = all(row["gates"].values())
            info["arms"][arm] = row
            write(out / f"{phase}_metrics.json", info)
            require(row["passed"], f"{phase}/{arm} failed gates: {row['gates']}")
        require(len({v["head_initial_sha256"] for v in info["arms"].values()}) == 1,
                "Unpaired correction heads")
        info["passed"] = True
        write(out / f"{phase}_metrics.json", info)
        manifest["phases"][phase] = {
            arm: {k: row[k] for k in ("checkpoint", "sha256", "model_sha256")}
            for arm, row in info["arms"].items()}
        write(out / "correction_checkpoint_manifest.json", manifest)
    models = _reload(d1, info, folder, device, mode)
    manifest["frozen"] = True
    write(out / "correction_checkpoint_manifest.json", manifest)
    return models


@torch.inference_mode()
def predict(models, paths, device, mode):
    """Run on unlabeled poses only. B0 is the shared, uncorrected input."""
    create = _model_class(mode)
    require(set(models) == set(train.ARMS) and all(type(m) is create for m in models.values()),
            "Correction models do not match the requested mode")
    require(bool(paths), "No input trajectories")
    for value in paths.values():
        checked(value)
    preds, checks = train.predict(models, paths, device)
    if mode == "rotation":
        x = train.tensor(paths, device)
        for arm, model in models.items():
            eq = checks[arm]
            eq["max_translation_native"] = eq.pop("max_translation_m")
            y, delta = model(x)
            require(torch.equal(y[..., :3, 3], x[..., :3, 3]) and not delta[..., :3].count_nonzero(),
                    f"Translation changed in {arm}")
            # Verify independence from the unknown positive scale, per trajectory.
            deviations = []
            for factor in (.25, 4.):
                scaled = x.clone()
                scaled[..., :3, 3] *= factor
                deviations.append((model(scaled)[1] - delta).abs().max())
            error = float(torch.stack(deviations).max())
            eq.update(max_rescaled_delta_rad=error, scale_factors=[.25, 4.], translation_unchanged=True)
            require(error <= eq["tolerance"], f"Scale invariance failed for {arm}")
            for name, source in paths.items():
                # Keep the original precision of locked coordinates on export.
                restored = np.asarray(source).copy()
                restored[1:, :3, :3] = preds[arm][name][1:, :3, :3]
                preds[arm][name] = restored
    return preds, checks
