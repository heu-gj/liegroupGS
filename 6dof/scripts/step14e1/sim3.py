"""One scene-wide similarity. C2W rotations have no scale component."""

from dataclasses import dataclass

import numpy as np

from step14a.metrics import errors


@dataclass(frozen=True)
class Similarity:
    scale: float
    rotation: np.ndarray
    translation: np.ndarray

    def __post_init__(self):
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Similarity scale must be positive")
        if self.rotation.shape != (3, 3) or self.translation.shape != (3,):
            raise ValueError("Expected a 3x3 rotation and a 3-vector")
        if not np.isfinite(self.translation).all() or not np.allclose(
            self.rotation.T @ self.rotation, np.eye(3), atol=1e-7
        ) or not np.isclose(np.linalg.det(self.rotation), 1.0):
            raise ValueError("Nonfinite translation or improper rotation")

    def points(self, xyz):
        return self.scale * np.asarray(xyz, dtype=float) @ self.rotation.T + self.translation

    def poses(self, c2w):
        """Rotate the basis; scale, rotate and translate the optical centre."""
        result = np.array(c2w, dtype=float, copy=True)
        result[..., :3, :3] = self.rotation @ result[..., :3, :3]
        result[..., :3, 3] = self.points(result[..., :3, 3])
        return result

    def inverse(self):
        return Similarity(1 / self.scale, self.rotation.T, -self.rotation.T @ self.translation / self.scale)

    def as_dict(self):
        return dict(scale=float(self.scale), rotation=self.rotation.tolist(), translation=self.translation.tolist())


def fit(source_xyz, target_xyz):
    """Umeyama minimum-squared-error similarity from source points to target points."""
    x, y = (np.asarray(arr, dtype=float) for arr in (source_xyz, target_xyz))
    if x.shape != y.shape or x.ndim != 2 or x.shape[1] != 3 or len(x) < 3:
        raise ValueError("Expected corresponding Nx3 centre arrays")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Nonfinite camera centres")
    a, b = x - x.mean(axis=0), y - y.mean(axis=0)
    u, singular, vt = np.linalg.svd(b.T @ a / len(x))
    signs = np.array([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    if singular[1] + signs[2] * singular[2] <= 1e-12 * singular[0]:
        raise ValueError("Ambiguous rotation fit for degenerate camera centres")
    rotation = (u * signs) @ vt
    scale = float((singular @ signs) / np.mean(np.sum(a**2, axis=1)))
    offset = y.mean(axis=0) - scale * rotation @ x.mean(axis=0)
    return Similarity(scale, rotation, offset)


def _rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def pose_metrics(pred_c2w, gt_c2w, tracks):
    """Absolute and within-track errors, using the input gauge with no additional fitting."""
    p, g = (np.asarray(x, dtype=float) for x in (pred_c2w, gt_c2w))
    tracks = np.asarray(tracks)
    if p.shape != g.shape or p.shape != (len(tracks), 4, 4) or tracks.ndim != 1:
        raise ValueError("Expected aligned TRAIN C2W stacks and one trajectory ID per frame")
    groups = [np.flatnonzero(tracks == key) for key in np.unique(tracks)]
    anchors = np.array([i[0] for i in groups])
    t, r = errors(g, p)
    out = dict(
        ate=_rms(t), t_rmse=_rms(t), rot_rmse=_rms(r),
        anchor_t=_rms(t[anchors]), anchor_r=_rms(r[anchors]),
    )
    for lag in (0, 1, 5, 10):
        if lag == 0:
            i = np.concatenate([np.full_like(seq, seq[0]) for seq in groups])
            j = np.concatenate(groups)
            prefix = "local"
        else:
            i = np.concatenate([seq[:-lag] for seq in groups])
            j = np.concatenate([seq[lag:] for seq in groups])
            prefix = f"rpe{lag}"
            out[f"{prefix}_pairs"] = len(i)
        if len(i):
            dt, dr = errors(*(np.linalg.inv(cam[i]) @ cam[j] for cam in (g, p)))
            out[f"{prefix}_t"], out[f"{prefix}_r"] = _rms(dt), _rms(dr)
        else:
            out[f"{prefix}_t"], out[f"{prefix}_r"] = None, None
    return out
