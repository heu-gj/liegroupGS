import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/data1/users/zhangqun/projects/LiePoseGS')
SIX = ROOT / '6dof'
DATA = SIX / 'data/processed/replica_office0_6dof_v2'
OUT = SIX / 'outputs/rgbd_se3_pose_graph_pilot_v1'
SCRIPT = SIX / 'scripts/rgbd_se3_pose_graph_pilot_v1'

import sys
sys.path.insert(0, str(SIX))
from src.cameras.se3 import se3_exp, se3_log, inverse, relative_pose, update_pose, rotation_geodesic


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def native(value):
    if isinstance(value, dict):
        return {str(k): native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [native(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return native(value.detach().cpu().numpy())
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, value, exclusive=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x' if exclusive else 'w') as f:
        json.dump(native(value), f, indent=2, allow_nan=False)
        f.write('\n')


def write_csv(path, rows, exclusive=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [native(r) for r in rows]
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('x' if exclusive else 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def np_exp(xi):
    x = torch.as_tensor(np.asarray(xi), dtype=torch.float64)
    return se3_exp(x).detach().cpu().numpy()


def np_log(T):
    x = torch.as_tensor(np.asarray(T), dtype=torch.float64)
    return se3_log(x).detach().cpu().numpy()


def np_inv(T):
    x = torch.as_tensor(np.asarray(T), dtype=torch.float64)
    return inverse(x).detach().cpu().numpy()


def np_relative(a, b):
    aa = torch.as_tensor(np.asarray(a), dtype=torch.float64)
    bb = torch.as_tensor(np.asarray(b), dtype=torch.float64)
    return relative_pose(aa, bb).detach().cpu().numpy()


def rot_error_deg(a, b):
    aa = torch.as_tensor(np.asarray(a), dtype=torch.float64)
    bb = torch.as_tensor(np.asarray(b), dtype=torch.float64)
    return rotation_geodesic(aa, bb).detach().cpu().numpy() * 180.0 / math.pi


def distribution(values):
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        return {'count': 0}
    return {
        'count': int(x.size), 'mean': float(x.mean()), 'median': float(np.median(x)),
        'rmse': float(np.sqrt(np.mean(x * x))), 'std': float(x.std()),
        'min': float(x.min()), 'p10': float(np.quantile(x, .1)),
        'p90': float(np.quantile(x, .9)), 'max': float(x.max())
    }


def pose_error_rows(pred_world, gt_world):
    dt = pred_world[:, :3, 3] - gt_world[:, :3, 3]
    t = np.linalg.norm(dt, axis=1)
    r = rot_error_deg(gt_world[:, :3, :3], pred_world[:, :3, :3])
    return dt, t, r
