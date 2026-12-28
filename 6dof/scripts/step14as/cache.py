"""Read one fixed office_2 split from the original frozen RGB inference.

The only model inputs derived here are eight statistics from K, depth and
camera-centre differences. The cache, including the raw poses, stays intact.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from step14a.assets import SCENE, require
from step14a.metrics import checked, relative
from step14a.vggt import to_c2w

SOURCE_COMMIT = "7d05c15ec653344feb3302d4fdb0b6a8677e1f91"
MANIFEST_SHA256 = {
    "train": "ccf734197cac4d8d94ab3032cbaaf5e3a1f1f0d20876897b69945f68988a6a01",
    "val": "2197be6a0066168726648d4207fdd14f316182669b2ba56b628b2f00b31d2004",
}
FEATURE_NAMES = (
    "log_fx_w_median", "log_fy_h_median",
    "log_depth_q25", "log_depth_q50", "log_depth_q75",
    "log_step_q25", "log_step_q50", "log_step_q75",
)
LOG_FLOOR = 1e-8
FEATURE_DEFINITION = dict(
    order=list(FEATURE_NAMES), log="natural", floor_native=LOG_FLOOR,
    focal="median over 15 frames of log(fx/W), log(fy/H), using processed depth dimensions",
    quantiles="log(max(Qp(x), floor_native)), p=0.25, 0.50, 0.75, linear interpolation",
    depth="pool finite positive predicted depth pixels across all 15 frames",
    step="14 Euclidean distances between consecutive raw c2w camera centres",
    inputs=["predicted K", "predicted depth", "adjacent camera centre differences"],
    excluded=["GT", "trajectory ID", "frame ID", "absolute camera locations", "split"],
)


def _checked_json(path, digest):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest, f"SHA-256 mismatch: {path.name}")
    return json.loads(raw)


def verified_manifest(historical: Path, split: str) -> dict:
    """Verify the archived manifest without opening a cache or GT file."""
    require(split in MANIFEST_SHA256, "Expected train or val")
    source = Path(historical) / f"vggt_{split}_pose_manifest.json"
    manifest = _checked_json(source, MANIFEST_SHA256[split])
    require(manifest["split"] == split.upper() and
            len(manifest["paths"]) == {"train": 14, "val": 3}[split], "Wrong archive split")
    return manifest


def _log_quantiles(x):
    q = np.quantile(x, [.25, .5, .75], method="linear")
    return np.log(np.maximum(q, LOG_FLOOR))


def extract_features(c2w: np.ndarray, K: np.ndarray, depth: np.ndarray) -> dict[str, float]:
    """Fixed, unstandardized features. Never fit or pool across trajectories."""
    c2w = checked(c2w)
    require(depth.ndim == 4 and depth.shape[0] == 15 and depth.shape[3] == 1,
            "Expected predicted depth [15,H,W,1]")
    _, h, w, _ = depth.shape
    require(h > 0 and w > 0 and K.shape == (15, 3, 3), "Invalid image size or intrinsics")
    focal = np.asarray(K[:, (0, 1), (0, 1)], dtype=np.float64)
    require(np.isfinite(focal).all() and (focal > 0).all(), "Invalid predicted focal lengths")
    medians = np.median(np.log(focal / [w, h]), axis=0)
    valid = depth[np.isfinite(depth) & (depth > 0)]
    require(valid.size > 0, "No valid predicted depth")
    steps = np.linalg.norm(np.diff(c2w[:, :3, 3], axis=0), axis=1)
    values = np.r_[medians, _log_quantiles(valid.astype(np.float64)), _log_quantiles(steps)]
    require(np.isfinite(values).all() and len(values) == len(FEATURE_NAMES), "Invalid features")
    return dict(zip(FEATURE_NAMES, map(float, values)))


def _trajectory(folder, row):
    info = _checked_json(folder / "manifest.json", row["cache_manifest_sha256"])
    require(all(row.get(k) == v for k, v in info.items()), "Cache metadata differs from archive")
    # Verify the entire NPZ, then materialize just the arrays used here.
    with (folder / "predictions.npz").open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
        require(digest.hexdigest() == row["sha256"] == info["sha256"], "predictions.npz SHA-256 mismatch")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as z:
            require(set(z.files) == set(info["shapes"]), "Unexpected cache keys")
            data = {k: z[k] for k in ("w2c", "c2w", "c2w_rel", "K", "depth")}
    for key, value in data.items():
        require(list(value.shape) == info["shapes"][key], f"Unexpected cached {key} shape")
    c = checked(data["c2w"])
    consistency = dict(
        inverse_w2c=float(np.max(np.abs(to_c2w(data["w2c"]) - c))),
        relative_c2w=float(np.max(np.abs(checked(data["c2w_rel"]) - relative(c)))),
        manifest_first_c2w=float(np.max(np.abs(c[0] - row["raw_first_c2w"]))),
    )
    require(all(error < 1e-10 for error in consistency.values()), "Cached C2W consistency failed")
    features = extract_features(c, data["K"], data["depth"])
    receipt = dict(frame_ids=row["frame_ids"], predictions_sha256=info["sha256"],
                   cache_manifest_sha256=row["cache_manifest_sha256"],
                   c2w_max_abs_errors=consistency, depth_shape=info["shapes"]["depth"])
    return c, features, receipt


def load_split(cache: Path, historical: Path, split: str):
    """Return native OpenCV c2w, eight features per path, and a JSON audit."""
    manifest = verified_manifest(historical, split)
    poses, features, records = {}, {}, {}
    for name, row in sorted(manifest["paths"].items()):
        folder = Path(cache) / SCENE / split / name
        try:
            poses[name], features[name], records[name] = _trajectory(folder, row)
        except ValueError as exc:
            raise ValueError(f"{split}/{name}: {exc}") from exc
    identity = next(iter(manifest["paths"].values()))["identity"]
    receipt = dict(
        split=split, scene=SCENE, source_commit=SOURCE_COMMIT, numpy=np.__version__,
        historical_manifest_sha256=MANIFEST_SHA256[split],
        transforms_sha256=manifest["transforms_sha256"],
        source="frozen RGB-only VGGT, native OpenCV c2w, no scaling or alignment",
        vggt_revision=identity["revision"], vggt_weights_sha256=identity["weights_sha256"],
        feature_definition=FEATURE_DEFINITION, paths=records,
    )
    return poses, features, receipt
