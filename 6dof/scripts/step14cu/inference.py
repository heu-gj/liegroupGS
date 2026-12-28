"""Frozen U-group refinement. Importing and loading the API requires no dataset.

The CLI alone builds deployment bundles from sealed Pilot checkpoints and
replays the original VGGT C2W arrays. It never opens labels, depth or RGB.
"""

from pathlib import Path

import numpy as np
import torch

from direct14b.model import Direct
from src.se3_deeplie_v1.representation import PoseRepresentation
from step14a.assets import digest, read, require, sha, write
from step14a.metrics import checked, relative

FORMAT = "step14cu.direct.h1.v1"
METHODS = tuple(f"U-{kind}1-V{v}" for v in range(6) for kind in "GMD")
ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "step14CU_optimized_direct_refinement_v1"


def _build(method, state, *, inference):
    require(method in METHODS, "Expected a Step14C-U single-span model")
    # Use the original architecture. Both normalizer buffers come from state.
    # Avoid perturbing any later 3DGS random initialization.
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        prior = PoseRepresentation("C", torch.zeros(3), 1.0)
        model = Direct(method[:4], prior)
    if inference and hasattr(model.prior, "decoder"):
        del model.prior.decoder
    model.load_state_dict(state, strict=True)
    norm = model.prior.normalizer
    require(
        float(norm.scale) > 0 and all(torch.isfinite(t).all() for t in state.values()),
        "Invalid frozen normalizer or weights",
    )
    return model.eval().requires_grad_(False)


def _poses(vggt_c2w):
    """Return a batch in its original axes and historical first-camera axes."""
    if isinstance(vggt_c2w, torch.Tensor):
        vggt_c2w = vggt_c2w.detach().cpu().numpy()
    x = np.asarray(vggt_c2w)
    require(x.dtype in (np.float32, np.float64), "Use float32 or float64 C2W")
    require(
        x.ndim in (3, 4) and x.shape[-3:] == (15, 4, 4) and len(x) > 0,
        "Expected [15,4,4] or [batch,15,4,4] OpenCV C2W",
    )
    batch = x[None] if x.ndim == 3 else x
    rel = np.stack([relative(p) for p in batch])
    rel[:, 0] = np.eye(4)  # remove only inverse-product roundoff at the anchor
    return x, batch, rel


class FrozenCorrector:
    """Inference on one trajectory or a batch of independent trajectories."""

    def __init__(self, model, method, sha256):
        self._model = model
        self.method = method
        self.sha256 = sha256

    @torch.no_grad()
    def _predict(self, vggt_c2w):
        x, batch, rel = _poses(vggt_c2w)
        device = self._model.units.device
        with torch.autocast(device.type, enabled=False):
            q = torch.as_tensor(rel, device=device, dtype=torch.float32)
            corrected = self._model(q)[0].cpu().numpy()
        require(np.array_equal(corrected[:, 0], rel[:, 0]), "First camera moved")
        anchor = batch[:, 0]
        world = (anchor[:, None].astype(np.float64) @ corrected).astype(x.dtype)
        for p, q in zip(corrected, world):
            checked(p)
            checked(q)

        def shape(a):
            return a[0] if x.ndim == 3 else a

        return dict(
            input_c2w=x,
            corrected_c2w=shape(world),
            first_to_input=shape(anchor),
            input_first_c2w=shape(rel),
            corrected_first_c2w=shape(corrected),
        )

    def refine_poses(self, vggt_c2w, *, frame="input"):
        """Return detached OpenCV C2W with the same shape, dtype and device."""
        require(frame in ("input", "first"), "frame must be input or first")
        fields = self._predict(vggt_c2w)
        key = "corrected_c2w" if frame == "input" else "corrected_first_c2w"
        result = fields[key].astype(fields["input_c2w"].dtype, copy=False)
        if isinstance(vggt_c2w, torch.Tensor):
            return torch.as_tensor(result, device=vggt_c2w.device)
        return result

    def export_poses(self, path, vggt_c2w, *, trajectory_ids=None, frame_ids=None):
        """Write one new NPZ containing both gauges, model identity and optional IDs."""
        data = self._predict(vggt_c2w)
        prefix = data["input_c2w"].shape[:-3]
        for k, v, shape in [
            ("trajectory_ids", trajectory_ids, prefix),
            ("frame_ids", frame_ids, prefix + (15,)),
        ]:
            if v is not None:
                arr = np.asarray(v)
                require(arr.shape == shape and arr.dtype.kind in "iuU", "Invalid " + k)
                data[k] = arr
        with Path(path).open("xb") as stream:
            np.savez(
                stream,
                **data,
                method=self.method,
                checkpoint_sha256=self.sha256,
                convention="OpenCV camera-to-world",
                explicit_scale_recovery=False,
            )
        return sha(path)


def load_pose_corrector(checkpoint, config):
    """Load a deployed .pt and its trusted inference_manifest.json model entry."""
    method, expected = config["method"], config["sha256"]
    require(config["explicit_scale_recovery"] is False, "Expected raw VGGT input")
    require(sha(checkpoint) == expected, "Deployment checkpoint hash mismatch")
    artifact = torch.load(checkpoint, map_location="cpu", weights_only=True)
    require(
        artifact["format"] == FORMAT
        and artifact["method"] == method
        and artifact["source_sha256"] == config["source_sha256"],
        "Model identity mismatch",
    )
    model = _build(method, artifact["state"], inference=True)
    require(
        digest(model.state_dict()) == config["state_sha256"], "State digest mismatch"
    )
    return FrozenCorrector(model.to(config.get("device", "cpu")), method, expected)


def _package(method, info, target):
    """Strip optimizer state and the training-only decoder after strict reload."""
    require(
        info["passed"]
        and info["steps"] == 1000
        and info["method"] == method
        and sha(info["path"]) == info["sha"],
        "Invalid Pilot checkpoint",
    )
    ck = torch.load(info["path"], map_location="cpu", weights_only=True)
    require(
        ck["steps"] == 1000
        and ck["method"] == method
        and digest(ck["model"]) == info["state"],
        "Pilot identity mismatch",
    )
    model = _build(method, ck["model"], inference=False)
    if hasattr(model.prior, "decoder"):
        del model.prior.decoder
    state = model.state_dict()
    if not target.exists():
        with target.open("xb") as f:
            torch.save(
                dict(
                    format=FORMAT, method=method, state=state, source_sha256=info["sha"]
                ),
                f,
            )
    return dict(
        method=method,
        checkpoint=str(target),
        sha256=sha(target),
        state_sha256=digest(state),
        source_sha256=info["sha"],
        explicit_scale_recovery=False,
        parameters=sum(p.numel() for p in model.parameters()),
    )


def _native_inputs(split, paths, sealed):
    """Export-time verification against the RGB-only cache, independent of GT."""
    from step14a.assets import NAME
    from step14as.cache import verified_manifest

    folder = ROOT / "results"
    cache = Path(
        read(folder / "step14B_direct_vggt_deeplie_v1/environment.json")["cache"]
    )
    rows = verified_manifest(folder / NAME, split.lower())["paths"]
    names = sorted(rows)
    native, ids = [], []
    for name in names:
        path = cache / "office_2" / split.lower() / name / "predictions.npz"
        require(sha(path) == rows[name]["sha256"], "VGGT prediction digest mismatch")
        with np.load(path, allow_pickle=False) as z:
            native.append(checked(z["c2w"]))
        ids.append(rows[name]["frame_ids"])
    native = np.stack(native)
    raw = paths / f"{split}_U0.npz"
    require(sha(raw) == sealed[raw.name], "Raw U hash mismatch")
    with np.load(raw, allow_pickle=False) as z:
        require(sorted(z.files) == names, "Mismatched U trajectory IDs")
        np.testing.assert_array_equal(
            _poses(native)[2], np.stack([z[n] for n in names])
        )
    return native, names, ids


def export_all():
    """Run only after every raw and corrected prediction is sealed."""
    manifest = read(RESULTS / "frozen_prediction_manifest.json")
    ck = RESULTS / "checkpoint_manifest.json"
    require(sha(ck) == manifest["checkpoint_sha"], "Unsealed checkpoints")
    entries = read(ck)["pilot"]
    require(set(entries) == set(METHODS), "Incomplete U Pilot")
    root = Path(manifest["directory"])
    splits = ["TRAIN", "VAL"]
    sealed = manifest["files"]
    for split in splits:
        for key in ("U0", *METHODS):
            name = f"{split}_{key}.npz"
            require(sha(root / name) == sealed[name], "Prediction digest mismatch")
    folder = root / "deployment"
    folder.mkdir(exist_ok=True)
    inputs = {s: _native_inputs(s, root, sealed) for s in splits}
    report = dict(
        format=FORMAT,
        convention="OpenCV C2W",
        frames=15,
        reference="input_first_i = inv(input_0) @ input_i",
        explicit_scale_recovery=False,
        device=torch.cuda.get_device_name(),
        sealed_sha256=sha(RESULTS / "frozen_prediction_manifest.json"),
        models={},
        poses={},
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    for name in METHODS:
        item = _package(name, entries[name], folder / (name + ".pt"))
        model = load_pose_corrector(item["checkpoint"], dict(item, device="cuda"))
        report["models"][name] = item
        for split, (x, names, ids) in inputs.items():
            key = f"{split}_{name}.npz"
            dest = folder / key
            if not dest.exists():
                model.export_poses(dest, x, trajectory_ids=names, frame_ids=ids)
            with np.load(dest, allow_pickle=False) as z, np.load(
                root / key, allow_pickle=False
            ) as ref:
                expected = np.stack([ref[n] for n in names])
                require(
                    z["checkpoint_sha256"].item() == item["sha256"]
                    and z["method"].item() == name
                    and not z["explicit_scale_recovery"].item(),
                    "Stale pose export",
                )
                np.testing.assert_array_equal(z["trajectory_ids"], names)
                np.testing.assert_array_equal(z["frame_ids"], ids)
                np.testing.assert_array_equal(z["input_c2w"], x)
                np.testing.assert_array_equal(z["input_first_c2w"], _poses(x)[2])
                np.testing.assert_array_equal(z["first_to_input"], x[:, 0])
                np.testing.assert_array_equal(z["corrected_c2w"], model.refine_poses(x))
                np.testing.assert_array_equal(z["corrected_first_c2w"], expected)
                np.testing.assert_array_equal(
                    model.refine_poses(x, frame="first"), expected
                )
                report["poses"][key] = dict(
                    path=str(dest),
                    sha256=sha(dest),
                    sealed=sealed[key],
                    trajectories=names,
                    frame_ids=ids,
                    max_abs_first_c2w=float(
                        np.max(abs(expected - z["corrected_first_c2w"]))
                    ),
                )
    write(RESULTS / "inference_manifest.json", report)
    print(
        len(report["models"]),
        "frozen bundles,",
        len(report["poses"]),
        "exact C2W replays",
    )


if __name__ == "__main__":
    export_all()
