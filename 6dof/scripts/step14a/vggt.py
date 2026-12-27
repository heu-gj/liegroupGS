"""Official frozen VGGT-1B adapter. No GT, depth input or alignment."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


COMMIT = "a288dd0f14786c93483e45524328726ab7b1b4ce"
OFFICIAL_WEIGHTS = {
    "model.pt": "d15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0",
    "model.safetensors": "f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e",
}
# Blob IDs checked against facebookresearch/vggt at COMMIT.
BLOBS = {
    "vggt/models/vggt.py": "686e6f9d3f9e37769c195258f429a66d927375c0",
    "vggt/utils/load_fn.py": "4d223aabdc43ac644c1b8ca376e8fec59decd084",
    "vggt/utils/pose_enc.py": "9d3b964330af0e62f4d36d332317ae00cb99b3a9",
    "vggt/utils/rotation.py": "f972afd8414c82fa1e9ed231725fd3f9f6ebde77",
    "vggt/utils/geometry.py": "f555516dbc8a7dd8c7b15e6fbc928a5bfe8f740b",
    "training/train_utils/normalization.py": "849404706787c7bdb8b06ec49e3fa36e64420eaf",
    "training/trainer.py": "21ffa53e8210e108e6ee6a20a816aee8c9516971",
}
CONFIG = dict(img_size=518, patch_size=14, embed_dim=1024, enable_camera=True,
              enable_point=True, enable_depth=True, enable_track=True)


def _sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def _write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


def to_c2w(w2c):
    """Invert decoded OpenCV [R|t] while retaining the camera axes and scale."""
    x = np.asarray(w2c, dtype=np.float64)
    if x.ndim != 3 or x.shape[1:] != (3, 4) or not np.isfinite(x).all():
        raise ValueError("Expected finite [S,3,4] W2C")
    r = x[:, :, :3].transpose(0, 2, 1)
    if (np.max(np.abs(r @ x[:, :, :3] - np.eye(3))) > 2e-5
            or np.max(np.abs(np.linalg.det(r) - 1)) > 2e-5):
        raise ValueError("Decoded camera rotation outside SO(3)")
    c = np.tile(np.eye(4), (len(x), 1, 1))
    c[:, :3, :3] = r
    c[:, :3, 3:] = -r @ x[:, :, 3:]
    return c


def roundtrip(codec=None):
    """Non-identity camera zero, known center and non-square image."""
    a, b = np.cos(0.37), np.sin(0.37)
    reference = np.array([[[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]],
                          [[1, 0, 0, 2], [0, 0, -1, 1], [0, 1, 0, 5], [0, 0, 0, 1]],
                          [[a, 0, b, -1.7], [0, 1, 0, 0.5], [-b, 0, a, 3.8], [0, 0, 0, 1]]], float)
    w = np.linalg.inv(reference)[:, :3]
    errors = {}
    if codec is not None:
        import torch
        k = np.tile([[420., 0, 259], [0, 399., 147], [0, 0, 1.]], (len(w), 1, 1))
        enc = codec.extri_intri_to_pose_encoding(
            torch.tensor(w[None], dtype=torch.float32),
            torch.tensor(k[None], dtype=torch.float32), (294, 518))
        ext, intr = codec.pose_encoding_to_extri_intri(enc, (294, 518))
        w = ext[0].numpy()
        errors["K_max_abs_px"] = float(np.max(np.abs(intr[0].numpy() - k)))
    c = to_c2w(w)
    errors["c2w_max_abs"] = float(np.max(np.abs(c - reference)))
    errors["relative_max_abs"] = float(np.max(np.abs(
        np.linalg.inv(c[0]) @ c - np.linalg.inv(reference[0]) @ reference)))
    if any(not np.isfinite(v) or v > (1e-4 if "px" in key else 2e-5) for key, v in errors.items()):
        raise ValueError(f"Camera roundtrip failed: {errors}")
    return errors


def _source(repo, env):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args],
                                       stderr=subprocess.PIPE, text=True).strip()

    if not (repo / "vggt/utils/pose_enc.py").is_file():
        raise FileNotFoundError("Official VGGT git checkout not found")
    env["git_commit"] = git("rev-parse", "HEAD")
    if env["git_commit"] != COMMIT or git("status", "--porcelain", "--", "vggt", "training"):
        raise RuntimeError(f"Use a clean facebookresearch/vggt checkout at {COMMIT}")
    for path, digest in BLOBS.items():
        if git("hash-object", path) != digest:
            raise RuntimeError(f"Unexpected VGGT source {path}")
    env["verified_source"] = True


def _versions():
    versions = {}
    for name in ("numpy", "Pillow", "torch", "torchvision", "huggingface_hub", "einops", "safetensors"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def preflight(repo: Path, weights: Path, out: Path, device: str):
    """Write three audits even on a host without CUDA, then return or raise."""
    repo, weights, out = Path(repo).resolve(), Path(weights), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    errors = []
    env = dict(python=platform.python_version(), versions=_versions(), device=str(device),
               verified_source=False, git_commit=None, expected_git_commit=COMMIT,
               preprocessing="official load_and_preprocess_images(crop), RGB [0,1], W=518, H multiple of 14",
               config=CONFIG, status="blocked", errors=errors)
    check = dict(model="facebook/VGGT-1B", expected_sha256=OFFICIAL_WEIGHTS, sha256=None,
                 matched_file=None, loaded_strict=False, frozen=False)
    audit = dict(source=f"https://github.com/facebookresearch/vggt/tree/{COMMIT}",
                 reviewed_blobs=BLOBS, paper="https://arxiv.org/html/2503.11651v1#S3.SS4",
                 replica_in_training=True, exact_frame_overlap="unknown",
                 decoded="OpenCV W2C [R|t], x right, y down, z forward, quaternion xyzw",
                 c2w="[R^T|-R^T t], same axes", K="processed pixels, principal point (W/2,H/2)",
                 scale="training target normalized by mean valid point distance from camera zero, no metric guarantee",
                 reference="learned first camera frame, re-anchor each estimated and GT trajectory independently",
                 numpy_synthetic=None, official_codec_synthetic=None)
    try:
        audit["numpy_synthetic"] = roundtrip()
        try:
            _source(repo, env)
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            errors.append(str(exc))
        if weights.is_file():
            check["sha256"] = _sha(weights)
            for name, expected in OFFICIAL_WEIGHTS.items():
                if check["sha256"] == expected:
                    check["matched_file"] = name
        if not check["matched_file"]:
            errors.append("Missing official VGGT-1B checkpoint or SHA-256 mismatch")
        try:
            import torch
            env.update(cuda=torch.version.cuda, cuda_available=torch.cuda.is_available())
            dev = torch.device(device)
            precision = None
            if dev.type == "cuda":
                if not env["cuda_available"]:
                    errors.append("Requested CUDA device unavailable")
                else:
                    free, total = torch.cuda.mem_get_info(dev)
                    cap = torch.cuda.get_device_capability(dev)
                    precision = torch.bfloat16 if cap[0] >= 8 else torch.float16
                    env.update(gpu=torch.cuda.get_device_name(dev), compute_capability=cap,
                               gpu_free_bytes=free, gpu_total_bytes=total)
            elif dev.type != "cpu":
                errors.append("Use CUDA or CPU")
            env["precision"] = str(precision or torch.float32) if dev.type == "cpu" or precision else None
        except Exception as exc:
            errors.append(f"PyTorch/device: {type(exc).__name__}: {str(exc).split('system path')[0]}")
            torch = None
        if torch is not None and env["verified_source"]:
            sys.path.insert(0, str(repo))
            from vggt.utils import pose_enc
            if Path(pose_enc.__file__).resolve() != repo / "vggt/utils/pose_enc.py":
                raise ImportError("A different VGGT package shadows the pinned checkout")
            audit["official_codec_synthetic"] = roundtrip(pose_enc)
            from vggt.models.vggt import VGGT
            from vggt.utils.load_fn import load_and_preprocess_images
            for name, mod in tuple(sys.modules.items()):
                file = getattr(mod, "__file__", None)
                if file and name.startswith("vggt.") and repo not in Path(file).resolve().parents:
                    raise ImportError(f"Unexpected source for {name}")
        if not errors:
            model = VGGT(**CONFIG)
            if check["matched_file"] == "model.safetensors":
                from safetensors.torch import load_file
                state = load_file(str(weights), device="cpu")
            else:
                state = torch.load(weights, map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
            del state
            model.requires_grad_(False).eval().to(dev)
            check.update(loaded_strict=True, frozen=True, parameters=sum(p.numel() for p in model.parameters()))
            env["status"] = "ready"
            return FrozenVGGT(model, load_and_preprocess_images, pose_enc, dev, precision,
                              dict(revision=COMMIT, weights_sha256=check["sha256"], config=CONFIG,
                                   precision=env["precision"], adapter_sha256=_sha(Path(__file__)),
                                   versions=env["versions"], preprocessing=env["preprocessing"]))
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
    finally:
        _write(out / "vggt_environment_audit.json", env)
        _write(out / "vggt_checkpoint_manifest.json", check)
        _write(out / "vggt_pose_convention_audit.json", audit)
    raise RuntimeError("VGGT preflight blocked: " + " | ".join(errors))


class FrozenVGGT:
    def __init__(self, model, preprocess, codec, device, precision, identity):
        self.model, self.preprocess, self.codec = model, preprocess, codec
        self.device, self.precision, self.identity = device, precision, identity

    def _infer(self, images):
        import torch
        with torch.inference_mode():
            x = self.preprocess([str(p) for p in images], mode="crop").to(self.device)
            if x.shape[:2] != (15, 3) or x.shape[-1] != 518:
                raise ValueError("Unexpected RGB tensor dimensions")
            with torch.autocast(self.device.type, dtype=self.precision, enabled=self.precision is not None):
                y = self.model(x)
            w2c, k = self.codec.pose_encoding_to_extri_intri(y["pose_enc"].float(), x.shape[-2:])
            tensors = dict(w2c=w2c, K=k, depth=y["depth"], world_points=y["world_points"], pose_enc=y["pose_enc"])
            arrays = {key: t[0].float().cpu().numpy() for key, t in tensors.items()}
        h, w = x.shape[-2:]
        expected = dict(w2c=(15, 3, 4), K=(15, 3, 3), depth=(15, h, w, 1),
                        world_points=(15, h, w, 3), pose_enc=(15, 9))
        for key, shape in expected.items():
            if arrays[key].shape != shape or not np.isfinite(arrays[key]).all():
                raise ValueError(f"Invalid VGGT output {key}")
        if (arrays["K"][:, (0, 1), (0, 1)] <= 0).any():
            raise ValueError("Nonpositive focal length")
        return arrays

    def predict(self, images: list[Path], cache_dir: Path) -> np.ndarray:
        """One ordered 15-frame RGB trajectory. Return raw [15,4,4] c2w."""
        images, cache_dir = [Path(p) for p in images], Path(cache_dir)
        if len(images) != 15 or len({p.resolve() for p in images}) != 15:
            raise ValueError("Expected 15 distinct frames from a single trajectory")
        key = dict(**self.identity, frames=[dict(name=p.name, sha256=_sha(p)) for p in images])
        cache_dir.mkdir(parents=True, exist_ok=True)
        manifest, data = cache_dir / "manifest.json", cache_dir / "predictions.npz"
        if manifest.exists() or data.exists():
            if not (manifest.is_file() and data.is_file()):
                raise RuntimeError("Incomplete VGGT cache. Use a fresh cache directory")
            meta = json.loads(manifest.read_text(encoding="utf8"))
            if meta["identity"] != key or meta["sha256"] != _sha(data):
                raise RuntimeError("Stale or corrupt VGGT cache. Use a fresh cache directory")
            with np.load(data, allow_pickle=False) as z:
                c = z["c2w"]
                if c.shape != (15, 4, 4) or not np.allclose(c, to_c2w(z["w2c"]), rtol=0, atol=1e-12):
                    raise ValueError("Inconsistent cached camera poses")
                return c
        arrays = self._infer(images)
        c = to_c2w(arrays["w2c"])
        arrays.update(c2w=c, c2w_rel=np.linalg.inv(c[0]) @ c)
        with TemporaryDirectory(dir=cache_dir) as tmp:
            blob = Path(tmp) / data.name
            np.savez(blob, **arrays)
            _write(Path(tmp) / manifest.name, dict(
                identity=key, sha256=_sha(blob), shapes={k: list(v.shape) for k, v in arrays.items()},
                raw_first_c2w=c[0].tolist(), first_frame_max_abs_from_I=float(np.max(np.abs(c[0] - np.eye(4))))))
            blob.replace(data)
            (Path(tmp) / manifest.name).replace(manifest)
        return c
