#!/usr/bin/env python3
"""Run the Step 11A Deep Lie representation smoke test.

The objective follows the representation/decoder branch of the legacy
New_perspective_synthesis_diff_simulated_data_gpu.py model.  It uses the
project's fixed MP3D-dev500 manifest, keeps the legacy source untouched, and
does not train a Pose Encoder or diffusion refiner.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lie.deep_lie import DeepLieConfig, DeepLieRepresentation  # noqa: E402


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def finite_tensor(value: Tensor, name: str) -> None:
    if not bool(torch.isfinite(value).all()):
        raise FloatingPointError(f"{name} contains NaN or Inf")


def parameter_checksum(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def parameter_update_stats(before: dict[str, Tensor], model: nn.Module) -> dict[str, float]:
    deltas = []
    for name, value in model.state_dict().items():
        deltas.append((value.detach().cpu() - before[name]).abs().reshape(-1))
    all_delta = torch.cat(deltas)
    return {
        "max_abs": float(all_delta.max()),
        "mean_abs": float(all_delta.mean()),
        "l2": float(torch.linalg.vector_norm(all_delta)),
        "changed_elements": int((all_delta > 0).sum()),
        "total_elements": int(all_delta.numel()),
    }


def per_parameter_updates(before, model):
    return {
        name: {"l2": float((value.detach().cpu() - before[name]).norm()),
               "max_abs": float((value.detach().cpu() - before[name]).abs().max())}
        for name, value in model.named_parameters()
    }


def set_seed(config: dict[str, Any]) -> None:
    random.seed(int(config["seed_numpy"]))
    np.random.seed(int(config["seed_numpy"]))
    torch.manual_seed(int(config["seed_torch"]))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(config["seed_torch"]))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def audit_data(config: dict[str, Any]) -> dict[str, Any]:
    dataset_root = ROOT / config["dataset_root"]
    raw_root = ROOT / config["raw_root"]
    metadata = read_json(dataset_root / "metadata.json")
    split = read_json(dataset_root / "split.json")
    frames = {int(frame["image_id"]): frame for frame in metadata["frames"]}
    if len(frames) != len(metadata["frames"]):
        raise ValueError("Repeated image IDs in metadata")
    pose_test = [tuple(float(value) for value in line.split()) for line in (raw_root / "pose_test.txt").read_text().splitlines()]
    pose = [tuple(float(value) for value in line.split()) for line in (raw_root / "pose.txt").read_text().splitlines()]

    counts = {name: len(split[name]) for name in ("train", "val", "test")}
    ids = {name: [int(value) for value in split[name]] for name in counts}
    sets = {name: set(values) for name, values in ids.items()}
    if counts != {"train": 400, "val": 50, "test": 50}:
        raise ValueError(f"Unexpected fixed split counts: {counts}")
    if any(len(sets[name]) != counts[name] for name in counts):
        raise ValueError("Repeated IDs in a split")
    if set.union(*sets.values()) != set(frames):
        raise ValueError("Metadata and split ID sets differ")
    with (raw_root / "train_meta.json").open("rb") as handle:
        legacy_train = pickle.load(handle)
    with (raw_root / "test_meta.json").open("rb") as handle:
        legacy_test = pickle.load(handle)
    legacy_ids = {
        "train": {int(Path(value[0]).stem) for value in legacy_train.values()},
        "test": {int(Path(value[0]).stem) for value in legacy_test.values()},
    }
    legacy_mismatches = []
    for source, table in (("train", legacy_train), ("test", legacy_test)):
        for filename, label in table.values():
            image_id = int(Path(filename).stem)
            if not 1 <= image_id <= len(pose_test) or tuple(label) != pose_test[image_id - 1]:
                legacy_mismatches.append({"source": source, "image_id": image_id})
    protected_poses = {tuple(value[1]) for value in legacy_test.values()}
    protected_poses.update(tuple(float(frames[image_id][field]) for field in ("x", "z", "yaw_degree")) for image_id in ids["val"] + ids["test"])
    duplicate_pose_ids = [image_id for image_id in ids["train"] if pose_test[image_id - 1] in protected_poses]
    eligible = [image_id for image_id in ids["train"] if image_id in legacy_ids["train"] and image_id not in legacy_ids["test"] and image_id not in duplicate_pose_ids]
    overlap = {
        "train_val": sorted(sets["train"] & sets["val"]),
        "train_test": sorted(sets["train"] & sets["test"]),
        "val_test": sorted(sets["val"] & sets["test"]),
    }
    missing_images = []
    mapping_mismatches = []
    nonfinite = []
    hashes: dict[str, list[str]] = {}
    pixel_hashes: dict[str, list[int]] = {}
    invalid_images = []
    for image_id, frame in frames.items():
        image_path = Path(frame["image_path"])
        if not image_path.is_file():
            missing_images.append(image_id)
        if image_path.resolve() != (raw_root / f"{image_id}.jpg").resolve():
            mapping_mismatches.append({"image_id": image_id, "reason": "image path mismatch"})
        if frame["split"] not in sets or image_id not in sets[frame["split"]]:
            mapping_mismatches.append({"image_id": image_id, "reason": "split membership mismatch"})
        if image_id < 1 or image_id > len(pose_test):
            mapping_mismatches.append({"image_id": image_id, "reason": "outside pose_test"})
        else:
            expected = pose_test[image_id - 1]
            actual = (float(frame["x"]), float(frame["z"]), float(frame["yaw_degree"]))
            if any(abs(a - b) > 1e-12 for a, b in zip(actual, expected)):
                mapping_mismatches.append({"image_id": image_id, "actual": actual, "expected": expected})
        if not all(math.isfinite(float(frame[field])) for field in ("x", "z", "yaw_degree")):
            nonfinite.append(image_id)
        digest = hashlib.sha256(image_path.read_bytes()).hexdigest() if image_path.is_file() else None
        if digest is not None:
            hashes.setdefault(digest, []).append(str(image_id))
            with Image.open(image_path) as source:
                image = source.convert("RGB")
                image.load()
                if image.size != (config["image_width"], config["image_height"]):
                    invalid_images.append(image_id)
                pixel_digest = hashlib.sha256(image.tobytes()).hexdigest()
                pixel_hashes.setdefault(pixel_digest, []).append(image_id)

    duplicate_hashes = [values for values in hashes.values() if len(values) > 1]
    cross_split_duplicate_hashes = []
    for values in duplicate_hashes:
        membership = {name for name, image_ids in ids.items() if set(map(str, image_ids)) & set(values)}
        if len(membership) > 1:
            cross_split_duplicate_hashes.append({"splits": sorted(membership), "image_ids": values})

    pose_file_equal = len(pose) == len(pose_test) and all(a == b for a, b in zip(pose, pose_test))
    repeated_pixels = [values for values in pixel_hashes.values() if len(values) > 1]
    cross_pixel = [values for values in repeated_pixels if len({name for name in sets if sets[name].intersection(values)}) > 1]
    eligible_pixel_digests = {digest for digest, values in pixel_hashes.items() if set(values).intersection(eligible)}
    legacy_test_pixel_overlap = []
    for filename, _ in legacy_test.values():
        with Image.open(raw_root / filename) as source:
            digest = hashlib.sha256(source.convert("RGB").tobytes()).hexdigest()
        if digest in eligible_pixel_digests:
            legacy_test_pixel_overlap.append(filename)
    result = {
        "dataset": "mp3d_dev500",
        "metadata_frames": len(frames),
        "raw_jpg_count": len(list(raw_root.glob("*.jpg"))),
        "source_pose_files": {
            "pose_txt_rows": len(pose),
            "pose_test_txt_rows": len(pose_test),
            "identical": pose_file_equal,
            "training_label_source": "pose_test.txt via metadata.json",
            "pose_test_is_independent_split": False,
        },
        "split_counts": counts,
        "split_id_ranges": {name: [min(values), max(values)] for name, values in ids.items()},
        "split_overlap": overlap,
        "legacy_manifest_counts": {name: len(values) for name, values in legacy_ids.items()},
        "legacy_train_test_id_overlap": sorted(legacy_ids["train"] & legacy_ids["test"]),
        "legacy_label_mismatches": legacy_mismatches,
        "dev_train_in_legacy_test": sorted(sets["train"] & legacy_ids["test"]),
        "dev_train_absent_from_legacy_manifests": sorted(sets["train"] - set.union(*legacy_ids.values())),
        "dev_train_duplicating_heldout_pose": duplicate_pose_ids,
        "eligible_pixel_overlap_with_legacy_test": legacy_test_pixel_overlap,
        "training_filter": config["training_filter"],
        "eligible_train_count": len(eligible),
        "eligible_train_ids": eligible,
        "excluded_dev_train_ids": sorted(sets["train"] - set(eligible)),
        "split_files_sha256": {name: hashlib.sha256((dataset_root / name).read_bytes()).hexdigest() for name in ("metadata.json", "split.json")},
        "missing_images": missing_images,
        "mapping_mismatches": mapping_mismatches,
        "nonfinite_labels": nonfinite,
        "duplicate_image_hashes": duplicate_hashes,
        "cross_split_duplicate_hashes": cross_split_duplicate_hashes,
        "duplicate_pixel_hashes": repeated_pixels,
        "cross_split_duplicate_pixels": cross_pixel,
        "invalid_images": invalid_images,
        "angle_unit": "degree externally; radians in Lie matrices",
        "train_usable": len(eligible) > 0 and not any(overlap.values()) and not missing_images and not mapping_mismatches and not nonfinite and not cross_split_duplicate_hashes and not cross_pixel and not invalid_images and not legacy_mismatches and not (legacy_ids["train"] & legacy_ids["test"]) and not legacy_test_pixel_overlap,
        "validation_and_test_excluded_from_training": True,
        "split_policy": "Keep both existing manifests unchanged; only use their train intersection after excluding exact held-out pose duplicates. No split reassignment.",
    }
    return result


def quantize_angle(angle_units: np.ndarray, rng: np.random.Generator, training: bool, grid_num: int) -> tuple[np.ndarray, np.ndarray]:
    if not np.isfinite(angle_units).all() or np.any(angle_units < 0) or np.any(angle_units > 2 * grid_num):
        raise ValueError("Angle outside the legacy quantization domain")
    if training:
        grid = np.floor(angle_units) + rng.integers(0, 2, size=angle_units.shape)
    else:
        grid = np.rint(angle_units)
    grid = np.clip(grid, 0, 2 * grid_num)
    return grid.astype(np.int64), (angle_units - grid).astype(np.float32)


def quantize_location(loc_units: np.ndarray, rng: np.random.Generator, training: bool, counts: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    if not np.isfinite(loc_units).all() or np.any(loc_units < 0) or np.any(loc_units >= np.asarray(counts) + 1):
        raise ValueError("Location outside the legacy quantization domain")
    grid_parts = []
    rest_parts = []
    for axis in range(2):
        values = loc_units[:, axis]
        if training:
            grid = np.floor(values) + rng.integers(0, 2, size=values.shape)
        else:
            grid = np.rint(values)
        grid = np.clip(grid, 0, counts[axis])
        grid_parts.append(grid.astype(np.int64))
        rest_parts.append((values - grid).astype(np.float32))
    return np.stack(grid_parts, axis=-1), np.stack(rest_parts, axis=-1)


def pose_targets(poses: np.ndarray, config: dict[str, Any], rng: np.random.Generator, training: bool) -> dict[str, np.ndarray]:
    spacing = np.asarray([config["x_location_length"], config["y_location_length"]], dtype=np.float64)
    loc_units = poses[:, :2] / spacing
    angle_units = poses[:, 2] / (180.0 / config["grid_num"])
    grid_loc, rest_loc = quantize_location(loc_units, rng, training, (config["x_location_num"], config["y_location_num"]))
    grid_angle, rest_angle = quantize_angle(angle_units, rng, training, config["grid_num"])
    return {
        "grid_loc": grid_loc,
        "rest_loc": rest_loc,
        "grid_angle": grid_angle,
        "rest_angle": rest_angle,
    }


def yaw_audit(rep: DeepLieRepresentation, config: dict[str, Any]) -> dict[str, Any]:
    device = next(rep.parameters()).device
    dtype = next(rep.parameters()).dtype
    _, view = rep.normalized_codes()
    angles = np.asarray([358.0, 359.0, 0.0, 1.0, 2.0], dtype=np.float64)
    units = angles / (180.0 / config["grid_num"])
    deterministic = pose_targets(np.column_stack((np.zeros(5), np.zeros(5), angles)), config, np.random.default_rng(0), False)
    grid = torch.as_tensor(deterministic["grid_angle"], dtype=torch.long, device=device)
    rest = torch.as_tensor(deterministic["rest_angle"], dtype=dtype, device=device)
    outputs = rep.get_grid_code_rot(view, grid, rest).detach()
    matrices = rep.get_M_rot(rep.build_generators()[0], rest * rep.grid_angle).detach()
    rows = []
    for index, angle in enumerate(angles):
        rows.append({
            "yaw_degree": float(angle),
            "angle_units": float(units[index]),
            "grid_angle": int(deterministic["grid_angle"][index]),
            "rest_angle": float(deterministic["rest_angle"][index]),
            "output_norm": float(torch.linalg.vector_norm(outputs[index]).cpu()),
            "matrix_norm": float(torch.linalg.matrix_norm(matrices[index]).cpu()),
        })
    changes = {}
    for left, right in zip(range(4), range(1, 5)):
        changes[f"{int(angles[left])}_to_{int(angles[right])}"] = float((outputs[left] - outputs[right]).abs().max().cpu())
    pair_losses = {}
    b_rot = rep.build_generators()[0]
    for left, right in zip(range(4), range(1, 5)):
        delta = torch.tensor([math.radians(angles[right] - angles[left])], device=device, dtype=dtype)
        moved = rep.motion_model(rep.get_M_rot(b_rot, delta), outputs[left:left + 1])
        pair_losses[f"{int(angles[left])}_to_{int(angles[right])}"] = {
            "raw_delta_degree": float(angles[right] - angles[left]),
            "M_delta_frobenius": float(rep.get_M_rot(b_rot, delta).norm().detach().cpu()),
            "legacy_view_motion_loss": float((0.5 * (moved - outputs[right:right + 1]).square().sum()).detach().cpu()),
        }
    branches = {}
    for branch in (0, 1):
        anchors = np.clip(np.floor(units) + branch, 0, 2 * config["grid_num"])
        branches[str(branch)] = {"anchors": anchors.tolist(), "residual_units": (units - anchors).tolist()}
    endpoint = rep.get_grid_code_rot(view, torch.tensor([0, 2 * config["grid_num"]], device=device), torch.zeros(2, device=device, dtype=dtype))
    return {
        "quantization": "legacy New_perspective train=False round for deterministic audit",
        "rows": rows,
        "output_max_abs_changes": changes,
        "view_motion_loss_by_pair": pair_losses,
        "both_training_quantization_branches": branches,
        "yaw_0_vs_360_max_abs_difference": float((endpoint[0] - endpoint[1]).abs().max().detach().cpu()),
        "wrap_359_to_0_output_match": bool(changes["359_to_0"] < 1e-6),
        "original_training_wrap": False,
        "original_training_behavior": "floor(angle)+random {0,1}, clip to [0,36], no modulo or angle wrap",
    }


class DeepLieSmokeModel(nn.Module):
    def __init__(self, config: dict[str, Any], device: torch.device):
        super().__init__()
        rep_config = DeepLieConfig(
            num_block=config["num_block"],
            block_size=config["block_size"],
            grid_num=config["grid_num"],
            grid_angle=config["grid_angle"],
            num_B_loc=config["num_B_loc"],
            num_B_dtheta=config["num_B_dtheta"],
            x_location_num=config["x_location_num"],
            x_location_length=config["x_location_length"],
            y_location_num=config["y_location_num"],
            y_location_length=config["y_location_length"],
            include_t_loc=True,
        )
        self.representation = DeepLieRepresentation(rep_config, device=device)
        self.recons_weight = float(config["recons_weight"])
        self.rot_reg_weight = float(config["rot_reg_weight"])
        self.B_reg_weight = float(config["B_reg_weight"])
        self.v_instance = nn.Parameter(torch.randn(1, 768, device=device) * rep_config.init_scale)
        self.gamma2 = nn.Parameter(torch.randn(1, 256, device=device) * rep_config.init_scale)
        self.beta2 = nn.Parameter(torch.randn(1, 256, device=device) * rep_config.init_scale)
        self.gamma4 = nn.Parameter(torch.randn(1, 256, device=device) * rep_config.init_scale)
        self.beta4 = nn.Parameter(torch.randn(1, 256, device=device) * rep_config.init_scale)
        self.gamma6 = nn.Parameter(torch.randn(1, 128, device=device) * rep_config.init_scale)
        self.beta6 = nn.Parameter(torch.randn(1, 128, device=device) * rep_config.init_scale)
        self.gamma8 = nn.Parameter(torch.randn(1, 64, device=device) * rep_config.init_scale)
        self.beta8 = nn.Parameter(torch.randn(1, 64, device=device) * rep_config.init_scale)
        self.h1_dense = nn.Linear(960, 4 * 4 * 256, device=device)
        self.h2_conv_transpose = nn.ConvTranspose2d(256, 256, 4, 2, 1, device=device)
        self.h4_conv_transpose = nn.ConvTranspose2d(256, 256, 3, 1, 1, device=device)
        self.h6_conv_transpose = nn.ConvTranspose2d(256, 128, 3, 1, 1, device=device)
        self.h8_conv_transpose = nn.ConvTranspose2d(128, 64, 3, 1, 1, device=device)
        self.h10_conv_transpose = nn.ConvTranspose2d(64, 3, 3, 1, 1, device=device)

    @staticmethod
    def ins_norm(value: Tensor, gamma: Tensor, beta: Tensor) -> Tensor:
        mean = value.mean(dim=(2, 3), keepdim=True)
        sigma = torch.sqrt(((value - mean) ** 2).mean(dim=(2, 3), keepdim=True) + 1e-7)
        channels = value.shape[1]
        return gamma.view(-1, channels, 1, 1) * (value - mean) / sigma + beta.view(-1, channels, 1, 1)

    def decoder(self, latent: Tensor) -> Tensor:
        h1 = F.leaky_relu(self.h1_dense(latent).view(-1, 256, 4, 4), negative_slope=0.2)
        h2 = F.leaky_relu(self.ins_norm(self.h2_conv_transpose(h1), self.gamma2.expand(latent.shape[0], -1), self.beta2.expand(latent.shape[0], -1)), negative_slope=0.2)
        h3 = F.interpolate(h2, scale_factor=2, mode="nearest")
        h4 = F.leaky_relu(self.ins_norm(self.h4_conv_transpose(h3), self.gamma4.expand(latent.shape[0], -1), self.beta4.expand(latent.shape[0], -1)), negative_slope=0.2) + h3
        h5 = F.interpolate(h4, scale_factor=2, mode="nearest")
        h6 = F.leaky_relu(self.ins_norm(self.h6_conv_transpose(h5), self.gamma6.expand(latent.shape[0], -1), self.beta6.expand(latent.shape[0], -1)), negative_slope=0.2)
        h7 = F.interpolate(h6, scale_factor=2, mode="nearest")
        h8 = F.leaky_relu(self.ins_norm(self.h8_conv_transpose(h7), self.gamma8.expand(latent.shape[0], -1), self.beta8.expand(latent.shape[0], -1)), negative_slope=0.2)
        h9 = F.interpolate(h8, scale_factor=2, mode="nearest")
        return torch.tanh(self.h10_conv_transpose(h9))

    def code_pair(self, targets: dict[str, np.ndarray]) -> tuple[Tensor, Tensor]:
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        loc_codes, view_codes = self.representation.normalized_codes()
        grid_angle = torch.as_tensor(targets["grid_angle"], dtype=torch.long, device=device)
        rest_angle = torch.as_tensor(targets["rest_angle"], dtype=dtype, device=device)
        grid_loc = torch.as_tensor(targets["grid_loc"], dtype=torch.long, device=device)
        rest_loc = torch.as_tensor(targets["rest_loc"], dtype=dtype, device=device)
        return (
            self.representation.get_grid_code_rot(view_codes, grid_angle, rest_angle),
            self.representation.get_grid_code_loc(loc_codes, grid_loc, rest_loc),
        )

    def motion_losses(self, target0, target1, view0, loc0, view1, loc1, b_rot, b_loc):
        device, dtype = b_loc.device, b_loc.dtype

        def tensor(target, name):
            return torch.as_tensor(target[name], device=device, dtype=dtype)

        spacing = torch.tensor(self.representation.location_grid_spacing, device=device, dtype=dtype)
        loc0_physical = (tensor(target0, "grid_loc") + tensor(target0, "rest_loc")) * spacing
        loc1_physical = (tensor(target1, "grid_loc") + tensor(target1, "rest_loc")) * spacing
        delta = loc1_physical - loc0_physical
        moved_loc = self.representation.motion_model(self.representation.get_M_loc(b_loc, delta), loc0)
        # Keep the original raw difference, including a -359 degree seam.
        angle_delta = (tensor(target1, "grid_angle") + tensor(target1, "rest_angle") - tensor(target0, "grid_angle") - tensor(target0, "rest_angle")) * self.representation.grid_angle
        moved_view = self.representation.motion_model(self.representation.get_M_rot(b_rot, angle_delta), view0)
        return (
            0.5 * (moved_loc - loc1).square().mean(dim=0).sum(),
            0.5 * (moved_view - view1).square().mean(dim=0).sum(),
        )

    def forward(self, batch: dict[str, Any]) -> dict[str, Tensor]:
        view0, loc0 = self.code_pair(batch["target0"])
        view1, loc1 = self.code_pair(batch["target1"])
        instance = self.v_instance / self.v_instance.norm(dim=-1, keepdim=True).clamp_min(torch.finfo(self.v_instance.dtype).eps)
        latent0 = torch.cat((instance.expand(view0.shape[0], -1), view0, loc0), dim=-1)
        latent1 = torch.cat((instance.expand(view1.shape[0], -1), view1, loc1), dim=-1)
        image0 = self.decoder(latent0)
        image1 = self.decoder(latent1)

        b_rot, b_loc, t_loc = self.representation.build_generators()
        recon = 0.5 * torch.mean((image0 - batch["image0"]) ** 2, dim=0).sum() + 0.5 * torch.mean((image1 - batch["image1"]) ** 2, dim=0).sum()
        rot_loc_real, rot_view_real = self.motion_losses(batch["target0"], batch["target1"], view0, loc0, view1, loc1, b_rot, b_loc)
        add_view0, add_loc0 = self.code_pair(batch["add_target0"])
        add_view1, add_loc1 = self.code_pair(batch["add_target1"])
        rot_loc_add, rot_view_add = self.motion_losses(batch["add_target0"], batch["add_target1"], add_view0, add_loc0, add_view1, add_loc1, b_rot, b_loc)
        rot_loc = rot_loc_real + rot_loc_add
        rot_view = rot_view_real + rot_view_add

        theta = torch.arange(self.representation.num_B_loc, device=b_loc.device)
        dtheta = torch.arange(1, self.representation.config.num_B_dtheta + 1, device=b_loc.device)
        dtheta_grid, theta_grid = torch.meshgrid(dtheta, theta, indexing="ij")
        theta_flat = theta_grid.reshape(-1)
        dtheta_flat = dtheta_grid.reshape(-1)
        theta_prime = (theta_flat + dtheta_flat) % self.representation.num_B_loc
        rot_table = self.representation.get_t_loc_rotation_table()
        assert t_loc is not None and rot_table is not None
        b_rotation = torch.mean((torch.bmm(rot_table[dtheta_flat], b_loc[theta_flat]) - b_loc[theta_prime]) ** 2, dim=0).sum() / theta_flat.numel() * 36.0
        total = self.recons_weight * recon + self.rot_reg_weight * (rot_loc + rot_view) + self.B_reg_weight * b_rotation
        for name, value in {"recon": recon, "rot_loc": rot_loc, "rot_view": rot_view, "b_rotation": b_rotation, "total": total, "image0": image0, "image1": image1}.items():
            finite_tensor(value, name)
        return {"recon": recon, "rot_loc": rot_loc, "rot_view": rot_view, "rot_loc_real": rot_loc_real, "rot_view_real": rot_view_real, "rot_loc_add": rot_loc_add, "rot_view_add": rot_view_add, "b_rotation": b_rotation, "total": total, "image0": image0, "image1": image1}


def load_train_images(config: dict[str, Any], data_audit_result: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, list[int]]:
    metadata = read_json(ROOT / config["dataset_root"] / "metadata.json")
    frames = {int(frame["image_id"]): frame for frame in metadata["frames"]}
    train_ids = data_audit_result["eligible_train_ids"]
    images = []
    poses = []
    for image_id in train_ids:
        frame = frames[image_id]
        with Image.open(frame["image_path"]) as source:
            image = np.asarray(source.convert("RGB"), dtype=np.float32) / 255.0
        if image.shape != (config["image_height"], config["image_width"], config["channel"]):
            raise ValueError(f"Unexpected image shape for {image_id}: {image.shape}")
        images.append((image - 0.5) * 2.0)
        poses.append([frame["x"], frame["z"], frame["yaw_degree"]])
    return np.stack(images), np.asarray(poses, dtype=np.float64), train_ids


def neighbor_table(config: dict[str, Any], train_ids: list[int]) -> dict[int, np.ndarray]:
    with (ROOT / config["raw_root"] / "train_meta.json").open("rb") as handle:
        legacy_train = pickle.load(handle)
    by_id = {int(Path(value[0]).stem): key for key, value in legacy_train.items()}
    keys = np.asarray([by_id[image_id] for image_id in train_ids])
    differences = np.abs(keys[:, None, :] - keys[None, :, :])
    matches = np.all(differences[..., :2] <= 1, axis=-1) & (differences[..., 2] <= 2) & np.any(differences != 0, axis=-1)
    # Precompute the successful support of the legacy rejection sampler.
    # Offsets are metadata bins, not Deep Lie grid indices; do not wrap yaw.
    return {index: np.flatnonzero(row) for index, row in enumerate(matches) if row.any()}


def synthetic_targets(config, rng):
    count = int(config["synthetic_pair_count"])
    angle0 = rng.uniform(0.0, 2 * config["grid_num"] - 1.0, count)
    angle1 = np.clip(angle0 + rng.uniform(0.5, 1.0, count), 0, 2 * config["grid_num"])
    x0 = rng.uniform(1.0, config["x_location_num"] - 1.0, (count, 1))
    z0 = rng.uniform(1.0, config["y_location_num"] - 1.0, (count, 1))
    direction = rng.integers(0, config["num_B_loc"] + 1, (count, 1)).astype(np.float32) / config["num_B_loc"] * (2 * np.pi)
    radius = rng.uniform(0, 2.2, (count, 1))
    x1 = np.clip(x0 + radius * np.cos(direction), 0, config["x_location_num"])
    z1 = np.clip(z0 + radius * np.sin(direction), 0, config["y_location_num"])
    loc0 = np.concatenate((x0, z0), axis=-1)
    loc1 = np.concatenate((x1, z1), axis=-1)

    def target(loc, angle):
        ga, ra = quantize_angle(angle, rng, True, config["grid_num"])
        gl, rl = quantize_location(loc, rng, True, (config["x_location_num"], config["y_location_num"]))
        return {"grid_angle": ga, "rest_angle": ra, "grid_loc": gl, "rest_loc": rl}

    return target(loc0, angle0), target(loc1, angle1)


def make_batch(images: np.ndarray, poses: np.ndarray, config: dict[str, Any], rng: np.random.Generator, device: torch.device, neighbors: dict[int, np.ndarray]) -> dict[str, Any]:
    flat0 = rng.choice(list(neighbors), size=int(config["real_pair_count"]), replace=False)
    flat1 = np.asarray([rng.choice(neighbors[int(index)]) for index in flat0])
    pose0 = poses[flat0]
    pose1 = poses[flat1]
    target0 = pose_targets(pose0, config, rng, True)
    target1 = pose_targets(pose1, config, rng, True)
    add_target0, add_target1 = synthetic_targets(config, rng)
    return {
        "image0": torch.from_numpy(images[flat0]).permute(0, 3, 1, 2).to(device=device),
        "image1": torch.from_numpy(images[flat1]).permute(0, 3, 1, 2).to(device=device),
        "target0": target0,
        "target1": target1,
        "add_target0": add_target0,
        "add_target1": add_target1,
        "selected_indices0": flat0,
        "selected_indices1": flat1,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/deep_lie_smoke.json")
    parser.add_argument("--device", default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    config = read_json(ROOT / args.config)
    if args.device is not None:
        config["device"] = args.device
    if args.steps is not None:
        config["steps"] = args.steps
    if args.output_dir is not None:
        config["output_dir"] = args.output_dir
    if not 1 <= int(config["steps"]) <= 300:
        raise ValueError("Step 11A is limited to at most 300 smoke iterations")
    if config["training_filter"] != "dev500_train_intersect_legacy_train":
        raise ValueError("Unknown training filter")
    requested = torch.device(config["device"])
    if requested.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    if requested.type == "cuda" and (os.environ.get("CUDA_VISIBLE_DEVICES") != "3" or requested.index not in (0, None)):
        raise ValueError("Use CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 with --device cuda:0")
    output_dir = ROOT / config["output_dir"]
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty smoke output: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    set_seed(config)
    data_audit_result = audit_data(config)
    write_json(output_dir / "config.json", config)
    write_json(output_dir / "data_audit.json", data_audit_result)
    if not data_audit_result["train_usable"]:
        raise RuntimeError("Data audit failed; smoke test was not started")

    device = requested
    model = DeepLieSmokeModel(config, device).to(device)
    yaw_result = yaw_audit(model.representation, config)
    write_json(output_dir / "yaw_audit.json", yaw_result)
    images, poses, train_ids = load_train_images(config, data_audit_result)
    neighbors = neighbor_table(config, train_ids)
    if len(neighbors) < int(config["real_pair_count"]):
        raise ValueError("Insufficient train-only neighbors for the original pair sampler")
    data_audit_result["pair_sampler"] = {
        "policy": "Precomputed legacy successful neighbor support: metadata offsets dx,dz in [-1,1], dtheta in [-2,2], no yaw wrap; no random fallback.",
        "valid_anchor_count": len(neighbors),
        "directed_pair_count": sum(len(values) for values in neighbors.values()),
        "participating_image_ids": sorted({train_ids[index] for index in neighbors} | {train_ids[int(index)] for values in neighbors.values() for index in values}),
        "limitation": "Sparse dev500 has low reconstruction-pair coverage; this smoke test does not certify full-pretraining coverage.",
    }
    write_json(output_dir / "data_audit.json", data_audit_result)
    rng = np.random.default_rng(int(config["seed_numpy"]))
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["learning_rate"]), betas=(float(config["beta1"]), 0.999))
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=int(config["scheduler_step_size"]),
        gamma=float(config["scheduler_gamma"]),
    )
    before = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    initial_checksum = parameter_checksum(model)
    logs = []
    source_path = ROOT / "legacy/mentor_py/py/New_perspective_synthesis_diff_simulated_data_gpu.py"
    legacy_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
    source_hashes = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in (ROOT / "legacy").rglob("*.py")}
    write_json(output_dir / "provenance.json", {
        "legacy_source_sha256": source_hashes,
        "entry_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "objective": "diff_simulated_data_gpu before diffusion_start_iter=30000",
        "deviations": ["one instance; two image pairs vs legacy 25", "32 auxiliary pairs vs legacy 3000", "train-intersection filter", "precomputed successful-neighbor support without legacy random fallback", "torch initialization replaces legacy NumPy draws for code tables; same N(0,0.001^2) distribution"],
    })
    start_time = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model.train()
    log_handle = (output_dir / "train_log.jsonl").open("x", encoding="utf-8")
    for step in range(1, int(config["steps"]) + 1):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        step_start = time.perf_counter()
        batch = make_batch(images, poses, config, rng, device, neighbors)
        previous = {name: value.detach().clone() for name, value in model.named_parameters()}
        optimizer.zero_grad(set_to_none=True)
        losses = model(batch)
        losses["total"].backward()
        gradient_norms = {}
        for name, parameter in model.named_parameters():
            if parameter.grad is None:
                raise AssertionError(f"Missing parameter gradient: {name}")
            finite_tensor(parameter.grad, name + ".grad")
            gradient_norms[name] = float(parameter.grad.norm())
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["gradient_clip_norm"])))
        if not math.isfinite(grad_norm):
            raise FloatingPointError(f"non-finite gradient norm at step {step}: {grad_norm}")
        optimizer.step()
        scheduler.step()
        updates = {name: float((value.detach() - previous[name]).norm()) for name, value in model.named_parameters()}
        for name, parameter in model.named_parameters():
            finite_tensor(parameter, name)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        log = {
            "step": step,
            "loss": {name: float(value.detach().cpu()) for name, value in losses.items() if value.ndim == 0},
            "gradient_norm_pre_clip": grad_norm,
            "gradient_norms_by_parameter": gradient_norms,
            "parameter_update_l2_by_parameter": updates,
            "step_seconds": time.perf_counter() - step_start,
            "elapsed_seconds": time.perf_counter() - start_time,
            "train_image_ids0": [train_ids[int(index)] for index in batch["selected_indices0"]],
            "train_image_ids1": [train_ids[int(index)] for index in batch["selected_indices1"]],
            "learning_rate": float(scheduler.get_last_lr()[0]),
        }
        if device.type == "cuda":
            log["cuda_memory_allocated_bytes"] = int(torch.cuda.memory_allocated(device))
            log["cuda_max_memory_allocated_bytes"] = int(torch.cuda.max_memory_allocated(device))
        logs.append(log)
        log_handle.write(json.dumps(log, sort_keys=True) + "\n")
        log_handle.flush()
        if step == 1 or step % 10 == 0 or step == int(config["steps"]):
            print(json.dumps(log, sort_keys=True))
    log_handle.close()
    loop_seconds = time.perf_counter() - start_time

    update = parameter_update_stats(before, model)
    per_parameter = per_parameter_updates(before, model)
    if not all(per_parameter[name]["l2"] > 0 for name, _ in model.representation.named_parameters(prefix="representation")):
        raise AssertionError("At least one representation parameter did not update")
    checkpoint_path = output_dir / f"checkpoint_step_{int(config['steps']):05d}.pt"
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "step": int(config["steps"]),
        "config": config,
        "data_audit": data_audit_result,
        "yaw_audit": yaw_result,
        "numpy_generator_state": rng.bit_generator.state,
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }
    torch.save(checkpoint, checkpoint_path)
    reloaded = DeepLieSmokeModel(config, device).to(device)
    loaded = torch.load(checkpoint_path, map_location=device, weights_only=False)
    reloaded.load_state_dict(loaded["model_state_dict"])
    reloaded_optimizer = torch.optim.Adam(reloaded.parameters(), lr=float(config["learning_rate"]), betas=(float(config["beta1"]), 0.999))
    reloaded_optimizer.load_state_dict(loaded["optimizer_state_dict"])
    reloaded_scheduler = torch.optim.lr_scheduler.StepLR(reloaded_optimizer, int(config["scheduler_step_size"]), float(config["scheduler_gamma"]))
    reloaded_scheduler.load_state_dict(loaded["scheduler_state_dict"])
    reload_checksum = parameter_checksum(reloaded)
    if reload_checksum != parameter_checksum(model):
        raise RuntimeError("checkpoint reload checksum mismatch")
    with torch.no_grad():
        original_output = model(batch)
        reloaded_output = reloaded(batch)
        reload_errors = {name: float((value - reloaded_output[name]).abs().max()) for name, value in original_output.items()}
    if max(reload_errors.values()) != 0:
        raise AssertionError(f"Checkpoint output mismatch: {reload_errors}")
    for old, new in zip(optimizer.state.values(), reloaded_optimizer.state.values()):
        for key in old:
            if torch.is_tensor(old[key]) and not torch.equal(old[key].cpu(), new[key].cpu()):
                raise AssertionError("Optimizer state mismatch after reload")
    if reloaded_scheduler.state_dict() != scheduler.state_dict():
        raise AssertionError("Scheduler state mismatch after reload")
    if any(hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest for path, digest in source_hashes.items()):
        raise AssertionError("Legacy source changed during smoke test")
    trained_ids = sorted({image_id for row in logs for name in ("train_image_ids0", "train_image_ids1") for image_id in row[name]})
    summary = {
        "status": "passed",
        "steps": int(config["steps"]),
        "device": str(device),
        "physical_gpu_selection": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "initial_parameter_checksum": initial_checksum,
        "final_parameter_checksum": parameter_checksum(model),
        "reload_parameter_checksum": reload_checksum,
        "parameters_changed": update["changed_elements"] > 0,
        "parameter_update": update,
        "per_parameter_update": per_parameter,
        "checkpoint_reload_output_max_errors": reload_errors,
        "optimizer_and_scheduler_reload_exact": True,
        "legacy_unchanged": True,
        "legacy_objective_source_sha256": legacy_hash,
        "supervised_train_image_ids_seen": trained_ids,
        "supervised_train_image_count_seen": len(trained_ids),
        "loss_finite": all(math.isfinite(row["loss"]["total"]) for row in logs),
        "checkpoint_path": str(checkpoint_path),
        "training_seconds": loop_seconds,
        "total_seconds_including_checkpoint": time.perf_counter() - start_time,
        "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None,
        "final_loss": logs[-1]["loss"],
        "initial_loss": logs[0]["loss"],
        "gradient_norm_range": [min(row["gradient_norm_pre_clip"] for row in logs), max(row["gradient_norm_pre_clip"] for row in logs)],
        "data_audit": data_audit_result,
        "yaw_audit": yaw_result,
        "pose_encoder_trained": False,
        "diffusion_trained": False,
    }
    write_json(output_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
