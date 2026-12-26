"""Audit pinned GS-CPR inputs without reading TEST reference coordinates."""
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.cameras.se3 import inverse, se3_exp, se3_log
from src.se3_deeplie_v1.representation import relative_left

UPSTREAM_SHA = "d1beeba2a4d7162408bfaf08b23dfe96abaf312c"
SCENES = ("chess", "fire", "heads", "office", "pumpkin", "redkitchen", "stairs")
HORIZONS = (1, 2, 3, 5, 8, 10)
FOCAL_LENGTHS = (526.22, 526.903, 527.745, 525.143, 525.647, 525.505, 525.505)
IMAGE_ID = re.compile(r"(seq-\d{2})[-/](frame-\d{6})\.color\.png")
SPLIT_ID = re.compile(r"sequence\s*(\d+)", re.IGNORECASE)


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def file_record(path):
    if not path.is_file():
        return {"present": False}
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"present": True, "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def checkpoint_record(path):
    if path.is_dir():
        return {name: file_record(path / name) for name in ("config.json", "model.safetensors")}
    return file_record(path)


def pose_records(path, qvec2rotmat):
    records = {}
    for line in path.read_text().splitlines():
        raw_name, *parameters = line.split()
        name = IMAGE_ID.fullmatch(raw_name)
        if name is None or len(parameters) != 7:
            raise ValueError(f"Malformed pose row in {path}: {raw_name}")
        key = "-".join(name.groups())
        if key in records:
            raise ValueError(f"Duplicate pose row in {path}: {key}")
        values = np.asarray(parameters, dtype=np.float64)
        if not np.isfinite(values).all() or not np.isclose(
            np.linalg.norm(values[:4]), 1, rtol=0, atol=1e-6
        ):
            raise ValueError(f"Invalid pose in {path}: {key}")
        w2c = np.eye(4)
        w2c[:3, :3] = qvec2rotmat(values[:4])
        w2c[:3, 3] = values[4:]
        records[key] = w2c
    if not records:
        raise ValueError(f"No poses in {path}")
    return records


def read_split(path):
    if not path.is_file():
        return None
    return {
        f"seq-{int(SPLIT_ID.fullmatch(line.strip()).group(1)):02d}"
        for line in path.read_text().splitlines()
        if line.strip()
    }


def prepared_split(root, expected_sequences, expected_query_keys):
    rgb = {path.name.removesuffix(".color.png") for path in (root / "rgb").glob("*.color.png")
           if path.is_file()}
    poses = {path.name.removesuffix(".pose.txt") for path in (root / "poses").glob("*.pose.txt")
             if path.is_file()}
    sequences = sorted({name[:6] for name in rgb})
    complete = bool(rgb) and rgb == poses and expected_sequences == set(sequences)
    if expected_query_keys is not None:
        complete = complete and rgb == expected_query_keys
    return {"complete": complete, "rgb": len(rgb), "pose_files": len(poses),
            "rgb_without_pose": len(rgb - poses), "pose_without_rgb": len(poses - rgb),
            "sequences": sequences, "official_sequences": None if expected_sequences is None
            else sorted(expected_sequences)}


def scaffold_assets(root):
    output = root / "train" / "output"
    iterations = [
        (int(folder.name.removeprefix("iteration_")), folder)
        for folder in (output / "point_cloud").glob("iteration_*")
        if folder.is_dir() and folder.name.removeprefix("iteration_").isdigit()
    ]
    latest, directory = max(iterations) if iterations else (None, None)
    required_model_files = ("point_cloud.ply", "opacity_mlp.pt", "cov_mlp.pt", "color_mlp.pt")
    model_files = {
        name: directory is not None and (directory / name).is_file()
        for name in required_model_files
    }
    colmap = {}
    for split in ("train", "test"):
        sparse = root / split / "sparse" / "0"
        colmap[split] = {
            name: any((sparse / f"{name}.{ext}").is_file() for ext in ("bin", "txt"))
            for name in ("cameras", "images", "points3D")
        }
    return {"scene_directory": str(root), "iteration": latest,
            "cfg_args": (output / "cfg_args").is_file(),
            "minimum_checkpoint_files": model_files, "colmap_file_presence": colmap}


def geometry_checks(upstream_functions, sample_path, sample_key, w2c):
    upstream_w2c = upstream_functions.getPredictPos(
        sample_key.replace("-frame-", "/frame-") + ".color.png", str(sample_path)
    )
    torch.testing.assert_close(torch.from_numpy(w2c), torch.from_numpy(upstream_w2c))
    c2w = inverse(torch.from_numpy(w2c))
    torch.testing.assert_close(c2w.numpy(), np.linalg.inv(w2c), rtol=1e-6, atol=1e-6)
    ti, tj = se3_exp(torch.tensor([
        [0.3, -0.2, 0.1, 0.10, 0.35, -0.18],
        [-0.2, 0.1, 0.42, -0.21, 0.19, 0.13],
    ], dtype=torch.float64))
    left_motion = relative_left(ti, tj)
    torch.testing.assert_close(left_motion @ ti, tj)
    zero = se3_log(inverse(left_motion) @ relative_left(ti, tj))
    torch.testing.assert_close(zero, torch.zeros_like(zero), atol=1e-12, rtol=0)

    def loss(perturbation):
        pred = relative_left(ti, tj @ se3_exp(perturbation))
        return se3_log(inverse(left_motion) @ pred).square().sum()

    offset = torch.tensor([0.01, -0.03, 0.02, -0.04, 0.01, 0.02],
                          dtype=torch.float64, requires_grad=True)
    direction = torch.tensor([0.32, 0.3, 0.1, -0.16, 0.02, -0.3], dtype=torch.float64)
    derivative = torch.autograd.grad(loss(offset), offset)[0] @ direction
    spacing = 1e-6
    with torch.no_grad():
        finite_difference = (loss(offset + spacing * direction)
                             - loss(offset - spacing * direction)) / (2 * spacing)
    torch.testing.assert_close(derivative, finite_difference, atol=1e-8, rtol=1e-6)
    return {"official_w2c_parser_max_abs_difference":
            float(np.max(np.abs(w2c - upstream_w2c))),
            "c2w_conversion": "matrix inverse", "left_motion": "T_j @ inverse(T_i)",
            "left_action_max_abs_error": float((left_motion @ ti - tj).abs().max()),
            "physical_temporal_zero_residual_max_abs": float(zero.abs().max()),
            "physical_autograd_directional_derivative": float(derivative),
            "physical_finite_difference_directional_derivative": float(finite_difference)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--mast3r", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    upstream = args.upstream.resolve()
    if git(upstream, "rev-parse", "HEAD") != UPSTREAM_SHA:
        raise ValueError("Unexpected GS-CPR commit")
    if git(upstream, "status", "--short", "--untracked-files=no"):
        raise ValueError("GS-CPR tracked sources must be unchanged")
    spec = importlib.util.spec_from_file_location(
        "gscpr_upstream_functions", upstream / "utils" / "functions.py"
    )
    upstream_functions = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    spec.loader.exec_module(upstream_functions)
    data = upstream / "datasets"
    findings = {}
    coordinate_check = None
    for scene, focal in zip(SCENES, FOCAL_LENGTHS):
        pose_path = upstream / "coarse_poses" / "dfnet" / "7Scenes_pgt" / (
            f"poses_pgt_7scenes_{scene}_.txt"
        )
        records = pose_records(pose_path, upstream_functions.qvec2rotmat)
        if scene == "chess":
            example = min(records)
            coordinate_check = geometry_checks(upstream_functions, pose_path, example, records[example])
        frames = defaultdict(set)
        for key in records:
            frames[key[:6]].add(int(key[-6:]))
        windows = Counter()
        for sequence_frames in frames.values():
            for k in HORIZONS:
                windows[k] += sum((i + k) in sequence_frames for i in sequence_frames)
        source = data / "7scenes_source" / scene
        train = read_split(source / "TrainSplit.txt")
        test = read_split(source / "TestSplit.txt")
        if train is not None and test is not None and train & test:
            raise ValueError(f"Overlapping official splits in {scene}")
        prepared = data / f"pgt_7scenes_{scene}"
        findings[scene] = {
            "dfnet": file_record(pose_path) | {
                "rows": len(records), "frames_by_sequence": dict(sorted(
                    (seq, len(ids)) for seq, ids in frames.items()
                )), "same_sequence_windows": dict(windows), "format": "w2c w x y z tx ty tz",
            },
            "pgt_train": prepared_split(prepared / "train", train, None),
            "pgt_test": prepared_split(prepared / "test", test, set(records)),
            "gscpr_fixed_render_intrinsics": {"width": 640, "height": 480, "fx": focal,
                                              "fy": focal, "cx": 320.0, "cy": 240.0},
            "scaffold_gs": scaffold_assets(upstream / "ACT_Scaffold_GS" / "data" /
                                          "7scenes" / f"scene_{scene}"),
        }
    pgt_repo = data / "visloc_pseudo_gt_limitations"
    report = {
        "upstream_commit": UPSTREAM_SHA,
        "pgt_reference_repo_commit": git(pgt_repo, "rev-parse", "HEAD")
        if (pgt_repo / ".git").exists() else None,
        "test_pose_coordinates_read_by_audit": 0,
        "mast3r_checkpoint": checkpoint_record(args.mast3r),
        "current_scene_input_snapshot": findings,
        "coordinate_and_physical_gradient_checks": coordinate_check,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
