"""Read-only adaptation of the legacy flat, user-confirmed single-scene data."""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path
from typing import Any

import cv2
import imageio
import numpy as np
import os
import pickle
import skimage

ROOT = Path(__file__).resolve().parents[2]
LEGACY = ROOT / "legacy/mentor_py/py"
VARIANTS = {
    "diff": "New_perspective_synthesis_diff_simulated_data_gpu.py",
    "nerf": "New_perspective_synthesis_nerf_simulated_data_gpu.py",
}


def extract_definitions(path: Path, names: set[str], scope: dict[str, Any]) -> dict[str, Any]:
    """Execute selected, unchanged definitions without legacy CLI/training side effects."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    definitions = [
        node for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names
    ]
    if {node.name for node in definitions} != names:
        raise ValueError(f"Missing requested legacy definitions in {path}")
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), scope)
    return scope


def legacy_scope(variant: str = "diff") -> dict[str, Any]:
    scope = {"os": os, "np": np, "pickle": pickle,
             "imageio": imageio, "skimage": skimage, "cv2": cv2}
    extract_definitions(LEGACY / "utils_new_data.py", {"load_rgb"}, scope)
    return extract_definitions(
        LEGACY / VARIANTS[variant],
        {"NumpyCompatUnpickler", "load_meta_compat", "dataloader"}, scope,
    )


def build_layout(destination: Path, raw_root: Path) -> Path:
    """Add one directory symlink; never replace an existing file or link."""
    destination.mkdir(parents=True, exist_ok=True)
    group = destination / "layout_placeholder"
    group.mkdir(exist_ok=True)
    scene = group / "scene_single"
    if scene.exists() or scene.is_symlink():
        if not scene.is_symlink() or scene.resolve(strict=True) != raw_root.resolve(strict=True):
            raise FileExistsError(f"Refusing to replace existing path: {scene}")
    else:
        scene.symlink_to(raw_root.resolve(strict=True), target_is_directory=True)
    if set(destination.iterdir()) != {group} or set(group.iterdir()) != {scene}:
        raise ValueError("Loader root must contain only the placeholder and scene link")
    return scene


def key_from_pose(pose) -> tuple[int, int, int]:
    return int(pose[0] / 0.01), int(pose[1] / 0.01), int(pose[2] / 0.5)


def neighbor_table(table) -> dict:
    keys = set(table)
    return {
        key: [candidate for dx in (-1, 0, 1) for dz in (-1, 0, 1)
              for da in (-2, -1, 0, 1, 2)
              if (dx, dz, da) != (0, 0, 0)
              if (candidate := (key[0] + dx, key[1] + dz, key[2] + da)) in keys]
        for key in table
    }


class SingleSceneAdapter:
    """Keep original sampling and image decoding; filter only the in-memory train table.

    The directory group name has no Habitat instance semantics. Scene identity is
    dataset-local, based on the user's single-scene confirmation, not a recovered
    Habitat asset handle. Test records are never exposed through the train table.
    """

    def __init__(self, layout_root: Path, protected_ids: set[int], protected_poses: set,
                 variant: str = "diff", width: int = 128, height: int = 128):
        self.scope = legacy_scope(variant)
        self.loader = self.scope["dataloader"](str(layout_root), width, height)
        if self.loader.get_num_ins() != 1:
            raise ValueError("Expected exactly one loader data unit")
        self.scene_path = Path(self.loader.scenes[0])
        load_meta = self.scope["load_meta_compat"]
        self.source_tables = {
            mode: load_meta(self.scene_path / f"{mode}_meta.json")
            for mode in ("train", "test")
        }
        legacy_test_poses = {tuple(pose) for _, pose in self.source_tables["test"].values()}
        legacy_test_ids = {int(Path(file).stem) for file, _ in self.source_tables["test"].values()}
        self.protected_ids = set(protected_ids) | legacy_test_ids
        self.protected_poses = set(protected_poses) | legacy_test_poses
        self.pose_filtered_train = {
            key: value for key, value in self.source_tables["train"].items()
            if int(Path(value[0]).stem) not in self.protected_ids
            and tuple(value[1]) not in self.protected_poses
        }
        protected_hashes = {}
        for index in sorted(self.protected_ids):
            digest = hashlib.sha256((self.scene_path / f"{index}.jpg").read_bytes()).hexdigest()
            protected_hashes.setdefault(digest, []).append(index)
        self.duplicate_image_matches = {}
        for filename, _ in self.pose_filtered_train.values():
            digest = hashlib.sha256((self.scene_path / filename).read_bytes()).hexdigest()
            if digest in protected_hashes:
                self.duplicate_image_matches[int(Path(filename).stem)] = protected_hashes[digest]
        self.tables = {
            "train": {key: value for key, value in self.pose_filtered_train.items()
                      if int(Path(value[0]).stem) not in self.duplicate_image_matches},
            "test": self.source_tables["test"],
        }
        # Legacy test get_item expects a list per key, but these pickles store
        # one (filename, pose) per key. Wrap without changing the chosen record.
        self.scope["load_meta_compat"] = self._metadata_for_legacy
        self.width, self.height = width, height

    def _metadata_for_legacy(self, path):
        path = Path(path)
        if path.parent.resolve() != self.scene_path.resolve():
            raise ValueError(f"Unexpected metadata path: {path}")
        if path.name == "train_meta.json":
            return self.tables["train"]
        if path.name == "test_meta.json":
            return {key: [value] for key, value in self.tables["test"].items()}
        raise ValueError(f"Unexpected metadata file: {path}")

    def read_record(self, key, mode="train", source=False):
        if mode not in ("train", "test"):
            raise ValueError(f"Invalid mode: {mode}")
        table = self.source_tables[mode] if source else self.tables[mode]
        filename, pose = table[key]
        if Path(filename).name != filename or not filename.endswith(".jpg"):
            raise ValueError(f"Invalid flat image filename: {filename!r}")
        image = self.scope["load_rgb"](str(self.scene_path / filename), self.width, self.height)
        if image.shape != (self.height, self.width, 3) or not np.isfinite(image).all():
            raise ValueError(f"Invalid decoded image: {filename}")
        return image, np.asarray(pose, dtype=np.float64)

    def get_item(self, num_pair: int, mode="train"):
        if mode not in ("train", "test"):
            raise ValueError(f"Invalid mode: {mode}")
        images, poses = self.loader.get_item(0, num_pair, mode=mode)
        if mode == "train":
            if any(tuple(pose) in self.protected_poses for pose in poses):
                raise ValueError("Held-out pose returned for training")
            if len(images) == 2 * num_pair:
                for first, second in zip(poses[::2], poses[1::2]):
                    delta = np.subtract(key_from_pose(second), key_from_pose(first))
                    if not (np.any(delta) and abs(delta[0]) <= 1
                            and abs(delta[1]) <= 1 and abs(delta[2]) <= 2):
                        raise ValueError("Legacy random fallback returned a non-neighbor pair")
        return images, poses
