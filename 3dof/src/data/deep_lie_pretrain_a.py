"""Train-only manifest and unchanged legacy stochastic batch construction for A."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from src.data.deep_lie_single_scene import SingleSceneAdapter, neighbor_table

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "legacy/mentor_py/py/New_perspective_synthesis_diff_simulated_data_gpu.py"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def load_adapter(config):
    dev = ROOT / config["dev_root"]
    split = json.loads((dev / "split.json").read_text())
    metadata = json.loads((dev / "metadata.json").read_text())
    frames = {int(row["image_id"]): row for row in metadata["frames"]}
    protected = set(map(int, split["val"] + split["test"]))
    poses = {tuple(frames[index][field] for field in ("x", "z", "yaw_degree")) for index in protected}
    return SingleSceneAdapter(ROOT / config["layout_root"], protected, poses,
                              width=config["im_w"], height=config["im_h"])


def manifest_from_adapter(adapter, config):
    table = adapter.tables["train"]
    neighbors = neighbor_table(table)
    counts = {"images": len(table), "anchors": sum(bool(v) for v in neighbors.values()),
              "directed_pairs": sum(map(len, neighbors.values()))}
    expected = {name: config["expected_" + name] for name in counts}
    if counts != expected:
        raise ValueError(f"Audited counts changed: expected {expected}, actual {counts}; stop before training")
    records = []
    for key, (filename, pose) in table.items():
        path = (adapter.scene_path / filename).resolve()
        records.append({
            "image_id": int(Path(filename).stem), "image_path": str(path), "image_sha256": sha256(path),
            "scene_id": "single_scene_user_confirmed", "instance_index": 0,
            "source_key": list(key), "x": pose[0], "z": pose[1], "yaw_degree": pose[2], "split": "train",
            "neighbor_ids": [int(Path(table[other][0]).stem) for other in neighbors[key]],
            "anchor_valid": bool(neighbors[key]),
        })
    return {
        "schema_version": 1, "status": "audited_train_only", "counts": counts,
        "scene_evidence": "User confirmed one Habitat scene; original asset handle unknown",
        "instance_index_semantics": "Single loader data unit, not a recovered Habitat instance ID",
        "pose_source": "pose_test.txt via original pickle metadata; degrees externally",
        "filters": {
            "dev500_val_test_ids_excluded": True, "legacy_test_ids_excluded": True,
            "exact_heldout_full_poses_excluded": True, "byte_identical_heldout_images_excluded": True,
            "different_poses_sharing_quantized_key_retained": True,
            "source_train_records": len(adapter.source_tables["train"]),
            "after_id_and_pose_filter": len(adapter.pose_filtered_train),
            "additional_identical_images_excluded": len(adapter.duplicate_image_matches),
        },
        "neighbor_rule": "dx,dz in {-1,0,1}, dyaw in {-2,-1,0,1,2}; exclude zero; no yaw modulo",
        "isolated_candidates": counts["images"] - counts["anchors"],
        "isolated_candidate_policy": "Keep candidates to preserve legacy origin-retry distribution; never invent a neighbor",
        "evaluation_limitations": "Same scene and close poses; not unseen-scene or spatially independent evaluation",
        "records": records,
    }


def ensure_manifest(adapter, config, create=False):
    expected = manifest_from_adapter(adapter, config)
    path = ROOT / config["manifest_path"]
    if path.exists():
        if json.loads(path.read_text()) != expected:
            raise ValueError(f"Existing manifest differs; will not overwrite {path}")
    elif create:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, expected)
    else:
        raise FileNotFoundError(path)
    return expected, sha256(path)


class LegacyBatchA:
    def __init__(self, config, adapter, device):
        self.config, self.adapter, self.device = config, adapter, torch.device(device)
        tree = ast.parse(SOURCE.read_text())
        model = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "decoder_model")
        train = next(n for n in model.body if isinstance(n, ast.FunctionDef) and n.name == "train")
        loop = next(n for n in train.body if isinstance(n, ast.For))
        body = []
        for node in loop.body:
            body.append(node)
            if (isinstance(node, ast.Assign) and isinstance(node.value, ast.ListComp)
                    and any(isinstance(t, ast.Name) and t.id == "input_date" for t in node.targets)):
                break
        else:
            raise ValueError("Original batch prefix not found")
        body.insert(0, ast.Assign(targets=[ast.Name(id="bsz", ctx=ast.Store())],
                                  value=ast.Constant(value=config["synthetic_pair_count"])))
        body.append(ast.Return(value=ast.Name(id="input_date", ctx=ast.Load())))
        function = ast.FunctionDef(name="build_batch", args=ast.arguments(posonlyargs=[],
            args=[ast.arg(arg="self")], kwonlyargs=[], kw_defaults=[], defaults=[]), body=body, decorator_list=[])
        methods = [n for n in model.body if isinstance(n, ast.FunctionDef) and n.name in ("quantize_angle", "quantize_loc")]
        wrapper = ast.ClassDef(name="BatchBuilder", bases=[], keywords=[], body=methods + [function], decorator_list=[])
        target = str(self.device)

        class DeviceOnly(ast.NodeTransformer):
            def visit_Constant(self, node):
                if isinstance(node.value, str) and node.value.startswith("cuda:"):
                    return ast.copy_location(ast.Constant(value=target), node)
                return node

        module = ast.fix_missing_locations(DeviceOnly().visit(ast.Module(body=[wrapper], type_ignores=[])))
        scope = {"np": np, "torch": torch}
        exec(compile(module, str(SOURCE), "exec"), scope)
        self.builder = scope["BatchBuilder"]()
        for name, value in config.items():
            setattr(self.builder, name, value)
        self.builder.npair_per_ins = config["nimg_per_ins"] // 2
        self.builder.xy_scale = np.array([config["x_location_length"], config["y_location_length"]])
        self.builder.data_loader = self
        self.by_pose = {tuple(value[1]): (key, int(Path(value[0]).stem)) for key, value in adapter.tables["train"].items()}

    def get_item(self, index, num_pair, mode, use_all=False):
        if index != 0 or mode != "train" or use_all:
            raise ValueError("Only filtered single-scene train pairs are allowed")
        images, poses = self.adapter.get_item(num_pair, mode="train")
        self.last_ids = []
        for image, pose in zip(images, poses):
            key, image_id = self.by_pose[tuple(pose)]
            expected, label = self.adapter.read_record(key)
            if not np.array_equal(image, expected) or not np.array_equal(pose, label):
                raise ValueError("Image/pose/key mismatch in actual batch")
            self.last_ids.append(image_id)
        return images, poses

    def __call__(self):
        values = self.builder.build_batch()
        targets = [{}, {}, {}, {}]
        order = [(0, "grid_angle"), (0, "rest_angle"), (1, "grid_angle"), (1, "rest_angle"),
                 (2, "grid_angle"), (2, "rest_angle"), (3, "grid_angle"), (3, "rest_angle"),
                 (0, "grid_loc"), (1, "grid_loc"), (0, "rest_loc"), (1, "rest_loc"),
                 (2, "grid_loc"), (3, "grid_loc"), (2, "rest_loc"), (3, "rest_loc")]
        for (index, name), tensor in zip(order, values[3:]):
            targets[index][name] = tensor
        return {"image0": values[0], "image1": values[1], "target0": targets[0], "target1": targets[1],
                "add_target0": targets[2], "add_target1": targets[3]}, list(self.last_ids)
