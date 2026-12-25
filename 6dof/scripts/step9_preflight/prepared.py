"""Load only the verified Step9 TRAIN/VAL capture and its pose-free observations."""
import json

import numpy as np

from common import sha
from src.data.replica_dataset import ReplicaDataset


def read(path):
    return json.loads(path.read_text())


def load_capture(root, receipt):
    path = root / "transforms.json"
    # The earlier full data audit attested this exact manifest was TRAIN/VAL only.
    if sha(path) != receipt["input_transforms_sha256"] or receipt["split_frames"] != {"train": 210, "val": 45}:
        raise ValueError(f"Capture receipt mismatch: {path}")
    manifest = read(path)
    if {frame["split"] for frame in manifest["frames"]} != {"train", "val"}:
        raise ValueError(f"Expected TRAIN/VAL only: {path}")
    return manifest


def read_train_edges(root, receipt):
    path = root / "train_rgbd_edges.json"
    if sha(path) != receipt["train_edges_sha256"]:
        raise ValueError(f"RGB-D graph differs from receipt: {path}")
    graph = read(path)
    if graph["GT_used"] or graph["test_access"] or any(
        edge["split"] != "train" or edge["GT_used"] for edge in graph["edges"]
    ):
        raise ValueError(f"Expected pose-free TRAIN observations: {path}")
    return graph


class PreparedReplica(ReplicaDataset):
    def __init__(self, root, manifest, split):
        if split not in {"train", "val"}:
            raise ValueError("PreparedReplica accepts TRAIN or VAL only")
        self.root, self.metadata = root, manifest
        self.K = np.asarray(manifest["K"], dtype=np.float32)
        self.width, self.height = manifest["width"], manifest["height"]
        self.frames = [f for f in manifest["frames"] if f["split"] == split]
