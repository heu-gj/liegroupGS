"""Load the frozen Step6A/6B routines and map historical assets onto this server."""
import csv
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
NAME = Path(__file__).resolve().parent.name
CONFIG = ROOT / "6dof/configs" / NAME / "protocol_lock.json"
AUDIT = ROOT / "6dof/results" / NAME
STEP6A = Path("6dof/outputs/MS_SE3_DeepLie/step6A_relative_sequence_v1")
STEP6B = Path("6dof/outputs/MS_SE3_DeepLie/step6B_C2_office0_seed101_gpu_reproduction_v1")
STEP6B_SOURCES = "step6B_C2_office0_seed101_paired_v1"
STEP6A_SOURCES = "step6A_relative_sequence_v1"
REMEDIATION = "step6B_R2_remediation_v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    with path.open("x") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")


def table(path, records):
    columns = list(dict.fromkeys(key for row in records for key in row))
    with path.open("x", newline="") as file:
        writer = csv.DictWriter(file, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


class History:
    def __init__(self, source):
        self.source = source.resolve()
        self.config = read(CONFIG)
        self.files = {
            Path(path.split("/LiePoseGS/", 1)[1]): receipt["expected"]
            for path, receipt in read(AUDIT / "asset_hash_audit.json")["files"].items()
        }
        self.checked = {}
        protected = git("ls-tree", "-r", "--name-only", self.config["baseline"], "--",
                        str(AUDIT.relative_to(ROOT)), f"6dof/scripts/{NAME}/audit_assets.py")
        self.audit_hashes = {ROOT / rel: git_hash(self.config["baseline"], rel)
                             for rel in protected.splitlines()}
        for path, expected in self.audit_hashes.items():
            require(sha(path) == expected, f"Step6C3-2A file differs from the baseline: {path}")
        require(read(AUDIT / "preflight_decision.json")["all_six_assets_passed"], "Step6C3-2A audit is incomplete")
        scripts = self.source / "6dof/scripts"
        source_receipts = read(ROOT / "6dof/results" / REMEDIATION / "source_hashes.json")
        for filename in ("core.py", "run.py"):
            rel = Path("6dof/scripts", STEP6A_SOURCES, filename)
            self.verify(rel, source_receipts[rel.as_posix()])
        historical_cpu = "8c8ecd81a28ae1da26f5170b09b3f493ecbea08e"
        for filename in ("shared.py", "train.py", "evaluate_pair.py"):
            path = Path("6dof/scripts", STEP6B_SOURCES, filename)
            self.verify(path, git_hash(historical_cpu, path))
        sys.path[:0] = [str(scripts / STEP6B_SOURCES), str(scripts / STEP6A_SOURCES)]
        historical_shared = importlib.import_module("shared")
        self.run = historical_shared.historic_run
        self.core = importlib.import_module("core")
        self.augmentation = importlib.import_module("augmentation")
        self.assess_action = importlib.import_module("train").action_audit
        self.collect = importlib.import_module("evaluate_pair").collect
        self.settings = read(self.verify(STEP6A / "protocol.json"))
        require(self.checked[STEP6A / "protocol.json"] == self.config["training_protocol_sha256"],
                "The archived Step6A protocol hash differs from the campaign lock")
        self.params = self.settings["training"]
        bundle = Path("6dof/outputs/se3_deeplie_pretrain_v1")
        for name in ("protocol_freeze.json", "data_sampling_manifest.json", "frozen_data.pt"):
            self.verify(bundle / name)
        _, self.poses, _ = self.core.load_data()
        self.reference_poses = read(AUDIT / "scene_seed_pairing_audit.json")["scene_data"]
        self.record = read(self.verify(STEP6A / "training_summary.json"))
        self.chart_settings = read(
            ROOT / "6dof/configs" / STEP6B_SOURCES / "protocol_lock.json"
        )["evaluation"]

    def verify(self, relative, expected=None):
        path = self.source / relative
        expected = self.files[relative] if expected is None else expected
        require(path.is_file(), f"Missing historical asset {path}")
        require(sha(path) == expected, f"SHA-256 mismatch for {path}")
        self.checked[relative] = expected
        return path

    def cell(self, scene, seed):
        train, val = (self.poses[scene, split] for split in ("train", "val"))
        for split, group in (("train", train), ("val", val)):
            fingerprint = hashlib.sha256(group["T"].numpy().tobytes()).hexdigest()
            require(fingerprint == self.reference_poses[scene][split]["pose_fingerprint"],
                    f"Pose fingerprint mismatch for {scene}/{split}")
        require(sorted(set(val["trajectory"])) == self.config["validation_trajectories"],
                f"Wrong validation trajectories for {scene}")
        normalizer = self.core.normalizer(train)
        frozen = self.reference_poses[scene]["normalizer"]
        require(np.allclose(normalizer["center"], frozen["center"], rtol=0, atol=1e-14)
                and abs(float(normalizer["scale"]) - frozen["scale"]) <= 1e-14,
                f"Wrong TRAIN normalizer for {scene}")
        return train, val, STEP6A / "formal" / scene / f"seed{seed}"

    def model(self, path, train):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = self.core.PoseRepresentation("C", **self.core.normalizer(train))
        normalizer = {key: value.clone() for key, value in model.normalizer.state_dict().items()}
        model.load_state_dict(checkpoint["model"], strict=True)
        require(all(torch.equal(value, model.normalizer.state_dict()[key]) for key, value in normalizer.items()),
                f"Checkpoint belongs to a different TRAIN normalizer: {path}")
        return model, checkpoint

    def recheck(self):
        for path, digest in self.audit_hashes.items():
            require(sha(path) == digest, f"Step6C3-2A audit changed: {path}")
        for path, digest in self.checked.items():
            require(sha(self.source / path) == digest, f"Historical input changed: {path}")


def replay(adjacent, config, seed):
    settings = config["augmentation"]
    rng = np.random.default_rng(np.random.SeedSequence(
        seed, spawn_key=tuple(settings["seed_sequence_spawn_key"])
    ))
    result = []
    for ids in adjacent:
        unique, slots = np.unique(ids, return_inverse=True)
        result.append(rng.integers(settings["rotations"], size=len(unique))[slots])
    return np.stack(result)


def git_hash(commit, path):
    blob = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{commit}:{path}"])
    return hashlib.sha256(blob).hexdigest()
