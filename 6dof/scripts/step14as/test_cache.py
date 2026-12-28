"""Synthetic cache integrity and feature tests. No predictions are published."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from step14a.assets import NAME, SCENE, sha, write
from step14a.metrics import relative
from .cache import (FEATURE_NAMES, LOG_FLOOR, MANIFEST_SHA256, extract_features,
                    load_split, verified_manifest)


def sample():
    c = np.tile(np.eye(4), (15, 1, 1))
    c[:, 0, 3] = 11. + np.arange(15).cumsum()
    K = np.tile(np.eye(3), (15, 1, 1))
    K[:, 0, 0] = np.arange(1, 16)
    K[:, 1, 1] = np.arange(10, 25)
    depth = np.zeros((15, 1, 2, 1), float)
    depth.flat[:7] = (1., 2., 5., 10., np.inf, np.nan, -2.)
    return c, K, depth


class CacheTests(unittest.TestCase):
    def test_archived_receipts_without_private_cache(self):
        archive = Path(__file__).resolve().parents[2] / "results" / NAME
        ids = set()
        for split in ("train", "val"):
            for row in verified_manifest(archive, split)["paths"].values():
                self.assertTrue(ids.isdisjoint(row["frame_ids"]))
                ids.update(row["frame_ids"])
                names = [f["name"] for f in row["identity"]["frames"]]
                self.assertEqual(names, [f"{i:06d}.png" for i in row["frame_ids"]])
                # Reconstruct only the original cache metadata, never camera predictions.
                meta = {k: v for k, v in row.items()
                        if k not in ("frame_ids", "cache_manifest_sha256", "gt_npz_sha256")}
                raw = (json.dumps(meta, indent=2) + "\n").encode()
                self.assertEqual(hashlib.sha256(raw).hexdigest(), row["cache_manifest_sha256"])
        self.assertEqual(ids, set(range(255)))
        with self.assertRaises(ValueError):
            verified_manifest(archive, "test")

    def test_linear_quantiles_then_log_and_global_invariance(self):
        c, K, depth = sample()
        features = extract_features(c, K, depth)
        self.assertEqual(tuple(features), FEATURE_NAMES)
        self.assertEqual(len(features), 8)
        np.testing.assert_allclose(list(features.values()),
                                   np.log([4., 17., 1.75, 3.5, 6.25, 4.25, 7.5, 10.75]))
        H = np.array([[0, -1, 0, 52], [1, 0, 0, -4], [0, 0, 1, 8], [0, 0, 0, 1]])
        self.assertEqual(extract_features(H @ c, K, depth), features)

    def test_stationary_and_missing_inputs(self):
        c, K, depth = sample()
        c[:] = c[0]
        f = extract_features(c, K, depth)
        np.testing.assert_equal(list(f.values())[-3:], [np.log(LOG_FLOOR)] * 3)
        with self.assertRaisesRegex(ValueError, "depth"):
            extract_features(c, K, np.zeros_like(depth))
        K[1, 1, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "focal"):
            extract_features(c, K, depth)

    def fixture(self, incorrect_pose=False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        manifest = dict(split="VAL", transforms_sha256="fixture", paths={})
        for i in range(3):
            c, K, depth = sample()
            c[:, 1, 3] = i + 1
            key = f"fixture_{i}"
            folder = root / SCENE / "val" / key
            folder.mkdir(parents=True)
            arrays = dict(c2w=c, w2c=np.linalg.inv(c)[:, :3], c2w_rel=relative(c), K=K, depth=depth)
            if incorrect_pose:
                arrays["w2c"][3, 0, 3] += .04
            np.savez(folder / "predictions.npz", **arrays)
            meta = dict(identity=dict(revision="fixture", weights_sha256="fixture"),
                        sha256=sha(folder / "predictions.npz"), raw_first_c2w=c[0].tolist(),
                        shapes={k: list(x.shape) for k, x in arrays.items()})
            write(folder / "manifest.json", meta)
            manifest["paths"][key] = dict(**meta, frame_ids=list(range(15 * i, 15 * i + 15)),
                                          cache_manifest_sha256=sha(folder / "manifest.json"))
        archive = root / "vggt_val_pose_manifest.json"
        write(archive, manifest)
        lock = patch.dict(MANIFEST_SHA256, val=sha(archive))
        lock.start()
        self.addCleanup(lock.stop)
        return root

    def test_load_without_gt_or_other_split_and_no_mutation(self):
        root = self.fixture()
        before = {f: sha(f) for f in root.rglob("*") if f.is_file()}
        poses, features, receipt = load_split(root, root, "val")
        json.dumps(receipt, allow_nan=False)
        self.assertEqual(len(receipt["paths"]), 3)
        self.assertEqual(set(poses), set(features))
        self.assertEqual(features["fixture_0"], features["fixture_2"])
        self.assertEqual(poses["fixture_2"][0, 1, 3], 3.)
        poses["fixture_2"][0, 1, 3] = 200.
        self.assertEqual(before, {f: sha(f) for f in root.rglob("*") if f.is_file()})

    def test_tampering_at_every_level_fails(self):
        root = self.fixture()
        folder = root / SCENE / "val" / "fixture_0"
        for file in (root / "vggt_val_pose_manifest.json", folder / "manifest.json",
                     folder / "predictions.npz"):
            raw = file.read_bytes()
            file.write_bytes(raw + b" ")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_split(root, root, "val")
            file.write_bytes(raw)

    def test_digest_match_cannot_mask_c2w_mismatch(self):
        root = self.fixture(incorrect_pose=True)
        with self.assertRaisesRegex(ValueError, "C2W consistency"):
            load_split(root, root, "val")


if __name__ == "__main__":
    unittest.main()
