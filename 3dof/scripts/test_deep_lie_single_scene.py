#!/usr/bin/env python3
"""Focused CPU tests for layout safety and the single-scene read adapter."""

from pathlib import Path
import pickle
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.deep_lie_single_scene import (  # noqa: E402
    SingleSceneAdapter, build_layout, key_from_pose, legacy_scope, neighbor_table,
)


class SingleSceneTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        self.raw, self.layout = root / "raw", root / "layout"
        self.raw.mkdir()
        self.poses = {i: (0.005 + (i - 1) * 0.01, 0.005, 1.1) for i in range(1, 5)}
        self.poses[5] = (0.0151, 0.005, 1.1001)
        for index in self.poses:
            color = 110 if index in (4, 5) else 30 + index * 20
            Image.new("RGB", (16, 16), (color, color, color)).save(self.raw / f"{index}.jpg")
        self.train = {key_from_pose(self.poses[i]): (f"{i}.jpg", self.poses[i]) for i in range(1, 5)}
        self.test = {key_from_pose(self.poses[5]): ("5.jpg", self.poses[5])}
        for mode, table in (("train", self.train), ("test", self.test)):
            with (self.raw / f"{mode}_meta.json").open("wb") as handle:
                pickle.dump(table, handle)
        build_layout(self.layout, self.raw)

    def test_layout_idempotent_without_replacing_other_target(self):
        link = build_layout(self.layout, self.raw)
        self.assertTrue(link.is_symlink())
        self.assertEqual(link.resolve(), self.raw)
        other = self.raw.parent / "other"
        other.mkdir()
        with self.assertRaises(FileExistsError):
            build_layout(self.layout, other)
        self.assertEqual(link.resolve(), self.raw)

    def test_pose_and_byte_duplicate_filters_do_not_remove_all_shared_keys(self):
        before = {path.name: path.read_bytes() for path in self.raw.iterdir()}
        reader = SingleSceneAdapter(self.layout, {3}, set())
        self.assertEqual(len(reader.pose_filtered_train), 3)
        self.assertEqual(len(reader.tables["train"]), 2)
        self.assertEqual(reader.duplicate_image_matches, {4: [5]})
        self.assertIn(key_from_pose(self.poses[2]), reader.tables["train"])
        self.assertIn(key_from_pose(self.poses[2]), reader.tables["test"])
        self.assertEqual(before, {path.name: path.read_bytes() for path in self.raw.iterdir()})

    def test_exact_heldout_pose_is_excluded(self):
        reader = SingleSceneAdapter(self.layout, set(), {self.poses[1]})
        self.assertNotIn(key_from_pose(self.poses[1]), reader.tables["train"])

    def test_both_original_variants_and_minimal_test_schema_adaptation(self):
        for variant, expected in (("diff", 4), ("nerf", 2)):
            with self.subTest(variant=variant):
                scope = legacy_scope(variant)
                original = scope["dataloader"](str(self.layout), 16, 16)
                self.assertEqual(original.get_num_ins(), 1)
                with self.assertRaises((ValueError, TypeError)):
                    original.get_item(0, 1, mode="test")
                reader = SingleSceneAdapter(self.layout, {3}, set(), variant, 16, 16)
                np.random.seed(20261020)
                images, poses = reader.get_item(2, mode="train")
                self.assertEqual(images.shape, (expected, 16, 16, 3))
                self.assertTrue(all(tuple(pose) in (self.poses[1], self.poses[2]) for pose in poses))
                test_images, test_poses = reader.get_item(1, mode="test")
                self.assertEqual(test_images.shape, (1, 16, 16, 3))
                self.assertTrue(np.array_equal(test_poses[0], self.poses[5]))

    def test_missing_image_and_invalid_mode_fail(self):
        reader = SingleSceneAdapter(self.layout, {3}, set())
        with self.assertRaises(ValueError):
            reader.get_item(1, mode="validation")
        (self.raw / "1.jpg").unlink()
        with self.assertRaises(FileNotFoundError):
            reader.read_record(key_from_pose(self.poses[1]))

    def test_keys_use_truncation_and_no_periodic_neighbor_wrap(self):
        self.assertEqual(key_from_pose((-0.009, 0.009, 359.9)), (0, 0, 719))
        neighbors = neighbor_table({(0, 0, 0): None, (0, 0, 719): None, (1, 0, 1): None})
        self.assertEqual(neighbors[(0, 0, 719)], [])
        self.assertEqual(neighbors[(0, 0, 0)], [(1, 0, 1)])


if __name__ == "__main__":
    unittest.main()
