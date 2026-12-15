#!/usr/bin/env python3
"""Dependency-free static tests for E3_protocol_v1."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
import importlib.util
import sys

spec = importlib.util.spec_from_file_location("e3_protocol_v1", ROOT / "scripts/evaluate_e3_protocol_v1.py")
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
assert spec.loader is not None
spec.loader.exec_module(module)


class E3ProtocolV1StaticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config_path = ROOT / "configs/E3_protocol_v1.json"
        cls.config = json.loads(cls.config_path.read_text())

    def test_protocol_is_independent(self):
        self.assertEqual(self.config["protocol_version"], "E3_protocol_v1")
        self.assertEqual(self.config["output_dir"], "outputs/E3_protocol_v1")
        self.assertNotIn("outputs/LiePoseGS/step13", self.config["output_dir"])

    def test_split_contract(self):
        result = module.static_preflight(self.config_path)
        self.assertEqual(result["status"], "static_passed")
        names = {check["name"] for check in result["checks"]}
        self.assertIn("core_split_disjoint", names)
        self.assertIn("test_not_in_core_train", names)
        self.assertIn("test_not_in_core_val", names)
        self.assertTrue(all(check["passed"] for check in result["checks"]))

    def test_modes_are_explicit_in_source_and_config(self):
        source = (ROOT / "scripts/evaluate_e3_protocol_v1.py").read_text()
        self.assertIn("estimated_pose", source)
        self.assertIn("oracle_camera", source)
        self.assertIn("mode_A", self.config["protocol_notes"])
        self.assertIn("mode_B", self.config["protocol_notes"])
        self.assertIn("mode_C", self.config["protocol_notes"])
        self.assertFalse(self.config["test_time_refinement"])
        self.assertEqual(self.config["supported_modes"], ["estimated_pose", "estimated_camera", "oracle_camera"])

    def test_protected_artifacts_exist_and_are_fingerprinted(self):
        result = module.static_preflight(self.config_path)
        protected = result["protected_sha256"]
        self.assertIn("configs/step13_lieposegs.json", protected)
        self.assertIn("outputs/PoseEncoder_Pretrain/step12/step12_frozen_interface.pt", protected)
        self.assertIn("outputs/LiePoseGS/step13/core_v1/data_protocol.json", protected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
