#!/usr/bin/env python3
"""Static tests for E3_protocol_v2_unknown_pose."""
from __future__ import annotations
import json
from pathlib import Path
import unittest
import importlib.util
import sys

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("e3v2", ROOT / "scripts/evaluate_e3_protocol_v2_unknown_pose.py")
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
assert spec.loader is not None
spec.loader.exec_module(module)

class E3V2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config_path = ROOT / "configs/E3_protocol_v2_unknown_pose.json"
        cls.config = json.loads(cls.config_path.read_text())

    def test_audit_passes(self):
        result = module.audit_protocol(self.config_path, ROOT / "outputs/E3_protocol_v2_unknown_pose")
        self.assertEqual(result["status"], "audit_passed")
        self.assertTrue(all(row["passed"] for row in result["checks"]))

    def test_modes_and_output_are_independent(self):
        self.assertEqual(self.config["protocol_version"], "E3_protocol_v2_unknown_pose")
        self.assertEqual(self.config["supported_modes"], ["direct_unknown_pose", "estimated_camera_unknown_pose", "oracle_camera"])
        self.assertNotIn("E3_protocol_v1", self.config["output_dir"])

    def test_interface_contract(self):
        result = module.audit_protocol(self.config_path, ROOT / "outputs/E3_protocol_v2_unknown_pose")
        self.assertEqual(result["interface_shapes"]["location"], [1, 96])
        self.assertEqual(result["interface_shapes"]["view"], [1, 96])
        self.assertEqual(result["interface_shapes"]["concat"], [1, 192])
        self.assertEqual(result["interface_shapes"]["decoder_output"], [1, 4])
        self.assertTrue(result["decoder_interface_equal"])

    def test_gpu_gate_is_required_for_formal_runtime(self):
        self.assertTrue(self.config["renderer_backend"] == "gsplat")
        self.assertEqual(self.config["physical_gpu"], 2)
        self.assertFalse(self.config["test_time_rgb_refinement"])

if __name__ == "__main__":
    unittest.main(verbosity=2)
