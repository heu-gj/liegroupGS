"""Prediction-integrity barrier and exact paired evaluation design."""

import unittest
from unittest.mock import patch
from . import evaluate as e
from .run import assets, ARMS, read, U_SHA


class Seal(unittest.TestCase):
    def test_missing_output_blocks_scoring(self):
        incomplete = read(e.MANIFEST)
        incomplete["files"].pop("VAL_U-D1-V5.npz")
        with patch.object(e, "read", return_value=incomplete), patch.object(
            assets, "labels"
        ) as labels:
            with self.assertRaises(AssertionError):
                e.score()
            labels.assert_not_called()

    def test_hash_mismatch_blocks_scoring(self):
        incomplete = read(e.MANIFEST)
        incomplete["files"]["TRAIN_U0.npz"] = "bad"
        with patch.object(e, "read", return_value=incomplete), patch.object(
            assets, "labels"
        ) as labels:
            with self.assertRaises(AssertionError):
                e.labels({}, "VAL")
            labels.assert_not_called()

    def test_sealed_prediction_integrity(self):
        m = read(e.MANIFEST)
        self.assertFalse(m["explicit_scale_recovery"])
        self.assertEqual(len(e.frozen_arrays()), 38)
        self.assertEqual(max(m["historical_max_abs"].values()), 0.0)
        self.assertTrue(all(v["passed"] for v in m["eq"].values()))
        for s, h in U_SHA.items():
            self.assertEqual(m["files"][s + "_U0.npz"], h)

    def test_matched_comparisons(self):
        paired = [(a, b) for group, a, b in e.comparisons() if group == "u_vs_r"]
        self.assertEqual(len(paired), 18)
        self.assertEqual(set(paired), {("R" + u[1:], u) for u in ARMS})
