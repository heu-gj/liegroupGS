"""Synthetic scoring fixtures. All outputs are written to a disposable folder."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from . import scoring as s


def _path(scale, degrees):
    poses = np.tile(np.eye(4), (15, 1, 1))
    x = np.arange(15)
    poses[:, 0, 3] = x * .01 * scale
    a = np.deg2rad(degrees * x)
    poses[:, 0, 0] = poses[:, 1, 1] = np.cos(a)
    poses[:, 0, 1] = -np.sin(a)
    poses[:, 1, 0] = np.sin(a)
    return poses


def _batch(indices, mode):
    gt = {f"traj_{i:03d}": _path(2, 0) for i in indices}
    pred = {"B0": {n: _path(1, 2) for n in gt}, "B0-S": {n: _path(2.3, 2) for n in gt},
            "B0-L": {n: _path(2 if i % 3 else 1.6, 2) for i, n in enumerate(gt)}}
    if mode != "scale_only":
        for i, m in enumerate(s.ARMS):
            pred[m] = {n: _path(1 if mode == "rotation" else 2, 2-i) for n in gt}
    return gt, pred


class ScoringTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.figs = self.out / "figures"

    def score(self, mode):
        return s.evaluate(*_batch(range(14), mode), *_batch(range(14, 17), mode),
                          self.out, self.figs, mode)

    def rows(self, stem):
        with (self.out / (stem + ".csv")).open(encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def test_estimates_and_figures(self):
        result = self.score("scale_only")
        self.assertEqual(result, json.loads((self.out / "scoring_summary.json").read_text()))
        self.assertIsNone(result["reference"])
        self.assertEqual(set(result["VAL"]), set(s.SCALE))
        y = result["VAL"]["B0-L"]
        self.assertAlmostEqual(y[s.T], 4*np.sqrt(np.mean(np.arange(15)**2)/3))
        self.assertAlmostEqual(y["median_trajectory_mm"], 0)
        self.assertEqual(y["worst_id_mm"], "traj_014")
        self.assertIsNone(result["VAL"]["B0"][s.T])
        counts = result["paired"]["VAL"]["B0-L_vs_B0-S"][s.T]
        self.assertEqual((counts["improved"], counts["worse"]), (2, 1))
        self.assertEqual(len(list(self.figs.glob("*.png"))), 3)
        for image in self.figs.glob("*.png"):
            with Image.open(image) as im:
                np.testing.assert_allclose(im.info["dpi"], [300, 300], atol=.01)
            self.assertTrue(image.with_suffix(".pdf").read_bytes().startswith(b"%PDF-"))
        self.assertIn("未选择模型", (self.out / "diagnosis.md").read_text(encoding="utf-8"))

    def test_nonmetric_rotation_and_relative_errors(self):
        with patch.object(s, "_plot"):
            result = self.score("rotation")
        self.assertEqual(result["reference"], "B0")
        for m in s.ARMS:
            self.assertIsNone(result["VAL"][m][s.T])
            self.assertIsNone(result["VAL"][m][s.MT])
            self.assertAlmostEqual(result["VAL"][m][s.S], result["VAL"]["B0"][s.S])
        self.assertAlmostEqual(result["VAL"]["B3"][s.R], 0.)
        d = result["paired"]["VAL"]["B3_vs_B0"]
        self.assertAlmostEqual(d["delta_"+s.MR], -2*np.sqrt(np.mean(np.square(s.HORIZONS))))
        self.assertGreater(result["VAL"]["B0"][s.MS], 0)
        self.assertAlmostEqual(result["VAL"]["B3"][s.MS], 0)
        pooled = [r for r in self.rows("paired_rpe") if r["split"] == "VAL" and
                  r["reference"] == "B0" and r["candidate"] == "B3" and r["trajectory"] == "ALL"]
        self.assertEqual(len(pooled), 6)
        for r in pooled:
            k = int(r["k"])
            self.assertEqual(int(r["pairs"]), 3*(15-k))
            self.assertAlmostEqual(float(r["delta_"+s.RR]), -2*k)
            self.assertEqual(r["delta_"+s.RT], "")
        self.assertIn("非公制旋转", (self.out / "diagnosis.md").read_text(encoding="utf-8"))

    def test_metric_reference_and_signed_differences(self):
        with patch.object(s, "_plot"):
            result = self.score("metric")
        self.assertEqual(result["reference"], "B0-L")
        d = result["paired"]["VAL"]
        self.assertNotIn("B3_vs_B0", d)
        self.assertNotIn("B3_vs_B0-S", d)
        self.assertAlmostEqual(d["B3_vs_B0-L"]["delta_"+s.T], -result["VAL"]["B0-L"][s.T])
        self.assertLess(d["B3_vs_B1"]["delta_"+s.R], 0)
        self.assertLess(d["B3_vs_B2"]["delta_"+s.R], 0)
        self.assertEqual(len(self.rows("paired_comparison")), (14+3+2)*6)
        self.assertEqual(len(self.rows("multihorizon_rpe")), (14+3+2)*6*6)

    def test_zero_radius_shape_and_invalid_scale(self):
        gt, p = _batch(range(14), "scale_only")
        n = "traj_000"
        p["B0-L"][n] = _path(-2., 2.)
        self.assertRaises(ValueError, s._validated, gt, p, s.SCALE, "scale_only")
        for m in s.SCALE:
            p[m][n] = _path(0, 2)
        gt[n] = _path(0, 0)
        names, labels, pred = s._validated(gt, p, s.SCALE, "scale_only")
        scores, _ = s._score(labels, pred["B0"], "B0", "scale_only", names)
        self.assertEqual(scores[n][s.S], 0.)
        self.assertEqual(scores[n][s.MS], 0.)
        self.assertGreater(scores[n][s.R], 0.)

    def test_invalid_modes_splits_and_mutated_inputs(self):
        g, p = _batch(range(14), "rotation")
        h, q = _batch(range(14, 17), "rotation")
        for mode in ("scale_only", "other"):
            self.assertRaises(ValueError, s.evaluate, g, p, h, q, self.out, self.figs, mode)
        self.assertRaises(ValueError, s.evaluate, g, p, *_batch(range(3), "rotation"),
                          self.out, self.figs, "rotation")
        for method, frame in [("B1", 2), ("B0-L", 4), ("B0-S", 0)]:
            copy = p[method]["traj_000"].copy()
            p[method]["traj_000"][frame, 1, 3] += .01
            self.assertRaises(ValueError, s.evaluate, g, p, h, q, self.out, self.figs, "rotation")
            p[method]["traj_000"] = copy
        self.assertFalse(any(self.out.iterdir()))


if __name__ == "__main__":
    unittest.main()
