"""Manufactured SE(3) fixtures for unit tests only, never experimental scores."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from . import metrics as m


def path(scale=1.):
    x = np.repeat(np.eye(4)[None], 15, 0)
    s = np.linspace(0, 1, len(x))
    x[:, :3, 3] = np.stack((s, s**2, s**3), axis=-1) * scale
    return x


def rot(degrees):
    a = np.deg2rad(degrees)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


class MetricTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)

    def test_sim3_scale_diagnostic_cannot_fix_baseline(self):
        gt = {"a": path()}
        raw = {"a": path(.5)}
        a = m.scale_audit(gt, raw, self.out)
        self.assertFalse(a["allow_training"])
        self.assertEqual(a, json.loads((self.out / "vggt_scale_audit.json").read_text()))
        b = a["TRAIN"]["a"]
        self.assertGreater(b["raw"]["ate_m"], b["se3_diagnostic"]["ate_m"])
        self.assertGreater(b["se3_diagnostic"]["ate_m"], .1)
        self.assertAlmostEqual(b["sim3_diagnostic"]["ate_m"], 0)
        self.assertAlmostEqual(b["sim3_diagnostic"]["scale_to_gt"], 2.)
        np.testing.assert_array_equal(raw["a"], path(.5))

    def test_train_only_and_pose_gauge(self):
        x = path()
        h = np.eye(4)
        h[:3, :3] = rot(49.)
        h[:3, 3] = [1, 2, -5]
        a = m.scale_audit({"a": x}, {"a": h @ x}, self.out,
                          val_gt={"b": x}, val_raw={"b": path(12)})
        self.assertTrue(a["allow_training"])
        self.assertAlmostEqual(a["TRAIN"]["a"]["raw"]["ate_m"], 0)
        self.assertAlmostEqual(a["VAL"]["b"]["sim3_diagnostic"]["scale_to_gt"], 1/12)
        self.assertGreater(a["VAL"]["b"]["raw"]["ate_m"], 1)
        # A different world alignment for B3 alone must be penalized.
        p = {k: {"a": h @ x} for k in m.METHODS}
        p["B3"]["a"] = x
        _, g, poses = m.canonical({"a": x}, p)
        self.assertLess(m.errors(g, poses["B0"])[0].max(), 1e-10)
        self.assertGreater(m.errors(g, poses["B3"])[0].max(), 1)

    def test_degenerate_motion_and_variable_scale(self):
        self.assertFalse(m.scale_audit({"a": path()}, {"a": path(0)}, self.out)["allow_training"])
        gs = {i: path() for i in range(14)}
        xs = {i: path(1.08 if i % 2 else .92) for i in gs}
        a = m.scale_audit(gs, xs, self.out)
        self.assertFalse(a["allow_training"])
        self.assertIn("Q3/Q1", a["reasons"][0])
        line = path()
        line[:, 1:3, 3] = 0
        diag = m.scale_audit({"a": line}, {"a": line}, self.out)["TRAIN"]["a"]
        self.assertFalse(diag["rotation_fit_unique"])
        self.assertIsNone(diag["se3_diagnostic"]["rotation_rmse_deg"])

    def test_proper_rotation_and_geodesic(self):
        x, y = path(), path()
        y[:, :3, 3] = x[:, :3, 3] @ rot(15).T
        a = m.scale_audit({"a": x}, {"a": y}, self.out)["TRAIN"]["a"]
        self.assertAlmostEqual(a["se3_diagnostic"]["rotation_rmse_deg"], 15.)
        self.assertAlmostEqual(a["se3_diagnostic"]["ate_m"], 0.)
        for degrees in (0., 1e-7, 26., 90., 179.99999999, 180.):
            y[:, :3, :3] = rot(degrees)
            np.testing.assert_allclose(m.errors(x, y)[1], degrees, atol=1e-10)
        y[:, 0, 3] *= -1
        diag = m.scale_audit({"a": x}, {"a": y}, self.out)["TRAIN"]["a"]
        self.assertAlmostEqual(np.linalg.det(diag["sim3_diagnostic"]["rotation"]), 1.)

    def test_malformed_inputs(self):
        self.assertRaises(ValueError, m.canonical, {"a": path()}, {})
        self.assertRaises(ValueError, m.scale_audit, {"a": path()}, {"b": path()}, self.out)
        self.assertRaises(ValueError, m.checked, path()[:-1])
        for bad in (-1., 0., np.nan):
            x = path()
            x[7, 1, 1] = bad
            self.assertRaises(ValueError, m.checked, x)

    def test_pooling_rpe_and_deltas(self):
        gt = {k: path(0) for k in ("a", "b")}
        pred = {method: {k: x.copy() for k, x in gt.items()} for method in m.METHODS}
        y = pred["B0"]["b"]
        for i in range(15):
            y[i, :3, :3] = rot(i * 2)
            y[i, 0, 3] = .001 * i
        scores = m.evaluate(gt, pred, gt, pred, self.out)["VAL"]
        expected = np.sqrt(np.sum(np.arange(15)**2) / 30)
        self.assertAlmostEqual(scores["B0"]["translation_rmse_mm"], expected)
        self.assertAlmostEqual(scores["B0"]["rotation_rmse_deg"], 2*expected)
        self.assertAlmostEqual(scores["B3"]["correction_rms_mm"], expected)
        for k in m.HORIZONS:
            row = m.rpe(path(0)[None], y[None], k)
            self.assertEqual(row["pairs"], 15-k)
            self.assertAlmostEqual(row["translation_rpe_mm"], k)
            self.assertAlmostEqual(row["rotation_rpe_deg"], 2*k)
        with (self.out / "paired_comparison.csv").open() as f:
            row = next(r for r in csv.DictReader(f) if r["split"] == "VAL" and
                       r["reference"] == "B0" and r["candidate"] == "B3" and r["trajectory"] == "ALL")
        self.assertAlmostEqual(float(row["delta_translation_rmse_mm"]), -expected)
        with (self.out / "direction_diagnostics.csv").open() as f:
            row = next(r for r in csv.DictReader(f) if r["trajectory"] == "b")
        self.assertEqual(row["needed_translation_axis"], "-x")
        self.assertEqual(row["needed_rotation_axis"], "-z")

    def test_pilot_plots_temp_only(self):
        from PIL import Image
        from .plots import make_figures

        gt = {f"fixture_{i}": path(1+i*.1) for i in range(3)}
        preds = {mth: {k: path(1+i*.1+j*.02) for i, k in enumerate(gt)}
                 for j, mth in enumerate(m.METHODS)}
        make_figures(gt, preds, self.out, scene="fixture")
        files = sorted(self.out.glob("*.png"))
        self.assertEqual(len(files), 7)
        for png in files:
            with Image.open(png) as im:
                np.testing.assert_allclose(im.info["dpi"], [300, 300], atol=.01)
            self.assertTrue(png.with_suffix(".pdf").read_bytes().startswith(b"%PDF-"))


if __name__ == "__main__":
    unittest.main()
