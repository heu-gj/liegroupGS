"""Offline tests only. Invented pose sequences live in a temporary directory."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from . import scoring as s


def _path(mm, degrees, y=0.):
    t = np.arange(15)
    x = np.broadcast_to(np.eye(4), (15, 4, 4)).copy()
    x[:, 0, 3] = t * (100+mm) / 1000
    x[:, 1, 3] = t * y
    a = np.deg2rad(degrees*t)
    x[:, 0, 0] = x[:, 1, 1] = np.cos(a)
    x[:, 0, 1] = -np.sin(a)
    x[:, 1, 0] = np.sin(a)
    return x


def _fixture():
    gt, pred = {}, {}
    for split, indices in [("TRAIN", range(14)), ("VAL", range(14, 17))]:
        gt[split] = {f"fixture_{k}": _path(0, 0) for k in indices}
        pred[split] = {}
        for q, scales in [("L", (8, 4, 2, 3, 5)), ("R", (6, 3, 1, 2, 5))]:
            pred[split][q] = {m: {n: _path(mm, j) for n in gt[split]}
                              for j, (m, mm) in enumerate(zip(s.ARMS, scales))}
    return gt, pred


class TestScoring(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.figs = self.out / "plots"
        self.gt, self.p = _fixture()
        self.unit = np.sqrt(np.mean(np.arange(15)**2))

    def _rows(self, table):
        with (self.out / (table+".csv")).open(encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def evaluate(self):
        return s.evaluate(self.gt, self.p, self.out, self.figs)

    def test_pooled_paired_and_factorial(self):
        with patch.object(s, "_figures"):
            results = self.evaluate()
        self.assertEqual(results, json.loads((self.out / "scoring_summary.json").read_text()))
        self.assertEqual(len(results["paired"]["VAL"]), 21)
        self.assertEqual(len(self._rows("paired_comparison")), 21*(14+3+2))
        self.assertEqual(len(self._rows("paired_rpe")), 21*(14+3+2)*6)
        self.assertEqual(len(self._rows("leave_one_out")), 21*17)
        pooled = results["VAL"]["L"]["D1"]
        self.assertAlmostEqual(pooled[s.T], 3*self.unit)
        self.assertAlmostEqual(pooled[s.R], 3*self.unit)
        self.assertAlmostEqual(pooled[s.S], 0.)
        self.assertAlmostEqual(pooled[s.MR], 3*np.sqrt(np.mean(np.square(s.HORIZONS))))
        contrasts = results["factorial"]["VAL"][s.T]
        self.assertAlmostEqual(contrasts["L"]["structure_D_minus_M"], self.unit)
        self.assertAlmostEqual(contrasts["L"]["horizon_6_minus_1"], 0.)
        self.assertAlmostEqual(contrasts["L"]["interaction"], 4*self.unit)
        self.assertAlmostEqual(contrasts["R_minus_L"]["interaction"], self.unit)
        pairs = results["paired"]["VAL"]
        self.assertEqual(pairs["R_D1_vs_L_D1"][s.T]["improved"], 3)
        self.assertEqual(pairs["L_D1_vs_L_M1"][s.R]["worse"], 3)
        self.assertEqual(pairs["L_D1_vs_L_M1"][s.S]["tied"], 3)
        effect = next(r for r in self._rows("correction_input_effect") if r["split"] == "VAL"
                      and r["method"] == "D1" and r["trajectory"] == s.ALL)
        self.assertAlmostEqual(float(effect["effect_R_minus_L_"+s.T]), self.unit)

    def test_projection_matches_scalar_only_and_zero(self):
        g = np.stack([_path(0,0),_path(0,0)])
        x = np.stack([_path(12,0),_path(-100,0)])
        rows = s._position_decomposition(g,x,["scale","stationary"])
        self.assertAlmostEqual(rows["scale"]["residual_rms_mm"], 0.)
        self.assertAlmostEqual(rows["stationary"]["removable_rms_mm"], 0.)
        for row in rows.values():
            self.assertAlmostEqual(row[s.T]**2,row["residual_rms_mm"]**2+row["removable_rms_mm"]**2)

    def test_omit_trajectory_sign_and_shapes(self):
        pred = self.p["VAL"]["L"]
        for j, n in enumerate(self.gt["VAL"]):
            pred["M1"][n] = _path(20 if j == 0 else 1, 1)
            pred["D1"][n] = _path(0, 1, .002)
        with patch.object(s, "_figures"):
            report = self.evaluate()
        row = report["paired"]["VAL"]["L_D1_vs_L_M1"]
        self.assertAlmostEqual(row[s.T]["delta"], (2 - np.sqrt(402/3))*self.unit)
        self.assertEqual(row[s.T]["improved"], 1)
        self.assertEqual(row[s.T]["worse"], 2)
        self.assertEqual(row[s.T]["omission_worse"], 1)
        self.assertAlmostEqual(row[s.T]["omission_max"], self.unit)
        self.assertEqual(row[s.S]["worse"], 3)
        self.assertIn("L 的 D1−M1 平移", (self.out/"diagnosis.md").read_text(encoding="utf-8"))

    def test_reject_bad_design_and_mismatched_sources(self):
        val = self.p["VAL"]
        v = val["L"].pop("M1")
        self.assertRaises(ValueError, self.evaluate)
        val["L"]["M1"] = v
        key = next(iter(self.gt["VAL"]))
        original = val["R"]["base"][key]
        val["R"]["base"][key] = _path(3, 0, .02)
        self.assertRaises(ValueError, self.evaluate)
        val["R"]["base"][key] = original
        val["L"]["M1"][key][0, 0, 3] = .2
        self.assertRaises(ValueError, self.evaluate)
        self.assertFalse(any(self.out.iterdir()))

    def test_plot_formats_and_horizons(self):
        self.evaluate()
        rows = [r for r in self._rows("multihorizon_rpe") if r["trajectory"] == s.ALL and
                r["split"] == "VAL" and r["scale_source"] == "L" and r["method"] == "M1"]
        self.assertEqual(len(rows), 6)
        for row in rows:
            k = int(row["k"])
            self.assertEqual(int(row["pairs"]), 3*(15-k))
            self.assertAlmostEqual(float(row[s.RR]), k)
        self.assertEqual(len(list(self.figs.glob("*.png"))), 3)
        for path in self.figs.glob("*.png"):
            with Image.open(path) as image:
                np.testing.assert_allclose(image.info["dpi"], [300, 300], atol=.01)
            self.assertTrue(path.with_suffix(".pdf").read_bytes().startswith(b"%PDF-"))


if __name__ == "__main__":
    unittest.main()
