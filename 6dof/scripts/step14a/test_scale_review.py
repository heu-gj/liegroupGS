import tempfile
import unittest
from pathlib import Path

import numpy as np

from .assets import read
from .scale_review import diagnose_scale
from .test_metrics import path


class ScaleReviewTests(unittest.TestCase):
    def test_no_self_calibration(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            gt = {str(i): path(1.) for i in range(14)}
            raw = {str(i): path(.5) for i in range(14)}
            gt["0"] = path(3.)
            before = raw["0"].copy()
            diagnose_scale(gt, raw, out)
            a = read(out / "scale_review_train_only.json")
            self.assertFalse(a["allow_training"])
            self.assertFalse(a["applied_to_predictions"])
            self.assertAlmostEqual(a["paths"]["0"]["held_out_train_scale"], 2.)
            self.assertAlmostEqual(a["paths"]["0"]["own_projection_scale"], 6.)
            self.assertGreater(a["paths"]["0"]["held_out_train_rmse_mm"], 0)
            np.testing.assert_array_equal(before, raw["0"])
            raw["1"] = path(0.)
            diagnose_scale(gt, raw, out)
            b = read(out / "scale_review_train_only.json")
            self.assertLess(b["complete_folds"], 14)
            self.assertNotIn("pooled_held_out_train_mm", b)
