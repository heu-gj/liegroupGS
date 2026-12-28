"""Independent numerical checks for the scale-only error curve and nested fit."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from step14a.assets import read
from step14a.metrics import _diagnostics, relative
from . import archived, scale


class ScaleTests(unittest.TestCase):
    def test_scoring_from_sufficient_statistics(self):
        rng = np.random.default_rng(297)
        for _ in range(50):
            x = np.tile(np.eye(4), (15,1,1))
            y = x.copy()
            x[:, :3, 3] = rng.normal(size=(15,3)).cumsum(0)
            y[:, :3, 3] = 2*x[:, :3, 3] + rng.normal(size=(15,3))
            row = _diagnostics(relative(y),relative(x))
            target = archived.archived_target(row)
            direct = scale.Target.from_paths(x,y)
            for f in (0.1, 1., 2., 6.):
                pred = scale.apply_scale(x,f)
                e = pred[:,:3,3] - relative(y)[:,:3,3]
                self.assertAlmostEqual(target.squared_error(f), float((e*e).sum(1).mean()), places=8)
                self.assertAlmostEqual(direct.projection, target.projection, places=10)

    def test_held_out_feature_and_label_isolation(self):
        rows, targets, entry = archived.audit(Path(__file__).resolve().parents[2])
        features = archived.features(rows["TRAIN"])
        ids = entry["split"]["train"]
        key = sorted(features)[0]
        def fit():
            return scale.crossfit(features, targets, archived.COLUMNS, ids)
        baseline = fit()
        targets[key] = scale.Target(1, 3, 10)
        changed = fit()
        for field in ("oof_shared","oof_learned","folds"):
            self.assertEqual(baseline[field][key],changed[field][key])
        features[key] = {archived.COLUMNS[0]: 0.}
        self.assertEqual(fit()["folds"][key],baseline["folds"][key])
        features[key]["gt_radius"] = 1
        with self.assertRaisesRegex(ValueError,"schema"):
            fit()
        with self.assertRaisesRegex(ValueError,"fourteen"):
            scale.crossfit(features,targets,archived.COLUMNS,entry["split"]["val"])

    def test_archive_replay_and_prediction_field_whitelist(self):
        root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            stats = archived.derive(root,out)
            self.assertFalse(stats["controls_main_experiment"])
            self.assertAlmostEqual(stats["scores"]["TRAIN"]["B0-S"]["pooled_mm"],452.708059,places=5)
            self.assertAlmostEqual(stats["scores"]["TRAIN"]["B0-R"]["pooled_mm"],327.682537,places=5)
            model = read(out/"radius_model.json")["final"]
            rows = archived.audit(root)[0]["VAL"]
            clean = {k:{"rms_radius_vggt_native":r["rms_radius_vggt_native"]} for k,r in rows.items()}
            self.assertEqual(archived.features(rows),archived.features(clean))
            values = scale.predict(model,archived.features(clean))
            self.assertEqual(values,read(out/"frozen_scales.json")["VAL"]["B0-R"])

    def test_double_gate_cannot_pass_with_median_alone(self):
        targets = {str(i):scale.Target(1.,1.,1.) for i in range(14)}
        s = dict.fromkeys(targets,2.)
        better = dict.fromkeys(targets,1.1)
        fit = dict(oof_shared=s, oof_learned=better)
        self.assertTrue(scale.gate(fit,targets)["passed"])
        better["0"] = 10.
        self.assertFalse(scale.gate(fit,targets)["passed"])
        fit["oof_learned"] = s
        self.assertFalse(scale.gate(fit,targets)["passed"])
