"""Synthetic checks. Temporary models and scores are discarded after each test.

Set STEP14AS_FULL_CHECK=1 to run 100+1000 updates per arm and mode on CPU.
Both test lengths use the same random D1 and synthetic paths, never real assets.
"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from src.cameras.se3 import inverse, se3_exp, so3_log
from src.se3_deeplie_v1.representation import PoseRepresentation
from step14a import train
from step14a.assets import digest, read
from .correction import RotationCorrector, predict, train_and_freeze


class CorrectionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.root = Path(tmp.name)
        torch.set_num_threads(1)
        torch.manual_seed(6501)
        self.d1 = PoseRepresentation("C", [.15, -.4, .2], 1.77)
        with torch.no_grad():
            self.d1.gauge_upper.normal_(std=.08)
        self.gt = se3_exp(torch.randn(17, 15, 6, dtype=torch.float64).cumsum(1) * .08)
        self.raw = self.gt @ se3_exp(torch.randn(17, 15, 6, dtype=torch.float64) * .01)

    @staticmethod
    def paths(x, val=False):
        return {f"traj_{i:03d}": v.numpy().copy() for i, v in enumerate(x)
                if (i in (6, 8, 13)) == val}

    def test_rotation_shape_and_world_gauge(self):
        x = self.raw[:4]
        scaled = x.clone()
        scaled[..., :3, 3] *= torch.tensor([.17, .4, 2., 5.])[:, None, None]
        h = se3_exp(torch.randn(4, 1, 6, dtype=x.dtype))
        for arm in train.ARMS:
            model = RotationCorrector(arm, self.d1).double()
            a, d = model(x)
            b, e = model(h @ scaled)
            self.assertTrue(torch.equal(a[:, 0], x[:, 0]))
            self.assertTrue(torch.equal(a[..., :3, 3], x[..., :3, 3]))
            self.assertTrue(torch.equal(d[..., :3], torch.zeros_like(d[..., :3])))
            torch.testing.assert_close(b[..., :3, :3], (h @ a)[..., :3, :3], atol=1e-11, rtol=0)
            torch.testing.assert_close(e, d, atol=1e-11, rtol=0)
            shape = model.prior.normalizer.features(model.chart(x))[..., :3]
            torch.testing.assert_close(shape.square().sum(-1).mean(-1), torch.ones(4, dtype=x.dtype))
            static = x.clone()
            static[..., :3, 3] = x[:, :1, :3, 3]
            self.assertTrue(torch.isfinite(model(static)[0]).all())
            self.assertEqual(model.head[-1].out_features, 3)

    def test_loss_ignores_gt_centres_and_matches_rotation_reference(self):
        x, y = self.raw[:2], self.gt[:2]
        changed = y.clone()
        changed[..., :3, 3] = torch.randn_like(changed[..., :3, 3]) * 100
        for arm in train.ARMS:
            model = RotationCorrector(arm, self.d1).double()
            terms = model.losses(x, y)
            torch.testing.assert_close(terms, model.losses(x, changed), atol=0, rtol=0)
            corrected, _ = model(x)
            motion = []
            for k in model.horizons:
                ref = inverse(y[:, :-k]) @ y[:, k:]
                est = inverse(corrected[:, :-k]) @ corrected[:, k:]
                residual = so3_log((inverse(ref) @ est)[..., :3, :3])
                motion.append((residual / model.units[3:]).square().sum(-1).mean())
            torch.testing.assert_close(terms["motion"], torch.stack(motion).mean())
            sum(terms.values()).backward()
            for name, p in model.named_parameters():
                self.assertIsNotNone(p.grad, name)
                self.assertTrue(torch.isfinite(p.grad).all() and p.grad.norm() > 0, name)

    def test_reject_val_even_when_count_matches(self):
        mixed = self.paths(self.raw)
        mixed["traj_006"] = mixed.pop("traj_000")
        with self.assertRaisesRegex(ValueError, "TRAIN trajectories"):
            train_and_freeze(self.d1, mixed, mixed, self.root, self.root, "cpu", "rotation")
        self.assertFalse(any(self.root.iterdir()))

    def test_paired_training_reload_and_prediction(self):
        original = digest(self.d1.state_dict())
        val = self.paths(self.raw, val=True)
        full = os.getenv("STEP14AS_FULL_CHECK") == "1"
        smoke, pilot = (100, 1000) if full else (1, 2)
        for mode in ("rotation", "metric"):
            out = self.root / mode
            with patch.multiple(train, SMOKE=smoke, PILOT=pilot):
                models = train_and_freeze(self.d1, self.paths(self.raw), self.paths(self.gt),
                                          out, self.root, "cpu", mode)
            self.assertEqual(original, digest(self.d1.state_dict()))
            self.assertTrue(read(out / "correction_checkpoint_manifest.json")["frozen"])
            for phase in ("smoke", "pilot"):
                result = read(out / f"{phase}_metrics.json")
                self.assertTrue(result["passed"])
                self.assertEqual(result["identity"]["mode"], mode)
                self.assertFalse(set(result["identity"]["train_paths"]) & set(val))
                for row in result["arms"].values():
                    self.assertEqual(row["steps"], smoke if phase == "smoke" else pilot)
                    self.assertEqual(row["calibration"]["trajectories"], 14)
                    self.assertEqual(row["calibration"]["split"], "TRAIN")
                    self.assertTrue(all(row["gates"].values()))
            preds, eq = predict(models, val, "cpu", mode)
            self.assertEqual(set(preds), {"B0", "B1", "B2", "B3"})
            for name in val:
                np.testing.assert_array_equal(preds["B0"][name], val[name])
            for arm, model in models.items():
                self.assertFalse(model.training or any(p.requires_grad for p in model.parameters()))
                self.assertTrue(eq[arm]["passed"])
                if mode == "rotation":
                    self.assertNotIn("max_translation_m", eq[arm])
                    self.assertLessEqual(eq[arm]["max_rescaled_delta_rad"], eq[arm]["tolerance"])
                    for name in val:
                        np.testing.assert_array_equal(preds[arm][name][:, :3, 3], val[name][:, :3, 3])
            with self.assertRaisesRegex(ValueError, "requested mode"):
                predict(models, val, "cpu", "metric" if mode == "rotation" else "rotation")


if __name__ == "__main__":
    unittest.main()
