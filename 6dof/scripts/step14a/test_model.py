"""Synthetic contract tests only. These fixtures are not VGGT or Replica results."""
import unittest

import torch

from src.cameras.se3 import inverse, se3_exp, se3_log
from src.se3_deeplie_v1.representation import PoseRepresentation
from .model import Corrector, HORIZONS


class CorrectionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(14)
        # Exercise the actual historical modules with a non-trivial basis.
        self.d1 = PoseRepresentation("C", [-0.1, 0.4, -1.7], 1.77).double()
        with torch.no_grad():
            self.d1.gauge_upper.normal_(std=0.08)
        self.raw = se3_exp(torch.randn(2, 15, 6, dtype=torch.float64) * 0.25)
        self.gt = self.raw @ se3_exp(torch.randn(2, 15, 6, dtype=torch.float64) * 0.04)
        self.models = {}
        for arm in ("B1", "B2", "B3"):
            torch.manual_seed(401)
            self.models[arm] = Corrector(arm, self.d1)

    def test_paired_initialization_and_budget(self):
        b1, b2, b3 = self.models.values()
        self.assertFalse(hasattr(b1.prior, "action"))
        self.assertFalse(hasattr(b1.prior, "gauge_upper"))
        self.assertEqual(b2.horizons, (1,))
        self.assertEqual(b1.horizons, HORIZONS)
        self.assertEqual(b3.horizons, HORIZONS)
        for model in self.models.values():
            torch.testing.assert_close(model.prior(self.raw), self.d1(self.raw))
            torch.testing.assert_close(model.head.state_dict(), b3.head.state_dict())
            self.assertIsNot(model.prior.encoder[0].weight, self.d1.encoder[0].weight)
            n = sum(p.numel() for p in model.parameters() if p.requires_grad)
            self.assertEqual(n, 36575 if model is b1 else 36055)
        torch.testing.assert_close(b2(self.raw), b3(self.raw))
        self.assertEqual(len(b2.starts), 14)
        self.assertEqual(len(b3.starts), 61)

    def test_equivariance_independent_gauges_and_no_cross_track_context(self):
        h = se3_exp(torch.randn(2, 1, 6, dtype=torch.float64))
        g = se3_exp(torch.randn(2, 1, 6, dtype=torch.float64))
        for model in self.models.values():
            corrected, delta = model(self.raw)
            rotated, delta_rotated = model(h @ self.raw)
            self.assertTrue(torch.equal(corrected[:, 0], self.raw[:, 0]))
            self.assertEqual(delta[:, 0].count_nonzero(), 0)
            self.assertTrue(torch.all(delta.abs() <= 4 * model.units))
            torch.testing.assert_close(corrected, self.raw @ se3_exp(delta))
            torch.testing.assert_close(rotated, h @ corrected, atol=1e-11, rtol=0.)
            torch.testing.assert_close(delta_rotated, delta, atol=1e-11, rtol=0.)
            torch.testing.assert_close(corrected[:1], model(self.raw[:1])[0])
            torch.testing.assert_close(model.losses(self.raw, self.gt),
                                       model.losses(h @ self.raw, g @ self.gt))
            with self.assertRaises(ValueError):
                model(self.raw[:, :-1])

    def test_balanced_motion_and_left_action_reference(self):
        for model in self.models.values():
            loss = model.losses(self.raw, self.gt)
            x = model.chart(model(self.raw)[0])
            y = model.chart(self.gt)
            z = model.prior(x)
            motions, latents = [], []
            for k in model.horizons:
                ref = inverse(y[:, :-k]) @ y[:, k:]
                est = inverse(x[:, :-k]) @ x[:, k:]
                err = se3_log(inverse(ref) @ est)
                motions.append((err / model.units).square().sum(-1).mean())
                if model.method == "B1":
                    predicted = model.prior.predict(z[:, :-k], model._body(ref))
                else:
                    left = y[:, k:] @ inverse(y[:, :-k])
                    matrix = model.prior.motion_matrix(left)
                    predicted = (matrix @ z[:, :-k, :, None]).squeeze(-1)
                latents.append((predicted - z[:, k:]).square().mean())
            torch.testing.assert_close(loss["motion"], torch.stack(motions).mean())
            torch.testing.assert_close(loss["latent"], torch.stack(latents).mean())

    def test_trainable_gradients_and_detached_labels(self):
        clean = self.gt.requires_grad_()
        for model in self.models.values():
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
            old = model.head[-1].weight.detach().clone()
            parts = model.losses(self.raw, clean)
            self.assertEqual(set(parts), {"pose", "motion", "latent", "corr",
                                          "reconstruction", "metric", "variance_floor"})
            sum(parts.values()).backward()
            self.assertIsNone(clean.grad)
            for name, param in model.named_parameters():
                self.assertIsNotNone(param.grad, name)
                self.assertTrue(torch.isfinite(param.grad).all(), name)
                self.assertGreater(param.grad.norm().item(), 0., name)
            optimizer.step()
            self.assertFalse(torch.equal(old, model.head[-1].weight))

    def test_identity_residual_backward_fp32(self):
        model = self.models["B3"].float()
        with torch.no_grad():
            model.head[-1].weight.zero_()
            model.head[-1].bias.zero_()
        x = self.raw.float()
        terms = model.losses(x, x)
        for key in ("pose", "corr", "motion"):
            self.assertLess(terms[key].item(), 1e-10)
        sum(terms.values()).backward()
        self.assertTrue(all(p.grad.isfinite().all() for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
