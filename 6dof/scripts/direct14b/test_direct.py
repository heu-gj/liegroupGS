import unittest
import torch
import numpy as np
from step14b.paired import PairedCorrector
from step14b.scoring import _position_decomposition
from .run import *


class Tests(unittest.TestCase):
    def test_inputs(self):
        e, g, d = data()
        env = read(OUT / "environment.json")
        u = source("TRAIN", "U")
        self.assertEqual(set(u), set(g))
        self.assertFalse(set(u) & set(e["split"]["val"]))
        ref = raw(Path(env["previous"]), "TRAIN", env["exports"])
        for k in ref:
            np.testing.assert_array_equal(u[k], ref[k])
        x = train.tensor(u, "cpu")[:2]
        for name in ARMS:
            m = create(name, d, "cpu")
            self.assertEqual(len(m.horizons), int(name[3]))
            self.assertEqual(m.links.shape, (15, 12))
            if m.geo:
                self.assertFalse(hasattr(m.prior, "encoder"))
            if "-M" in name:
                self.assertFalse(hasattr(m.prior, "action"))
            a, b = m(x)
            self.assertTrue(torch.equal(a[:, 0], x[:, 0]))
            for y in a:
                checked(y.detach().numpy())
            self.assertTrue(train.equivariance(m, x)["passed"])
            r = geometry(m, x)
            self.assertTrue(r["jacobian_passed"])
            if "-D" in name:
                self.assertTrue(r["group_passed"])
            self.assertEqual(
                float(m.twist(torch.full((1, 6), 12.0))[0, 0]) > 0.2 + 1e-6, not m.h0
            )
            if m.h0:
                torch.manual_seed(401)
                torch.testing.assert_close(
                    a, PairedCorrector(name[2:4], d)(x)[0], rtol=0, atol=0
                )
            if m.geo:
                self.assertEqual(set(m.losses(x, x)), {"pose", "motion", "corr"})
            q = x.clone()
            q[..., :3, 3] *= 2
            feat = lambda p: m.prior.normalizer.features(m.chart(p))[..., :3]
            torch.testing.assert_close(feat(q), 2 * feat(x))

    def test_projection(self):
        g = np.tile(np.eye(4), (1, 15, 1, 1))
        g[0, 1:, 0, 3] = 1
        p = g.copy()
        p[..., 0, 3] *= 2
        a = _position_decomposition(g, p, ["p"])["ALL"]
        self.assertEqual(a["residual_rms_mm"], 0)
        self.assertEqual(a["removable_rms_mm"], a["translation_rmse_mm"])
