"""Offline checks on synthetic data with the actual E5a sampling seed and digest."""
import unittest
import numpy as np
from .experiment import GROUPS, PROTOCOLS, paired, sample, initialize


class Design(unittest.TestCase):
    def test_e5a_shape_and_pixel_replay(self):
        d = np.full((210, 120, 160), 2., dtype="f")
        d[1::15] = 2.04
        idx = sample(d, 2125424453, "78a4799ffaa03ed4d1a505edb33b05d163831cfc0daead5b9a3962d46c962e61")
        i, y, x = idx
        self.assertEqual(len(i), 24000)
        c = np.tile(np.eye(4), (210, 1, 1))
        c[:, 0, 3] = np.arange(210) * .01
        k = np.tile([[100., 0, 80.], [0, 100., 60.], [0, 0, 1.]], (210, 1, 1))
        z = d[idx].astype(float)
        p = np.column_stack([(x-79.5)*z/100 + .01*i, (y-59.5)*z/100, z]).astype("f")
        fixed = c.copy()
        fixed[1::15, 1, 3] += .04
        xyz, info, aux = initialize(dict(depth=d, K=k, c2w=c), fixed, p, idx)
        np.testing.assert_array_equal(xyz["G0"], xyz["G1"])
        np.testing.assert_allclose(xyz["G2"][i % 15 == 1, 1], p[i % 15 == 1, 1]+.04, atol=2e-7)
        self.assertEqual(set(xyz), set(GROUPS))
        for arm in ("G3", "G4"):
            self.assertGreater(info[arm]["points_changed"], 0)
            self.assertTrue((aux[arm+"_support"] <= 6).all())
            self.assertEqual(xyz[arm].shape, (24000, 3))

    @staticmethod
    def rows():
        return {g: [dict(split="val", protocol=mode, trajectory=str(j//15), frame=j,
                         resolution="160x120", status="ok", psnr=j+n, ssim=.5, lpips=1.-n*.01)
                    for mode in PROTOCOLS for j in range(45)] for n, g in enumerate(GROUPS)}

    def test_pairing_does_not_depend_on_order(self):
        rows = self.rows()
        rows["G2"].reverse()
        contrasts = list(paired(rows))
        self.assertEqual(len(contrasts), 64)
        self.assertEqual(contrasts[0]["wins_lpips"], 45)
        self.assertEqual(contrasts[0]["delta_psnr"], 1)
        self.assertEqual(contrasts[0]["wins_ssim"], 0)

    def test_no_silent_filtering(self):
        for change in [dict(frame=1), dict(status="failed"), dict(psnr=np.nan), dict(frame=61)]:
            rows = self.rows()
            rows["G3"][0].update(change)
            with self.assertRaises(ValueError):
                list(paired(rows))


if __name__ == "__main__":
    unittest.main()
