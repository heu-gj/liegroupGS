import unittest
import numpy as np
from .cloud import align_predictions, unproject, project, fuse, consistency


class Geometry(unittest.TestCase):
    def setUp(self):
        self.c = np.tile(np.eye(4), (30, 1, 1))
        self.c[:, 0, 3] = .02 * np.arange(30)
        self.k = np.tile([[35., 0, 12.], [0, 31., 9.], [0, 0, 1.]], (30, 1, 1))
        self.d = np.full((30, 18, 24), 2.)
        self.i = np.arange(30)
        self.x = np.full(30, 12)
        self.y = np.full(30, 9)

    def unproject(self, z):
        return unproject(self.c, self.k, self.i, self.y, self.x, z)

    def fuse(self):
        return fuse(self.c, self.k, self.d, self.i, self.y, self.x)

    def test_pixel_centre_and_rotated_pose(self):
        self.c[4, :3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        pts = self.unproject(np.full(30, 2.))
        np.testing.assert_allclose(pts[4], [2.08, 1/31, -1/35])
        uv, z = project(self.c, self.k, self.i, pts)
        np.testing.assert_allclose(uv, np.tile([12.5, 9.5], (30, 1)))
        np.testing.assert_allclose(z, 2.)

    def test_exact_plane_and_track_boundaries(self):
        self.d[15:] = 2.1
        z, count = self.fuse()
        np.testing.assert_allclose(z, self.d[:, 9, 12])
        np.testing.assert_array_equal(count[[0, 14, 15, 29]], 3)
        np.testing.assert_array_equal(count[[3, 18]], 6)

    def test_outlier_and_held_offsets(self):
        self.d[7] = 2.08
        z, count = self.fuse()
        self.assertEqual(count[7], 6)
        self.assertAlmostEqual(z[7], 2.)
        a = self.unproject(self.d[:, 9, 12])
        b = self.unproject(z)
        rep = consistency(self.c, self.k, self.d, self.i, a, b)
        self.assertEqual(rep["common"], 120)
        self.d[11:14] = 2.11
        self.assertAlmostEqual(self.fuse()[0][7], 2.)

    def test_edges_occlusions_and_missing_depth(self):
        self.d[:3] = np.nan
        self.d[3:6] = .7
        self.d[7:9] = 2.5
        self.d[9, :, 11:] = 4.
        self.d[9, :, :11] = 2.04
        # Only query a valid source. Every other observation is unreliable.
        z, count = fuse(self.c, self.k, self.d, self.i[6:7], self.y[6:7], self.x[6:7])
        self.assertEqual(count[0], 0)
        self.assertEqual(z[0], 2.)
        with self.assertRaises(ValueError):
            self.fuse()

    def test_one_neighbour_is_insufficient(self):
        self.d[1] = 2.06
        self.d[2:4] = np.nan
        z, count = fuse(self.c, self.k, self.d, self.i[:1], self.y[:1], self.x[:1])
        self.assertEqual(count[0], 1)
        self.assertEqual(z[0], 2.)

    def test_outside_and_behind(self):
        self.c[1:3, 0, 3] += 12.
        self.c[3, :3, 3] = [0., 0., 5.]
        self.assertEqual(self.fuse()[1][0], 0)

    def test_gauge_and_wrong_units(self):
        base = self.c.copy()
        base[:, :, :] = np.array([[0,-1,0,5], [1,0,0,6], [0,0,1,7], [0,0,0,1]]) @ base
        ref = self.c.copy()
        ref[:, :3, 3] *= 3
        fixed = base.copy()
        fixed[2, 1, 3] += .1
        mapped = align_predictions(base, fixed, ref, 3)
        self.assertAlmostEqual(mapped[2, 0, 3], ref[2, 0, 3]+.3)
        with self.assertRaises(AssertionError):
            align_predictions(base, fixed, ref, 9)
        fixed[15, 0, 3] += .1
        with self.assertRaises(AssertionError):
            align_predictions(base, fixed, ref, 3)

    def test_invalid_track(self):
        with self.assertRaises(ValueError):
            fuse(self.c[:-1], self.k[:-1], self.d[:-1], self.i[:1], self.y[:1], self.x[:1])


if __name__ == "__main__":
    unittest.main()
