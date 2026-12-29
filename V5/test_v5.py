"""CPU checks for geometry, controls and the evaluation protocol."""
import tempfile
from pathlib import Path
import unittest
import numpy as np
from demo import scene
from geometry import adj, equations, exp6, lift, proj, sim3
from graph import features, predict, prepare, target, train
from run import inputs, metrics, signature
from render import OFFSETS, query_poses, aggregate


class TestV5(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.z, cls.gt, cls.D = scene(222, 8)
        cls.prepared = prepare(cls.z)

    def test_adjoint(self):
        x, y, v = np.random.default_rng(6).normal(size=(3, 6))*.4
        A, B = exp6(x), exp6(y)
        self.assertGreater(np.linalg.norm(A@B-B@A), .01)
        np.testing.assert_allclose(adj(A@B), adj(A)@adj(B), atol=1e-12)
        np.testing.assert_allclose(A@exp6(v)@np.linalg.inv(A), exp6(adj(A)@v), atol=1e-12)

    def test_projection(self):
        K = self.z['K']
        uv = np.random.default_rng(8).random((8, 24, 2))*100.
        P = lift(uv, np.full((8, 24), 2.), K)
        np.testing.assert_allclose(proj(P, K), uv, atol=1e-10)

    def test_twist_derivative(self):
        T, _, edges = self.prepared
        K = self.z['K']
        pair = tuple(e[:1] for e in edges)
        jac, _, w = equations(T, K, pair)
        mask = w[0]>0
        for k in range(12):
            d = np.zeros((len(T), 6))
            d[pair[k//6][0], k%6] = 1e-6
            yp = equations(T@exp6(d), K, pair)[1]
            ym = equations(T@exp6(-d), K, pair)[1]
            np.testing.assert_allclose(jac[0, mask, :, k], ((ym-yp)/2e-6)[0, mask], atol=1e-6)

    def test_world_frame(self):
        T, _, edges = self.prepared
        A = exp6(np.array([.8, .2, .1, -.4, .6, .7]))
        x, p = features(T, self.z['K'], edges, 'lie')
        y, q = features(A@T, self.z['K'], edges, 'lie')
        np.testing.assert_allclose(x, y, atol=1e-9)
        np.testing.assert_allclose(p, q, atol=1e-9)

    def test_target(self):
        T = self.prepared[0]
        aligned, scale, _, _ = sim3(T, self.gt)
        jump = exp6(target(T, self.gt))
        jump[:, :3, 3] *= scale
        np.testing.assert_allclose(aligned@jump, self.gt, atol=1e-10)

    def test_controls(self):
        z, gt, _ = scene(233, 8)
        models = train([(z, gt)], 42)
        before = signature(self.z)
        np.testing.assert_array_equal(predict(self.z, self.prepared, 'direct'), self.z['c2w'])
        for arm in ('one', 'plain', 'lie'):
            model = models[arm]
            self.assertEqual(model['a'].size+model['b'].size, 285)
            T = predict(self.z, self.prepared, arm, model)
            self.assertTrue(np.isfinite(T).all())
            np.testing.assert_allclose(np.linalg.det(T[:, :3, :3]), 1., atol=1e-9)
        self.assertEqual(before, signature(self.z))

    def test_scoring(self):
        k = np.array([[112., 0, 79.5], [0, 112., 47.5], [0, 0, 1.]])
        z = dict(self.z, K=np.tile(k, (8, 1, 1)), depth=self.D)
        r = metrics(z, self.gt, self.gt, self.D, True)
        self.assertLess(r['point_cm'], 1e-9)
        self.assertLess(r['ate_mm'], 1e-9)
        self.assertEqual(r['within5cm_pct'], 100.)

    def test_query(self):
        self.assertFalse(np.intersect1d(OFFSETS, np.arange(32)*10).size)
        test = self.gt[5:].copy()
        A = exp6(np.array([1., 2., 3., .3, .4, .5]))
        def transform(T):
            out = A@T
            out[:, :3, 3] *= 2.5
            return out
        result = query_poses(transform(self.gt[:5]), self.gt[:5], test)
        np.testing.assert_allclose(result, transform(test), atol=1e-9)

    def test_cache_reader(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root/'data/Replica/room0'
            src.mkdir(parents=True)
            np.savetxt(src/'traj.txt', np.tile(np.eye(4).reshape(1, 16), (320, 1)))
            dest = root/'outputs/camera_cache/room0'
            dest.mkdir(parents=True)
            np.savez_compressed(dest/'0_native.npz', depth=np.ones((32, 288, 512), 'f'),
                                frame_ids=np.arange(32)*10, tokens=np.zeros((32, 2)))
            name, _, gt, _ = next(inputs(root, 'train', [0]))
            self.assertEqual(name, 'room0_0')
            self.assertEqual(gt.shape, (32, 4, 4))

    def test_paired_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = [dict(window='demo', arm=a, frame=j, psnr_db=20+i, ssim=.7,
                         lpips_squeeze=.3-i*.1)
                    for j in OFFSETS for i, a in enumerate(['direct', 'lie'])]
            aggregate(Path(tmp), rows, ['direct', 'lie'])
            self.assertTrue((Path(tmp)/'summary.csv').exists())
            with self.assertRaises(ValueError):
                aggregate(Path(tmp), rows[:-1], ['direct', 'lie'])


if __name__ == '__main__':
    unittest.main()
