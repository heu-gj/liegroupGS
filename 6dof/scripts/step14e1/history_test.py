"""CPU regression for TRAIN-only alignment and transfer to unseen C2W queries."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from .sim3 import Similarity, fit, pose_metrics


def check_geometry():
    rng = np.random.default_rng(401)
    poses = np.tile(np.eye(4), (255, 1, 1))
    poses[:, :3, :3] = Rotation.random(len(poses), random_state=rng).as_matrix()
    poses[:, :3, 3] = rng.normal(size=(len(poses), 3))
    train, val = poses[:210], poses[210:]
    local = rng.normal(size=(len(val), 16, 3))
    local[..., 2] = rng.uniform(1, 5, local.shape[:-1])
    world = local @ val[:, :3, :3].transpose(0, 2, 1) + val[:, None, :3, 3]
    k = np.array([[95.34, 0, 80], [0, 95.34, 60], [0, 0, 1]])

    def project(x, cameras):
        projected = ((x - cameras[:, None, :3, 3]) @ cameras[:, :3, :3]) @ k.T
        return projected[..., :2] / projected[..., 2:]

    report = {}
    rotation = Rotation.from_rotvec([0.7, -1.1, 0.8]).as_matrix()
    t = np.array([1.4, -2.7, 1.9])
    cases = [
        ("SE3", Similarity(1.0, rotation, t)),
        ("scale", Similarity(0.127, np.eye(3), np.zeros(3))),
        ("Sim3", Similarity(2.74, rotation, t)),
    ]
    for name, transform in cases:
        truth = transform.poses(train)
        recovered = fit(train[:, :3, 3], truth[:, :3, 3])
        inv_query = recovered.inverse().poses(transform.poses(val))
        stable_px = np.max(abs(project(transform.points(world), transform.poses(val)) - project(world, val)))
        transfer_px = np.max(abs(project(world, inv_query) - project(world, val)))
        err = np.max(abs(inv_query - val))
        np.testing.assert_allclose(recovered.poses(train), truth, atol=1e-12, rtol=0)
        if max(stable_px, transfer_px, err) > 1e-9:
            raise AssertionError("Failed frame transfer")
        report[name] = dict(
            max_direct_px=float(stable_px), max_inverse_query_px=float(transfer_px),
            max_inverse_c2w_error=float(err), recovered_scale=recovered.scale,
        )
    return report


class AlignmentTest(unittest.TestCase):
    def test_transfer(self):
        check_geometry()

    def test_degenerate_and_reflection(self):
        with self.assertRaises(ValueError):
            fit(np.ones((210, 3)), np.ones((210, 3)))
        x = np.random.default_rng(401).normal(size=(210, 3))
        self.assertAlmostEqual(np.linalg.det(fit(x, x * [-1, 1, 1]).rotation), 1)

    def test_rpe_no_track_crossing(self):
        tracks = np.repeat([0, 1], [12, 19])
        x = np.tile(np.eye(4), (len(tracks), 1, 1))
        pred = x.copy()
        pred[:, 2, 3] = np.where(tracks == 0, 2, 1)
        scores = pose_metrics(pred, x, tracks)
        self.assertGreater(scores["ate"], 0)
        self.assertEqual(scores["local_t"], 0)
        for k in (1, 5, 10):
            self.assertEqual(scores[f"rpe{k}_pairs"], len(tracks) - 2 * k)
            self.assertEqual(scores[f"rpe{k}_t"], 0)


if __name__ == "__main__":
    unittest.main()
