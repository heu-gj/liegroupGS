"""Checks against real cached TRAIN predictions and fresh Smoke / boundary artifacts."""

import subprocess
import unittest
from pathlib import Path

import numpy as np
import torch

from .common import BASE, CU, C, NAME, OUT, ROOT, W, digest, read, sha, split
from .train import _all, config, gaussian
from .adapter import resize, verify_pixels
from src.cameras.se3 import inverse
from src.gs.renderer_6dof import project_points
from step14cu.inference import load_pose_corrector


def checkpoint(run):
    return torch.load(W / f"{run}.pt", weights_only=True, map_location="cpu")


class TrainAdapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = read(OUT / "input_manifest.json")
        cls.init = read(OUT / "camera_initialization.json")
        with np.load(W / "vision.npz") as data:
            cls.v = {key: data[key] for key in data.files if key != "rgb"}
        cls.names = cls.v["names"].tolist()
        cls.train = split()["split"]["train"]
        if cls.names != sorted(cls.train):
            raise ValueError("Trajectory identity mismatch")
        cls.rows = [cls.manifest["train"][name] for name in cls.names]

    def test_01_real_vggt_poses(self):
        self.assertEqual(sha(W / "vision.npz"), self.manifest["sha256"])
        np.testing.assert_array_equal(
            self.v["ids"], [self.train[n] for n in self.names]
        )
        self.assertEqual(self.v["native"].shape, (14, 15, 4, 4))
        for raw, row in zip(self.v["native"], self.rows):
            self.assertEqual(sha(row["cache"]), row["sha256"])
            with np.load(row["cache"]) as z:
                np.testing.assert_array_equal(raw, z["c2w"])

    def test_02_no_noise(self):
        self.assertFalse(config()["noise"])
        self.assertFalse(self.init["noise"] or self.init["gt_initialized"])
        raw = self.v["native"]
        np.testing.assert_allclose(
            self.v["A0"], np.linalg.inv(raw[:, :1]) @ raw, rtol=0, atol=1e-12
        )
        for run in ("smoke", "boundary"):
            with np.load(W / "scene.npz") as scene:
                expected = digest(scene["A0"].astype(np.float32))
            self.assertEqual(read(W / f"{run}.json")["initial_camera_sha256"], expected)

    def test_03_raw_and_restored_sources(self):
        scaled = self.v["A0"].copy()
        scaled[:, :, :3, 3] *= self.v["r_scale"][:, None, None]
        np.testing.assert_allclose(scaled, self.v["B0"], atol=1e-12, rtol=0)
        self.assertFalse(np.allclose(scaled, self.v["A0"]))
        for group, family, folder in (("A", "U", CU), ("B", "R", C)):
            meta = read(folder / "frozen_prediction_manifest.json")
            for i, suffix in enumerate(("0", "-G1-V4", "-M1-V4", "-D1-V4")):
                method = family + suffix
                key = group + str(i)
                row = self.init["local"][key]
                self.assertEqual(row["method"], method)
                source = Path(meta["directory"]) / f"TRAIN_{method}.npz"
                self.assertEqual(str(source), row["file"])
                self.assertEqual(sha(source), meta["files"][source.name])
                with np.load(source) as z:
                    np.testing.assert_array_equal(
                        self.v[key], np.stack([z[n] for n in self.names])
                    )
                expected = self.v["native" if group == "A" else "B0" if i else "A0"]
                self.assertEqual(row["source_input_sha256"], digest(expected))
                if i:
                    self.assertEqual(sha(row["checkpoint"]), row["checkpoint_sha256"])

    def test_04_frozen_replay(self):
        old = torch.backends.cuda.matmul.allow_tf32
        self.addCleanup(setattr, torch.backends.cuda.matmul, "allow_tf32", old)
        torch.backends.cuda.matmul.allow_tf32 = False
        bundles = read(CU / "inference_manifest.json")["models"]
        for i, kind in enumerate("GMD", 1):
            method = f"U-{kind}1-V4"
            b = bundles[method]
            model = load_pose_corrector(b["checkpoint"], dict(b, device="cuda"))
            self.assertEqual(model.method, method)
            self.assertFalse(model._model.training)
            self.assertFalse(any(p.requires_grad for p in model._model.parameters()))
            poses = model.refine_poses(self.v["native"], frame="first")
            np.testing.assert_array_equal(poses, self.v[f"A{i}"])
            np.testing.assert_array_equal(
                poses[:, 0], np.repeat(np.eye(4)[None], 14, axis=0)
            )

    def test_05_world_camera_convention(self):
        for raw, row in zip(self.v["native"], self.rows):
            with np.load(row["cache"]) as z:
                inv = inverse(torch.from_numpy(raw)).numpy()
                np.testing.assert_allclose(inv[:, :3], z["w2c"], rtol=0, atol=1e-6)
                np.testing.assert_allclose(
                    inv @ raw, np.repeat(np.eye(4)[None], 15, axis=0), rtol=0, atol=1e-6
                )

    def test_06_per_view_intrinsics(self):
        matrix = np.diag([160 / 518, 120 / 392, 1.0]) @ np.array(
            [[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1.0]]
        )
        for ks, row in zip(self.v["K"], self.rows):
            with np.load(row["cache"]) as z:
                for k, K in zip(ks, z["K"]):
                    np.testing.assert_allclose(k, matrix @ K, atol=1e-10, rtol=0)
                    np.testing.assert_array_equal(k, resize(K))
                    self.assertLess(verify_pixels(K, k), 1e-9)
        self.assertGreater(np.ptp(self.v["K"][:, :, 0, 0]), 1.0)
        with np.load(W / "scene.npz") as scene:
            np.testing.assert_allclose(
                scene["K"], self.v["K"].reshape(210, 3, 3), atol=1e-5, rtol=0
            )

    def test_07_real_depth_projection(self):
        points = np.array([[0, 0], [79, 59], [159, 119], [40, 69], [90, 100]])
        pixels = np.column_stack((points + 0.5, np.ones(len(points))))
        for track in range(14):
            for frame in range(15):
                idx = (track, frame)
                d = self.v["depth"][idx][points[:, 1], points[:, 0]]
                k = self.v["K"][idx]
                t = self.v["native"][idx]
                local = (pixels @ np.linalg.inv(k).T) * d[:, None]
                world = local @ t[:3, :3].T + t[:3, 3]
                xy, z = project_points(*map(torch.from_numpy, (world, t, k)))
                np.testing.assert_allclose(xy.numpy(), pixels[:, :2], rtol=0, atol=1e-4)
                np.testing.assert_allclose(z.numpy(), d, rtol=0, atol=1e-6)


class TrainSafety(unittest.TestCase):
    def test_11_smoke_fixed(self):
        log = read(W / "smoke.json")
        self.assertEqual(log["steps"], 30)
        self.assertEqual(log["pose_steps"], 0)
        self.assertFalse(log["optimize_pose"] or log["pose_in_optimizer"])
        self.assertTrue(log["frozen_unchanged"])
        self.assertEqual(log["initial_camera_sha256"], log["final_camera_sha256"])
        self.assertTrue(all(not row["pose_enabled"] for row in log["curves"]))
        self.assertTrue(all(row["changed_cameras"] == 0 for row in log["updates"]))
        with np.load(W / "scene.npz") as scene:
            np.testing.assert_array_equal(
                checkpoint("smoke")["c2w"].numpy(), scene["A0"].astype(np.float32)
            )

    def test_12_unfreeze(self):
        log = read(W / "boundary.json")
        self.assertTrue(log["optimize_pose"] and log["pose_in_optimizer"])
        self.assertEqual(
            [r["pose_enabled"] for r in log["curves"]], [False] * 600 + [True] * 2
        )
        self.assertEqual(log["first_camera_update_step"], 601)
        snapshots = checkpoint("boundary")["boundary"]
        with np.load(W / "scene.npz") as scene:
            base = torch.from_numpy(scene["A0"]).float()
        for step in (599, 600, 601, 602):
            row = snapshots[step]
            self.assertEqual(torch.equal(row["c2w"], base), step <= 600)
            self.assertEqual(int(row["delta"].count_nonzero()) == 0, step <= 600)
            self.assertTrue(torch.equal(row["c2w"][0], base[0]))
            torch.testing.assert_close(
                row["c2w"], _all(base, row["delta"]), atol=1e-6, rtol=1e-6
            )
        self.assertEqual(len({s["xyz_sha256"] for s in snapshots.values()}), 4)

    def test_13_pose_gradients(self):
        log = read(W / "boundary.json")
        self.assertEqual(log["first_pose_gradient_step"], 601)
        self.assertEqual(log["pose_grad_nonzero_steps"], 2)
        for row in log["curves"]:
            norms = np.array([row["pose_grad_t"], row["pose_grad_r"]])
            self.assertTrue(np.isfinite(norms).all())
            if row["step"] <= 600:
                self.assertTrue((norms == 0).all())
            else:
                self.assertTrue((norms > 0).all())
                self.assertGreater(row["gaussian_grad"], 0.0)

    def test_16_reload(self):
        for name in ("smoke", "boundary"):
            log = read(W / f"{name}.json")
            self.assertTrue(log["reloaded"])
            self.assertEqual(sha(W / f"{name}.pt"), log["checkpoint_sha256"])
            state = checkpoint(name)
            self.assertEqual(state["step"], log["steps"])
            self.assertEqual(state["config"], config())
            self.assertEqual(digest(state["c2w"].numpy()), log["final_camera_sha256"])
            restored = gaussian(state["gaussians"])
            for key, value in restored.state_dict().items():
                self.assertTrue(torch.equal(value, state["gaussians"][key]))
                self.assertTrue(torch.isfinite(value).all())

    def test_18_history_read_only(self):
        audit = read(OUT / "historical_audit.json")
        self.assertEqual(audit["base"], BASE)
        for file, expected in audit["sha256"].items():
            self.assertEqual(sha(ROOT / file), expected)
        paths = subprocess.check_output(
            ["git", "diff", "--name-only", "--no-renames", BASE, "--"],
            cwd=ROOT.parent,
            text=True,
        ).splitlines()
        allowed = (
            "6dof/scripts/step14d/",
            f"6dof/results/{NAME}/",
            f"6dof/figures/{NAME}/",
        )
        self.assertEqual([p for p in paths if not p.startswith(allowed)], [])


if __name__ == "__main__":
    unittest.main()
