"""Disposable integration tests with synthetic inputs. Never publish these outputs."""
import csv
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from src.cameras.se3 import se3_exp
from src.se3_deeplie_v1.representation import PoseRepresentation
from . import assets, run, train


class PipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)
        torch.manual_seed(6501)
        self.root = Path(tmp.name)
        self.out = self.root / "reports"
        self.figs = self.root / "figures"
        self.work = self.root / "scratch"
        self.out.mkdir()
        self.work.mkdir()
        capture = self.root / "capture"
        (capture / "rgb").mkdir(parents=True)
        self.args = SimpleNamespace(capture=capture, d1=self.root / "fixture.pt",
                                    vggt_repo=None, weights=None, device="cpu",
                                    cache=self.root / "cache", preflight_only=False)
        poses = se3_exp(torch.randn(17, 15, 6, dtype=torch.float64).cumsum(1) * .08)
        noise = torch.randn(17, 15, 6, dtype=poses.dtype) * .002
        self.raw = (poses @ se3_exp(noise)).numpy()
        frames, split, train_poses = [], {"train": {}, "val": {}}, []
        for j, path in enumerate(poses.numpy()):
            s = "val" if j in (6, 8, 13) else "train"
            name = f"traj_{j:03d}"
            ids = split[s][name] = []
            if s == "train":
                train_poses.append(path)
            for i, x in enumerate(path):
                idx = len(frames)
                ids.append(idx)
                image = f"rgb/{idx:06d}.png"
                (capture / image).write_bytes(f"fixture {idx}".encode())
                frames.append(dict(frame_id=idx, trajectory_id=name, trajectory_frame=i,
                                   split=s, rgb=image, rgb_sha256=assets.sha(capture / image),
                                   T_c2w=x.tolist(), T_w2c=np.linalg.inv(x).tolist(),
                                   T_c2w_habitat_opengl=(x @ np.diag([1,-1,-1,1])).tolist()))
        file = capture / "transforms.json"
        assets.write(file, dict(scene_id=assets.SCENE, coordinate_convention="OpenCV", frames=frames))
        self.entry = dict(split=split, transforms_sha256=assets.sha(file))
        self.archive = self._checkpoint(torch.tensor(np.concatenate(train_poses), dtype=torch.float32))

    def _checkpoint(self, poses):
        t = poses[:, :3, 3]
        c = t.mean(0)
        sigma = (t - c).square().sum(1).mean().sqrt()
        d1 = PoseRepresentation("C", c, sigma)
        with torch.no_grad():
            d1.gauge_upper.normal_(std=.08)
        opt = torch.optim.Adam(d1.parameters())
        # Populate an Adam-shaped test record without running historical training.
        for p in d1.parameters():
            p.grad = torch.zeros_like(p)
        opt.step()
        for state in opt.state.values():
            state["step"].fill_(8000)
        identity = dict(scene=assets.SCENE, seed=assets.SEED, method="D1", fixture=True)
        torch.save(dict(identity=identity, step=8000, model=d1.state_dict(),
                        optimizer=opt.state_dict()), self.args.d1)
        with torch.no_grad():
            z = d1(poses).double()
            rms = (z - z.mean(0)).square().sum(-1).mean().sqrt()
        record = dict(checkpoint_sha256=assets.sha(self.args.d1), identity=identity,
                      parameter_counts=d1.parameter_counts(), center=c.tolist(), sigma=float(sigma),
                      train_latent_rms=float(rms), model_sha256=assets.digest(d1.state_dict()))
        return dict(matched_archived_records={assets.CELL: record}, file_verified=False)

    def _execute(self, allow_training):
        calls, reads, predicted = [], [], []
        original_labels, original_predict = assets.labels, train.predict

        def rgb_only(images, folder):
            idx = int(images[0].stem) // 15
            self.assertEqual([int(p.stem) for p in images], list(range(idx*15, (idx+1)*15)))
            calls.append(idx)
            assets.write(folder / "manifest.json", dict(fixture=True))
            return self.raw[idx].copy()

        def predict(models, raw, device):
            self.assertNotIn("val", reads)
            result = original_predict(models, raw, device)
            predicted.append(set(raw))
            return result

        def labels(root, entry, split):
            if split == "val":
                self.assertEqual(calls[:2], [0, 6])
                self.assertEqual(sorted(calls), list(range(17)))
                self.assertEqual(predicted, [set(entry["split"][s]) for s in ("train", "val")]
                                 if allow_training else [])
                self.assertEqual(assets.read(self.out / "vggt_scale_audit.json")["allow_training"],
                                 allow_training)
            reads.append(split)
            return original_labels(root, entry, split)

        adapter = SimpleNamespace(predict=rgb_only)
        with (patch.object(assets, "history", return_value=(self.entry, self.archive)),
              patch.object(run.vggt, "preflight", return_value=adapter),
              patch.object(assets, "labels", side_effect=labels),
              patch.object(train, "predict", side_effect=predict),
              patch.object(train, "train", wraps=train.train) as optimize,
              patch.multiple(train, SMOKE=1, PILOT=2),
              contextlib.redirect_stdout(io.StringIO())):
            status = run.execute(self.args, self.root, self.out, self.figs, self.work)
        self.assertEqual(optimize.call_count, int(allow_training))
        self.assertEqual(reads, ["train", "val"])
        self.assertTrue(assets.read(self.out / "checkpoint_manifest.json")["file_verified"])
        decision = assets.read(self.out / "decision.json")
        self.assertFalse(decision["automatic_expansion"] or decision["start_3dgs"])
        return status, decision

    def test_pilot_frozen_before_val_scores(self):
        # VAL scale anomaly must not affect the TRAIN decision or be corrected with GT.
        self.raw[6, :, :3, 3] *= .5
        status, decision = self._execute(True)
        self.assertEqual((status, decision["status"]), (0, "pilot_complete"))
        self.assertEqual(decision["val_scale_flags"], ["traj_006"])
        self.assertTrue(decision["equivariance_passed"])
        with np.load(self.work / "val_B0_c2w.npz") as f:
            np.testing.assert_array_equal(f["traj_006"], self.raw[6])
        for phase, steps in [("smoke", 1), ("pilot", 2)]:
            result = assets.read(self.out / f"{phase}_metrics.json")
            self.assertTrue(result["passed"])
            self.assertEqual(set(result["arms"]), set(train.ARMS))
            self.assertEqual(result["identity"]["train_paths"], sorted(self.entry["split"]["train"]))
            for arm in result["arms"].values():
                self.assertEqual(arm["steps"], steps)
                self.assertEqual(arm["calibration"]["trajectories"], 14)
                self.assertEqual(assets.sha(self.work / "checkpoints" / arm["checkpoint"]), arm["sha256"])
        for name in ["diagnosis.md", "pilot_metrics.csv", "train_pose_metrics.csv",
                     "val_pose_metrics.csv", "multihorizon_rpe.csv", "paired_comparison.csv"]:
            self.assertGreater((self.out / name).stat().st_size, 0)
        for ext in ("png", "pdf"):
            self.assertEqual(len(list(self.figs.glob(f"*.{ext}"))), 7)

    def test_train_scale_failure_stops_before_any_optimization(self):
        self.raw[0, :, :3, 3] *= .5
        status, decision = self._execute(False)
        self.assertEqual((status, decision["status"]), (3, "pause_for_scale_review"))
        self.assertFalse(decision["training_started"])
        self.assertFalse((self.work / "checkpoints").exists())
        for filename, count in (("val_pose_metrics.csv", 4), ("train_pose_metrics.csv", 15),
                                ("multihorizon_rpe.csv", 19 * 6)):
            with (self.out / filename).open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), count)
            self.assertEqual({row["method"] for row in rows}, {"B0"})
        self.assertFalse((self.out / "pilot_metrics.csv").exists())
        for stem in ("vggt_trajectories", "vggt_rpe"):
            for ext in ("png", "pdf"):
                self.assertTrue((self.figs / f"{stem}.{ext}").is_file())
        audit = assets.read(self.out / "vggt_scale_audit.json")
        self.assertEqual(len(audit["VAL"]), 3)
        self.assertTrue(any("traj_000" in r for r in audit["reasons"]))

    def test_shifted_train_normalizer_rejected(self):
        gt = assets.labels(self.args.capture, self.entry, "train")
        for path in gt.values():
            path[:, 0, 3] += 1.
        with self.assertRaisesRegex(ValueError, "TRAIN normalizer"):
            assets.load_d1(self.args.d1, self.archive, gt)


if __name__ == "__main__":
    unittest.main()
