"""Read-only checks after python -m step14cu.inference. No labels are loaded."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from direct14b.model import Direct
from step14a import assets
from step14a.metrics import checked
from .inference import METHODS, RESULTS, _build, _poses, load_pose_corrector


class Deployment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = assets.read(RESULTS / "inference_manifest.json")
        cls.entries = cls.record["models"]
        cls.entry = cls.entries["U-D1-V0"]
        with np.load(cls.record["poses"]["TRAIN_U-D1-V0.npz"]["path"]) as src:
            cls.path = src["input_c2w"][0].copy()

    def test_all_reloads_match_sealed_predictions(self):
        sealed = assets.read(RESULTS / "frozen_prediction_manifest.json")
        self.assertEqual(
            self.record["sealed_sha256"],
            assets.sha(RESULTS / "frozen_prediction_manifest.json"),
        )
        self.assertEqual(set(self.entries), set(METHODS))
        self.assertEqual(len(self.record["poses"]), 2 * len(METHODS))
        for name, item in self.entries.items():
            corrector = load_pose_corrector(
                item["checkpoint"], dict(item, device="cuda")
            )
            self.assertFalse(corrector._model.training)
            self.assertFalse(
                any(p.requires_grad for p in corrector._model.parameters())
            )
            self.assertFalse(hasattr(corrector._model.prior, "decoder"))
            for split in ("TRAIN", "VAL"):
                key = f"{split}_{name}.npz"
                row = self.record["poses"][key]
                ref = Path(sealed["directory"]) / key
                self.assertEqual(assets.sha(ref), row["sealed"])
                self.assertEqual(assets.sha(row["path"]), row["sha256"])
                with np.load(row["path"]) as data, np.load(ref) as reference:
                    predicted = corrector.refine_poses(data["input_c2w"], frame="first")
                    frozen = np.stack([reference[n] for n in row["trajectories"]])
                    np.testing.assert_array_equal(predicted, frozen)
                    np.testing.assert_array_equal(data["corrected_first_c2w"], frozen)
                    np.testing.assert_array_equal(
                        data["corrected_c2w"][:, 0], data["input_c2w"][:, 0]
                    )
                    np.testing.assert_array_equal(
                        data["corrected_c2w"],
                        data["first_to_input"][:, None] @ data["corrected_first_c2w"],
                    )
            self.assertEqual(
                assets.digest(corrector._model.state_dict()), item["state_sha256"]
            )

    def test_no_gt_or_training_dependency(self):
        rng = torch.random.get_rng_state()
        with patch.object(assets, "labels", side_effect=AssertionError), patch.object(
            assets, "history", side_effect=AssertionError
        ), patch.object(assets, "load_d1", side_effect=AssertionError), patch.object(
            Direct, "losses", side_effect=AssertionError
        ):
            for family in "GMD":
                cfg = self.entries[f"U-{family}1-V0"]
                model = load_pose_corrector(cfg["checkpoint"], cfg)
                x = torch.as_tensor(self.path.copy()).requires_grad_(True)
                y = model.refine_poses(x)
                self.assertFalse(y.requires_grad)
                self.assertEqual(y.device, x.device)
                self.assertEqual(y.dtype, x.dtype)
                self.assertTrue(torch.equal(y[0], x[0]))
                checked(y.numpy())
                np.testing.assert_array_equal(x.detach().numpy(), self.path)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))

    def test_identity_and_strict_load(self):
        item = self.entry
        for opts in [
            dict(sha256="0" * 64),
            dict(method="U-M1-V0"),
            dict(explicit_scale_recovery=True),
            dict(state_sha256="0" * 64),
        ]:
            with self.assertRaises(ValueError):
                load_pose_corrector(item["checkpoint"], dict(item, **opts))
        artifact = torch.load(item["checkpoint"], map_location="cpu", weights_only=True)
        self.assertEqual(set(artifact), {"format", "method", "state", "source_sha256"})
        del artifact["state"]["units"]
        with self.assertRaises(RuntimeError):
            _build(item["method"], artifact["state"], inference=True)

    def test_first_gauge_and_preservation_of_input_scale(self):
        # Exact power-of-two rescaling is confined to this unit test.
        original = _poses(self.path)[2]
        larger = self.path.copy()
        larger[:, :3, 3] *= 2
        alt = _poses(larger)[2]
        np.testing.assert_array_equal(alt[..., :3, 3], 2 * original[..., :3, 3])
        np.testing.assert_array_equal(original[0, 0], np.eye(4))
        model = load_pose_corrector(self.entry["checkpoint"], self.entry)
        h = np.array([[0, -1, 0, 1], [1, 0, 0, -2], [0, 0, 1, 0.5], [0, 0, 0, 1.0]])
        np.testing.assert_allclose(
            model.refine_poses(h @ self.path),
            h @ model.refine_poses(self.path),
            atol=1e-5,
            rtol=0,
        )
        np.testing.assert_array_equal(
            model.refine_poses(self.path, frame="first")[0], np.eye(4)
        )
        bad = self.path.copy()
        bad[7, :3, 0] *= -1
        for data in (self.path[:14], bad, self.path[None][:0]):
            with self.assertRaises(ValueError):
                model.refine_poses(data)

    def test_portable_single_path_export(self):
        model = load_pose_corrector(self.entry["checkpoint"], self.entry)
        with TemporaryDirectory() as temporary:
            dest = Path(temporary) / "single.npz"
            checksum = model.export_poses(dest, self.path)
            self.assertEqual(assets.sha(dest), checksum)
            with np.load(dest, allow_pickle=False) as data:
                np.testing.assert_array_equal(data["input_c2w"], self.path)
                np.testing.assert_array_equal(
                    data["corrected_c2w"], model.refine_poses(self.path)
                )
                self.assertFalse(data["explicit_scale_recovery"].item())
            with self.assertRaises(FileExistsError):
                model.export_poses(dest, self.path)


if __name__ == "__main__":
    unittest.main()
