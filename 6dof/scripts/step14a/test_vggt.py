"""Unit tests with synthetic cameras and mocked inference, no experiment scores."""
import json
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np

from .vggt import FrozenVGGT, preflight, roundtrip, to_c2w


class VGGTTests(unittest.TestCase):
    def setUp(self):
        dir_ = tempfile.TemporaryDirectory()
        self.addCleanup(dir_.cleanup)
        self.root = Path(dir_.name)

    def test_pose_roundtrip_and_camera_center(self):
        errors = roundtrip()
        self.assertLess(max(errors.values()), 1e-12)
        ext = np.array([[[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 3]]])
        pose = to_c2w(ext)
        np.testing.assert_equal(pose[0, :3, 3], [-2, 1, -3])
        # Positive z is in front, positive u goes right in OpenCV coordinates.
        np.testing.assert_equal(pose[0] @ [1, 0, 4, 1], [-2, 0, 1, 1])
        ext[0, 2, 2] = -1
        with self.assertRaises(ValueError):
            to_c2w(ext)
        with self.assertRaises(ValueError):
            to_c2w(np.full_like(ext, np.nan, dtype=float))

    def test_preflight_reports_wrong_source_and_weight(self):
        weight = self.root / "model.pt"
        weight.write_bytes(b"not weights")
        with self.assertRaisesRegex(RuntimeError, "SHA-256"):
            preflight(self.root, weight, self.root, "cpu")
        env = json.loads((self.root / "vggt_environment_audit.json").read_text())
        check = json.loads((self.root / "vggt_checkpoint_manifest.json").read_text())
        audit = json.loads((self.root / "vggt_pose_convention_audit.json").read_text())
        self.assertEqual(env["status"], "blocked")
        self.assertFalse(env["verified_source"])
        self.assertFalse(check["loaded_strict"])
        self.assertIsNone(check["matched_file"])
        self.assertIsNone(audit["official_codec_synthetic"])
        self.assertLess(audit["numpy_synthetic"]["c2w_max_abs"], 1e-12)

    def test_cache_identity_preserves_order_and_validates_hash(self):
        frames = [self.root / f"{i}.png" for i in range(15)]
        for f in frames:
            f.write_bytes(f.name.encode())
        adapter = FrozenVGGT(None, None, None, None, None, dict(revision="fixture"))
        w = np.tile(np.eye(4)[:3], (15, 1, 1))
        w[:, 0, 3] = np.arange(1, 16)
        adapter._infer = Mock(return_value={"w2c": w})
        cache = self.root / "cache"
        with self.assertRaises(ValueError):
            adapter.predict(frames[:-1], cache)
        with self.assertRaises(ValueError):
            adapter.predict([frames[0]] * 15, cache)
        c = adapter.predict(frames, cache)
        self.assertEqual(c[0, 0, 3], -1)
        np.testing.assert_array_equal(adapter.predict(frames, cache), c)
        with self.assertRaisesRegex(RuntimeError, "Stale"):
            adapter.predict(frames[::-1], cache)
        frames[0].write_bytes(b"changed")
        with self.assertRaisesRegex(RuntimeError, "Stale"):
            adapter.predict(frames, cache)
        frames[0].write_bytes(frames[0].name.encode())
        with (cache / "predictions.npz").open("ab") as f:
            f.write(b"damaged")
        with self.assertRaisesRegex(RuntimeError, "corrupt"):
            adapter.predict(frames, cache)
        adapter._infer.assert_called_once()

    @unittest.skipUnless(find_spec("torch"), "torch required for tensor interface test")
    def test_tensor_shapes_and_rgb_only(self):
        import torch
        images = [Path(f"{i}.png") for i in range(15)]
        preprocess = Mock(return_value=torch.zeros(15, 3, 14, 518))

        def model(x):
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertEqual(x.shape, (15, 3, 14, 518))
            return dict(pose_enc=torch.zeros(1, 15, 9), depth=torch.ones(1, 15, 14, 518, 1),
                        world_points=torch.ones(1, 15, 14, 518, 3))

        codec = Mock()
        codec.pose_encoding_to_extri_intri.return_value = (
            torch.eye(4)[:3].repeat(1, 15, 1, 1), torch.eye(3).repeat(1, 15, 1, 1))
        adapter = FrozenVGGT(model, preprocess, codec, torch.device("cpu"), None, {})
        arrays = adapter._infer(images)
        preprocess.assert_called_once_with([str(p) for p in images], mode="crop")
        self.assertEqual(arrays["depth"].shape, (15, 14, 518, 1))
        self.assertEqual(arrays["world_points"].shape, (15, 14, 518, 3))
        self.assertEqual(codec.pose_encoding_to_extri_intri.call_args.args[1], (14, 518))


if __name__ == "__main__":
    unittest.main()
