"""Real-input pipeline invariants and fail-closed scoring."""

from unittest import TestCase, mock
import tempfile
from pathlib import Path
import numpy as np
from .common import W, OUT, ROOT, read, sha, METHODS, RUNS, split
from .collect import sealed
from .registration import assemble
from .initialize import project


class Pipeline(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v, cls.r, cls.s, cls.c = (
            dict(np.load(W / (f + ".npz")))
            for f in ["vision", "registration", "scene", "cloud"]
        )
        cls.i = read(OUT / "initial_gaussians_manifest.json")

    def test_08_registration(self):
        self.assertEqual(len(np.unique(self.r["matches"][:, :2].astype(int) // 15)), 14)
        for m in METHODS:
            a = self.r["anchors_" + m[0]]
            s = self.r["scale_" + m[0]]
            self.assertTrue(np.all(s > 0))
            np.testing.assert_allclose(a[0], np.eye(4), atol=1.0e-7)
            np.testing.assert_allclose(
                assemble(self.v[m].astype(float), a, s).reshape(210, 4, 4), self.s[m]
            )
        np.testing.assert_allclose(self.r["scale_B"], 1)

    def test_09_scales(self):
        for g in "AB":
            scale = self.r["scale_A"] if g == "A" else self.v["r_scale"]
            np.testing.assert_allclose(scale, self.c[g + "_factors"])
            d = (self.v["depth"] * scale[:, None, None, None]).reshape(-1, 120, 160)
            i, y, x = self.c[g + "_sample"].T
            xyz = project(self.s["K"], d, self.s[g + "0"], i, y, x)
            np.testing.assert_allclose(xyz, self.c[g + "_xyz"])
            np.testing.assert_allclose(
                self.c[g + "_scale"][:, 0], 1.3 * d[i, y, x] / self.s["K"][i, 0, 0]
            )

    def test_10_shared(self):
        for g in "AB":
            p = self.i["snapshots"][g]
            self.assertEqual(sha(p["path"]), p["sha256"])
            for m in RUNS:
                path = W / (m + ".json")
                if m[2] == g and path.is_file():
                    self.assertEqual(read(path)["initial_sha256"], p["sha256"])

    def test_14_train_only(self):
        s = split()["split"]
        self.assertEqual(set(self.s["ids"]), set(sum(s["train"].values(), [])))
        self.assertFalse(set(self.s["ids"]).intersection(sum(s["val"].values(), [])))
        np.testing.assert_array_equal(
            self.s["rgb"], self.v["rgb"].reshape(210, 120, 160, 3)
        )
        for f in ["adapter", "initialize", "registration", "train"]:
            code = (ROOT / "scripts/step14d" / (f + ".py")).read_text()
            self.assertNotIn("transforms.json", code)
            self.assertNotIn("ReplicaDataset", code)

    def test_15_gate(self):
        with tempfile.TemporaryDirectory() as d, mock.patch(
            "step14d.collect.OUT", Path(d)
        ):
            with self.assertRaises(ValueError):
                sealed()
            (Path(d) / "frozen_manifest.json").write_text('{"runs":{},"steps":48000}')
            with self.assertRaises(ValueError):
                sealed()

    def test_17_ledger(self):
        audit = read(OUT / "registration_audit.json")
        self.assertIn("failed", str(audit).lower())
        if (OUT / "per_view_nvs.csv").is_file():
            import pandas as pd

            for file in ["per_view_nvs", "sensitivity_views"]:
                x = pd.read_csv(OUT / (file + ".csv"))
                self.assertEqual(len(x), 720)
                self.assertIn("status", x)
                self.assertEqual(set(x.method), set(RUNS))
                for m, g in x.groupby("method"):
                    self.assertEqual(set(g["index"]), set(range(45)))
