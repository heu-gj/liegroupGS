"""Run after freeze. No VAL GT access in this test suite."""

from unittest.mock import patch
import unittest
from . import evaluate as ev
from .fit import reload
from .run import ARMS, SCALE, OUT, W, b, read, torch, train, np, source, DEV, assets


class Freeze(unittest.TestCase):
    def test_score_guard(self):
        with patch.object(
            ev, "frozen_arrays", side_effect=ValueError("incomplete")
        ), patch.object(assets, "labels") as loader:
            with self.assertRaises(ValueError):
                ev.score()
            loader.assert_not_called()

    def test_manifest_guard(self):
        with patch.object(
            ev, "read", return_value={"checkpoint_sha": "invalid"}
        ), patch.object(assets, "labels") as loader:
            with self.assertRaises(AssertionError):
                ev.labels({}, "VAL")
            loader.assert_not_called()

    def test_complete(self):
        manifest = read(ev.MANIFEST)
        self.assertEqual(len(manifest["files"]), 46)
        self.assertTrue(all(x["passed"] for x in manifest["eq"].values()))
        for a in ["R-M1-V0", "R-D1-V0"]:
            self.assertTrue(
                read(OUT / "pilot_metrics.json")[a]["historical_hash_match"]
            )
        self.assertEqual(max(manifest["historical_max_abs"].values()), 0.0)

    @torch.no_grad()
    def test_replay(self):
        arrays = ev.frozen_arrays()
        d1 = b.data()[2]
        for s in ["TRAIN", "VAL"]:
            raw = source(s)
            x = train.tensor(raw, DEV)
            for a, row in read(OUT / "pilot_metrics.json").items():
                m = reload(row, d1)
                self.assertEqual(row["steps"], 1000)
                self.assertFalse(
                    m.training or any(p.requires_grad for p in m.parameters())
                )
                y = m(x)[0]
                self.assertTrue(torch.equal(y[:, 0], x[:, 0]))
                frozen = arrays[s + "_" + a]
                reference = train.tensor(frozen, DEV)
                if a == SCALE:
                    torch.testing.assert_close(y, reference)
                    for k, p in frozen.items():
                        np.testing.assert_array_equal(p[:, :3, :3], raw[k][:, :3, :3])
                else:
                    self.assertTrue(torch.equal(y, reference), a)
