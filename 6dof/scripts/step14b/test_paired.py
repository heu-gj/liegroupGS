"""Synthetic CPU regression only. No VGGT output or trained checkpoint is used."""
import copy
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from src.cameras.se3 import se3_exp
from src.se3_deeplie_v1.representation import PoseRepresentation
from step14a import train
from step14a.assets import SEED, digest, read
from step14a.model import Corrector, HORIZONS
from step14as import correction
from . import paired


class PairedTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)
        torch.manual_seed(1402)
        self.root = Path(tmp.name)
        self.d1 = PoseRepresentation("C", [-.2, .15, .1], 1.77)
        with torch.no_grad():
            self.d1.gauge_upper.normal_(std=.08)
        y = se3_exp(torch.randn(17, 15, 6).cumsum(1) * .08)
        x = y @ se3_exp(torch.randn(17, 15, 6) * .01)
        def group(data, held_out=False):
            return {f"traj_{i:03d}": path.numpy().copy() for i, path in enumerate(data)
                    if (i in (6, 8, 13)) == held_out}
        self.raw, self.gt, self.val = group(x), group(y), group(x, True)
        self.x, self.y = train.tensor(self.raw, "cpu"), train.tensor(self.gt, "cpu")
        budget = patch.multiple(train, SMOKE=1, PILOT=2)
        budget.start()
        self.addCleanup(budget.stop)

    def test_m1_keeps_six_span_context_and_changes_only_two_losses(self):
        models = {}
        for arm in paired.ARMS:
            torch.manual_seed(SEED)
            models[arm] = paired.PairedCorrector(arm, self.d1)
        m1, m6, d1, d6 = models.values()
        self.assertEqual(m1.horizons, d1.horizons)
        self.assertEqual(m6.horizons, d6.horizons)
        self.assertEqual(m6.horizons, HORIZONS)
        self.assertEqual(len(m1.starts), 14)
        self.assertEqual(len(m6.starts), 61)
        torch.testing.assert_close(m1.starts, d1.starts)
        torch.testing.assert_close(m1.ends, d1.ends)
        torch.testing.assert_close(m1.links, d6.links)
        torch.testing.assert_close(m1.valid, d6.valid)
        torch.testing.assert_close(m1(self.x), m6(self.x), rtol=0, atol=0)
        torch.testing.assert_close(d1(self.x), d6(self.x), rtol=0, atol=0)
        a, b = [model.losses(self.x, self.y) for model in (m1, m6)]
        for k in a:
            if k in ("motion", "latent"):
                self.assertFalse(torch.isclose(a[k], b[k]))
            else:
                torch.testing.assert_close(a[k], b[k], rtol=0, atol=0)
        for arm, base in [("M6", "B1"), ("D1", "B2"), ("D6", "B3")]:
            torch.manual_seed(SEED)
            historical = Corrector(base, self.d1)
            torch.testing.assert_close(models[arm].losses(self.x, self.y),
                                       historical.losses(self.x, self.y), rtol=0, atol=0)

    def test_all_arms_reload_and_match_original_three(self):
        old = digest(self.d1.state_dict())
        out, work = self.root / "out", self.root / "work"
        models = paired.train_and_freeze(self.d1, self.raw, self.gt, out, work, "cpu")
        self.assertEqual(tuple(models), paired.ARMS)
        self.assertEqual(models["M1"].horizons, (1,))
        self.assertEqual(models["M6"].horizons, HORIZONS)
        self.assertTrue(read(out / "paired_checkpoint_manifest.json")["frozen"])
        preds, eq = paired.predict(models, self.val, "cpu")
        self.assertEqual(set(preds), set(eq))
        self.assertEqual(set(preds), set(paired.ARMS))
        self.assertTrue(all(info["passed"] for info in eq.values()))
        legacy = self.root / "legacy"
        correction.train_and_freeze(self.d1, self.raw, self.gt, legacy, legacy, "cpu", "metric")
        current = read(out / "pilot_metrics.json")
        previous = read(legacy / "pilot_metrics.json")
        self.assertEqual(old, digest(self.d1.state_dict()))
        for field in ("train_tensor_sha256", "train_schedule_sha256", "train_paths"):
            self.assertEqual(current["identity"][field], previous["identity"][field])
        for arm, base in [("M6", "B1"), ("D1", "B2"), ("D6", "B3")]:
            for k in ("model_sha256", "calibration", "head_initial_sha256"):
                self.assertEqual(current["arms"][arm][k], previous["arms"][base][k])
        with (out / "initial_gradients.csv").open(newline="") as f:
            rows = {(r["arm"], r["term"], int(r["k"])): r for r in csv.DictReader(f)}
        self.assertEqual(len(rows), 48)
        for term in ("motion", "latent"):
            for arm, row in current["arms"].items():
                w = row["calibration"]["weights"][term]
                self.assertAlmostEqual(sum(float(rows[arm, term, k]["coefficient"]) for k in HORIZONS), w)
                self.assertAlmostEqual(float(rows[arm, term, 1]["cosine_with_same_term_k1"]), 1.)
            for k in HORIZONS:
                self.assertEqual(rows["M1", term, k]["gradient_l2"], rows["M6", term, k]["gradient_l2"])
                self.assertEqual(float(rows["M1", term, k]["coefficient"]) > 0, k == 1)
        # A swapped M6 checkpoint is shape-compatible with M1. Reject it even
        # if the integrity record was swapped together with the weight file.
        bad = copy.deepcopy(current)
        bad["arms"]["M1"] = current["arms"]["M6"]
        with self.assertRaisesRegex(ValueError, "identity for M1"):
            paired._reload(self.d1, bad, work / "checkpoints", "cpu", paired.ARMS)
        models["M1"].horizons = HORIZONS
        with self.assertRaisesRegex(ValueError, "supervision for M1"):
            paired.predict(models, self.val, "cpu")

    def test_m1_only_no_other_arms(self):
        models = paired.train_and_freeze(self.d1, self.raw, self.gt, self.root, self.root,
                                         "cpu", arms=("M1",))
        preds, eq = paired.predict(models, self.val, "cpu")
        self.assertEqual(list(preds), ["M1"])
        self.assertEqual(list(eq), ["M1"])
        self.assertEqual(len(list(self.root.glob("*_training.csv"))), 2)
        self.assertEqual(len(list((self.root / "checkpoints").rglob("*.pt"))), 2)
        self.assertEqual(read(self.root / "pilot_metrics.json")["arms"]["M1"]["supervision"], [1])

    def test_reject_bad_arms_or_val_in_train(self):
        for arms in ((), ("M1", "M1"), ("B1",)):
            with self.assertRaisesRegex(ValueError, "distinct arms"):
                paired.train_and_freeze(self.d1, self.raw, self.gt, self.root, self.root, "cpu", arms)
        mixed = dict(self.raw)
        mixed["traj_006"] = mixed.pop("traj_000")
        with self.assertRaisesRegex(ValueError, "TRAIN trajectories"):
            paired.train_and_freeze(self.d1, mixed, mixed, self.root, self.root, "cpu")
        self.assertFalse(any(self.root.iterdir()))


if __name__ == "__main__":
    unittest.main()
