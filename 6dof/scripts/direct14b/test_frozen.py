"""Read-only replay of genuine checkpoints. No synthetic products are published."""

import unittest
from unittest.mock import patch
import numpy as np
import torch
from . import evaluate
from .run import (
    OUT,
    WORK,
    data,
    source,
    reload_model,
    read,
    train,
    ARMS,
    OLD,
    assets,
    create,
)


class FrozenTests(unittest.TestCase):
    def test_label_barrier(self):
        with patch.object(
            evaluate, "frozen_arrays", side_effect=ValueError("missing")
        ), patch.object(assets, "labels") as labels:
            with self.assertRaises(ValueError):
                evaluate.score()
            labels.assert_not_called()

    def test_train_data_only(self):
        with patch.object(assets, "labels", wraps=assets.labels) as labels:
            data()
            self.assertEqual([c.args[-1] for c in labels.call_args_list], ["train"])

    def test_frozen_replay(self):
        frozen = evaluate.frozen_arrays()
        _, _, d1 = data()
        pilot = read(OUT / "pilot_metrics.json")
        for a in ARMS:
            m = reload_model(pilot[a], d1, "cuda")
            self.assertFalse(m.training or any(p.requires_grad for p in m.parameters()))
            x = source("VAL", a[0])
            pred = m(train.tensor(x, "cuda"))[0].cpu().numpy()
            ref = np.stack([frozen["VAL_" + a][n] for n in sorted(x)])
            np.testing.assert_array_equal(pred, ref)
        for a in ["U-G1", "U-M1", "U-D1", "U-D6"]:
            for n, v in frozen["VAL_" + a].items():
                np.testing.assert_array_equal(v, frozen["stress_" + a + "_1.0"][n])

    def test_smoke_pilot_identity(self):
        smoke, pilot = [read(OUT / (p + "_metrics.json")) for p in ["smoke", "pilot"]]
        for a in ARMS:
            self.assertEqual(smoke[a]["initial"], pilot[a]["initial"])
            self.assertEqual(smoke[a]["calibration"], pilot[a]["calibration"])
            self.assertEqual((smoke[a]["steps"], pilot[a]["steps"]), (100, 1000))
            self.assertEqual(pilot[a]["geometry"]["min_rank"], 6)
            self.assertTrue(pilot[a]["equivariance"]["passed"])
