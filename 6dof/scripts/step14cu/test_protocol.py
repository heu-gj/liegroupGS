"""Read-only regression checks for locked U inputs, calibration and Smoke states."""

import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
import torch
from .run import (
    OUT,
    W,
    RROOT,
    OLD,
    H,
    U_SHA,
    ARMS,
    V0,
    b,
    assets,
    model,
    source,
    DEV,
    train,
    calibration,
    losses,
    probe,
    sha,
    digest,
    read,
    relative,
    tensor_sha,
    schedule,
)
from .fit import reload


class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(assets, "labels", wraps=assets.labels) as labels:
            entry, g, cls.d = b.data()
            assert [c.args[-1] for c in labels.call_args_list] == ["train"]
        cls.x = train.tensor(source("TRAIN"), DEV)
        cls.y = train.tensor(g, DEV)
        cls.cal = read(OUT / "gradient_calibration.json")
        cls.smoke = read(OUT / "smoke_metrics.json")

    def test_inputs_preserve_native_centers(self):
        audit = read(OUT / "input_identity_audit.json")
        self.assertFalse(audit["explicit_scale_recovery"])
        for s in U_SHA:
            data = source(s)
            meta = audit["splits"][s]
            self.assertEqual(sha(meta["path"]), U_SHA[s])
            self.assertEqual(sha(meta["identical_B0"]), U_SHA[s])
            self.assertEqual(
                tensor_sha(train.tensor(data, DEV)), meta["tensor_fp32_sha256"]
            )
            for n, t in data.items():
                with np.load(meta["paths"][n]["cache"]) as arrays:
                    q = relative(arrays["c2w"])
                q[0] = np.eye(4)
                np.testing.assert_array_equal(t, q)

    def test_no_pathwise_scaling(self):
        x = self.x[:2]
        doubled = x.clone()
        doubled[0, :, :3, 3] *= 2
        for n in V0:
            m = model(n, self.d)
            self.assertFalse(hasattr(m, "scale_head"))
            self.assertFalse(m.h0)
            q = m.chart(x)
            qq = m.chart(doubled)
            shift = lambda y: y[:, :, :3, 3] - y[:, :1, :3, 3]
            torch.testing.assert_close(shift(qq)[0], 2 * shift(q)[0])
            torch.testing.assert_close(qq[1], q[1], rtol=0, atol=0)
            self.assertTrue(
                torch.equal(self.d.normalizer.scale.cpu(), m.prior.normalizer.scale.cpu())
            )
            self.assertEqual(m.horizons, (1,))

    def test_step14b_replay(self):
        old = read(OLD / "smoke_metrics.json")
        for n in V0:
            self.assertEqual(self.smoke[n]["state"], old[n[:4]]["digest"])
            self.assertEqual(
                self.cal[n]["weights"], old[n[:4]]["calibration"]["weights"]
            )
            m = model(n, self.d)
            torch.testing.assert_close(
                losses(m, self.x, self.y, self.cal[n]),
                m.losses(self.x, self.y),
                atol=0,
                rtol=0,
            )

    def test_recalibrated_u_train(self):
        r = read(RROOT / "gradient_calibration.json")
        for n in ARMS:
            m = model(n, self.d)
            c = calibration(
                m, self.x, self.y, self.cal[n[:-1] + "0"]["weights"], int(n[-1])
            )
            self.assertEqual(self.cal[n], c)
            self.assertNotEqual(c["gt"], r["R" + n[1:]]["gt"])
            if int(n[-1]) >= 3:
                self.assertEqual(
                    c["wr"], np.clip(np.sqrt(c["gt"] / (c["gr"] + 1e-12)), 0.25, 4)
                )
                norm2 = (
                    lambda w: c["gt"] ** 2
                    + (w * c["gr"]) ** 2
                    + 2 * w * c["gt"] * c["gr"] * c["cos"]
                )
                self.assertAlmostEqual(norm2(1), c["c"] ** 2 * norm2(c["wr"]))

    def test_post_calibration_multipliers(self):
        for n in ARMS:
            org = self.cal[n[:-1] + "0"]["weights"].copy()
            org["corr"] *= [1.0, 0.1, 0.0][int(n[-1]) % 3]
            self.assertEqual(org, self.cal[n]["weights"])

    def test_train_val_disjoint(self):
        self.assertEqual((len(source("TRAIN")), len(source("VAL"))), (14, 3))
        self.assertFalse(set(source("TRAIN")) & set(source("VAL")))
        self.assertEqual(
            read(OUT / "experiment_protocol.json")["schedule_tensor_sha256"],
            tensor_sha(schedule()),
        )

    def test_u_r_pairing(self):
        u, r = [read(p / "model_config.json") for p in [OUT, RROOT]]
        self.assertEqual(len(u), 18)
        for n in u:
            for k in ("initial", "head", "params", "active", "features", "mode"):
                self.assertEqual(u[n][k], r["R" + n[1:]][k])
        self.assertEqual(
            read(OUT / "loss_configuration.json")["variants"],
            read(RROOT / "loss_configuration.json")["variants"],
        )

    @torch.no_grad()
    def test_all_smoke_states(self):
        self.assertEqual(set(self.smoke), set(ARMS))
        for n, item in self.smoke.items():
            m = reload(item, self.d)
            self.assertTrue(item["passed"] and item["eq"]["passed"])
            self.assertEqual(item["steps"], 100)
            self.assertEqual(item["geo"]["min_rank"], 6)
            self.assertFalse(m.training or any(p.requires_grad for p in m.parameters()))
            pred, _ = m(self.x)
            self.assertTrue(torch.equal(pred[:, 0], self.x[:, 0]))
            for y in pred.cpu().numpy():
                assets.checked(y)
            if n[2] == "D":
                self.assertTrue(item["geo"]["group_passed"])
            if n[2] != "G":
                self.assertTrue(item["geo"]["noncollapsed"])

    def test_probe_isolation(self):
        n = "U-D1-V5"
        m = model(n, self.d)
        before = digest(m.state_dict())
        r, _ = probe(m, self.x, self.y, self.cal[n], n, 0)
        self.assertEqual(
            next(item["weighted"] for item in r if item["term"] == "corr"), 0
        )
        self.assertEqual(before, digest(m.state_dict()))
        self.assertTrue(all(p.grad is None for p in m.parameters()))

    def test_prior_assets_unchanged(self):
        a = read(OUT / "historical_audit.json")
        for path, h in a["local"].items():
            self.assertEqual(sha(path), h)
        for key, row in a["files"].items():
            self.assertEqual(sha(b.ROOT / key), row["sha256"])
        self.assertNotEqual(W.resolve(), H.resolve())
