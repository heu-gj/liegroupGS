"""Read-only tests of the pinned data and real Smoke runs."""

import unittest
from unittest.mock import patch
from .run import (
    b,
    train,
    read,
    OUT,
    OLD,
    W,
    H,
    torch,
    model,
    SCALE,
    source,
    DEV,
    MAIN,
    ARMS,
    losses,
    geometry,
    probe,
    digest,
    assets,
    checked,
    feature_mask,
    np,
)
from .fit import reload


class Regression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(assets, "labels", wraps=assets.labels) as labels:
            cls.entry, g, cls.d = b.data()
            assert [c.args[-1] for c in labels.call_args_list] == ["train"]
        cls.x = train.tensor(source("TRAIN"), DEV)
        cls.y = train.tensor(g, DEV)
        cls.cfg = read(OUT / "gradient_calibration.json")
        cls.info = read(OUT / "smoke_metrics.json")

    def test_archive_unchanged(self):
        audit = read(OUT / "historical_audit.json")
        for key, expected in audit["hashes"].items():
            self.assertEqual(assets.sha(b.ROOT / key), expected, key)
        for folder in (OUT, W):
            self.assertTrue(folder.name.startswith("step14C_"))

    def test_paths(self):
        self.assertNotEqual(OUT, OLD)
        self.assertNotEqual(W, H)
        self.assertEqual(set(self.entry["split"]["train"]), set(source("TRAIN")))
        self.assertFalse(set(source("TRAIN")) & set(source("VAL")))

    def test_frozen_input(self):
        for s in ["TRAIN", "VAL"]:
            with np.load(H / f"{s}_R0.npz") as z:
                for key, x in source(s).items():
                    np.testing.assert_array_equal(x, z[key])

    def test_geometric(self):
        m = model("R-G1-V0", self.d)
        self.assertFalse(hasattr(m.prior, "encoder"))
        self.assertEqual(set(m.losses(self.x, self.y)), {"pose", "motion", "corr"})

    def test_mlp(self):
        m = model("R-M1-V0", self.d)
        self.assertFalse(hasattr(m.prior, "action"))
        self.assertTrue(hasattr(m.prior, "motion"))

    def test_group(self):
        m = model("R-D1-V0", self.d)
        a = self.x[:, 1]
        z = m.prior(a)
        torch.testing.assert_close(
            m.prior.action(a, z), (m.prior.motion_matrix(a) @ z[..., None]).squeeze(-1)
        )
        self.assertTrue(geometry(m, self.x)["group_passed"])

    def test_masks(self):
        def features(name):
            m = model("R-D1-" + name, self.d)
            buf = []
            m.head.register_forward_pre_hook(lambda _, args: buf.append(args[0]))
            m(self.x)
            self.assertIn("latent", m.losses(self.x, self.y))
            return buf[0]

        ref = features("V0")
        self.assertEqual(ref.size(-1), 304)
        for tag in ["MaskAll", "ResidualOnly", "ZOnly"]:
            target = ref.clone()
            if tag != "ZOnly":
                target[..., 12:28] = 0
            if tag != "ResidualOnly":
                for j in range(12):
                    target[..., 34 + 23 * j : 50 + 23 * j] = 0
            self.assertTrue(torch.equal(features(tag), target))
            self.assertTrue(torch.equal(target[..., 0:12], ref[..., 0:12]))
            self.assertEqual(
                self.cfg["R-D1-" + tag]["weights"], self.cfg["R-D1-V0"]["weights"]
            )

    def test_history_and_p0(self):
        for k in ["R-D1-V0", "R-M1-V0"]:
            m = model(k, self.d)
            self.assertTrue(self.info[k]["historical_hash_match"])
            ref = read(OLD / "pilot_metrics.json")[k[:4]]
            self.assertEqual(self.cfg[k]["weights"], ref["calibration"]["weights"])
            self.assertEqual(
                digest(m.head.state_dict()),
                read(OLD / "model_config.json")[k[:4]]["head"],
            )
            torch.testing.assert_close(
                losses(m, self.x, self.y, self.cfg[k]),
                m.losses(self.x, self.y),
                atol=0,
                rtol=0,
            )

    def test_calibration(self):
        for k in MAIN:
            c = self.cfg[k]
            v = int(k[-1])
            old = self.cfg[k[:-1] + "0"]
            self.assertEqual(
                c["weights"]["corr"], old["weights"]["corr"] * [1, 0.1, 0][v % 3]
            )
            for j in old["weights"].keys() - {"corr"}:
                self.assertEqual(c["weights"][j], old["weights"][j])
            if v < 3:
                self.assertEqual(c["wr"], 1)
            else:
                self.assertAlmostEqual(c["wr"], np.clip(np.sqrt(c["ratio"]), 0.25, 4))
                t, r, h, c0 = c["gt"], c["gr"], c["cos"], c["c"]
                a = lambda w: t * t + w * w * r * r + 2 * w * t * r * h
                self.assertAlmostEqual(c0 * c0 * a(c["wr"]), a(1.0))

    def test_probe(self):
        key = "R-D1-V5"
        cal = self.cfg[key]

        def update(measure):
            m = model(key, self.d)
            opt = torch.optim.Adam(m.parameters(), lr=0.0003)
            if measure:
                rec, _ = probe(m, self.x, self.y, cal, key, 0)
                self.assertEqual(
                    next(r["weighted"] for r in rec if r["term"] == "corr"), 0.0
                )
            parts = losses(m, self.x[:4], self.y[:4], cal)
            sum(cal["weights"][k] * v for k, v in parts.items()).backward()
            opt.step()
            return digest(m.state_dict())

        self.assertEqual(update(True), update(False))

    def test_scale(self):
        m = reload(self.info[SCALE], self.d)
        y, a = m(self.x)
        self.assertEqual(a.shape, (14, 1, 1))
        self.assertTrue((a > 0).all())
        self.assertTrue(torch.equal(y[..., :3, :3], self.x[..., :3, :3]))
        torch.testing.assert_close(y[..., :3, 3], a * self.x[..., :3, 3])
        norm = lambda t: torch.nn.functional.normalize(t[..., :3, 3].flatten(1))
        torch.testing.assert_close(norm(y), norm(self.x))

    def test_smoke(self):
        self.assertEqual(set(self.info), set(ARMS))
        for n, z in self.info.items():
            m = reload(z, self.d)
            self.assertFalse(m.training or any(p.requires_grad for p in m.parameters()))
            p, _ = m(self.x)
            self.assertTrue(torch.equal(p[:, 0], self.x[:, 0]))
            for path in p.cpu().numpy():
                checked(path)
            self.assertTrue(z["eq"]["passed"])
            if n != SCALE:
                self.assertEqual(m.horizons, (1,))
                self.assertEqual(m.links.size(-1), 12)
                self.assertEqual(z["geo"]["min_rank"], 6)
                self.assertLess(z["geo"]["fd_max_abs"], 1e-6)
                if n[2] != "G":
                    self.assertTrue(z["geo"]["noncollapsed"])
