"""Numerical review checks and a disposable smoke test of the matched orchestration."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.cameras.se3 import se3_exp
from src.se3_deeplie_v1.representation import PoseRepresentation
from step14a import train
from step14a.assets import read, sha, digest, SEED
from step14a.metrics import relative
from . import OLD, paired, review, run, scoring, verify_archive


class ReviewTests(unittest.TestCase):
    def test_scalar_projection_matches_direct(self):
        rng = np.random.default_rng(41)
        rms = lambda a: np.sqrt((a*a).sum(axis=1).mean())
        x = rng.normal(size=(15,3))
        x[0] = 0
        for scale in (0.8, 2., -1.):
            y = scale*x + rng.normal(size=(15,3))*.4
            y[0] = 0
            s = max(0., (x*y).sum()/(x*x).sum())
            q = rms(x/rms(x)-y/rms(y))
            a,b = review.decompose(rms(x-y),q,rms(y)**2)
            self.assertAlmostEqual(a,rms(s*x-y))
            self.assertAlmostEqual(b*b, rms(x-y)**2-rms(s*x-y)**2)
            if s > 0:
                self.assertAlmostEqual(b,rms((1-s)*x))
        with self.assertRaises(ValueError):
            review.decompose(1., 1., 100.)

    def test_archive_and_mse_budget(self):
        verify_archive()
        self.assertEqual(review.audit_logs()["verified_source_files"],21)
        scores,paths,deleted,parts = review.audit_paths()
        self.assertEqual(len(paths),85)
        self.assertEqual(len(deleted),85)
        self.assertAlmostEqual(scores["VAL"]["B0-R"][review.T],220.033526,places=5)
        self.assertAlmostEqual(scores["VAL"]["B2"][review.RES],71.49637,places=4)
        for split in ("TRAIN","VAL"):
            for d in scores[split].values():
                self.assertAlmostEqual(d[review.T]**2, d[review.SCALE]**2+d[review.RES]**2)
        for ref in ("B0-L","B1"):
            for k in (review.T,review.R,review.S):
                self.assertAlmostEqual(sum(z["fraction"] for z in parts
                                           if z["reference"]==ref and z["metric"]==k),1.)

    def test_historical_replay_gate(self):
        from step14as.run import save_csv
        previous = read(OLD/"scoring_summary.json")
        radius = read(OLD/"per_frame_radius_replay.json")["direct_rmse_mm"]
        summary = {}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for split in ("TRAIN","VAL"):
                summary[split] = {"L":{m:dict(previous[split][h])
                                       for m,h in dict(base="B0-L",**run.REPLAY).items()}}
                save_csv(out/(split.lower()+"_pose_metrics.csv"),
                         [dict(trajectory=n,method="base",scale_source="R",translation_rmse_mm=v["B0-R"])
                          for n,v in radius[split].items()])
            run.verify_scores(summary,out)
            summary["VAL"]["L"]["D1"][review.T] += .01
            with self.assertRaises(AssertionError):
                run.verify_scores(summary,out)

    def test_unchanged_seed_and_head(self):
        self.addCleanup(torch.set_rng_state,torch.get_rng_state())
        prior = PoseRepresentation("C", [0., 0., 0.], 1.)
        old = read(OLD/"pilot_metrics.json")
        for arm, previous in paired.BASE.items():
            torch.manual_seed(SEED)
            model = paired.PairedCorrector(arm,prior)
            info = old["arms"][previous]
            self.assertEqual(sum(p.numel() for p in model.parameters()),info["parameters"])
            self.assertEqual(digest(model.head.state_dict()),info["head_initial_sha256"])


class RunnerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(torch.set_rng_state,torch.get_rng_state())
        self.addCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)
        self.root = Path(tmp.name)
        self.prev = self.root/"pilot_fake"
        self.prev.mkdir()
        torch.manual_seed(14)
        gt = se3_exp(torch.randn(17,15,6).cumsum(1)*.08)
        obs = gt @ se3_exp(torch.randn(17,15,6)*.01)
        self.gt, self.manifest, self.scales, self.radii = {}, {}, {}, {}
        for s,key in (("TRAIN","train_oof_learned"),("VAL","val_learned")):
            ids = [i for i in range(17) if (i in [6,8,13])==(s=="VAL")]
            self.gt[s] = {f"traj_{i:03d}":gt[i].numpy() for i in ids}
            self.scales[key] = dict.fromkeys(self.gt[s],1.1)
            self.radii[s] = {"B0-R":dict.fromkeys(self.gt[s],1.25)}
            for m in ("B0","B0-L","B1","B2","B3"):
                data = {f"traj_{i:03d}":relative(obs[i].numpy()) for i in ids}
                if m=="B0-L":
                    for x in data.values():
                        x[:,:3,3] *= 1.1
                path = self.prev/f"{s}_{m}.npz"
                np.savez(path,**data)
                self.manifest[path.name]=sha(path)

    def source(self,s):
        return run.inputs(self.prev,s,self.gt[s],self.manifest,self.scales,self.radii)

    def test_digest_and_scale_checks(self):
        self.assertEqual(run.find_run(self.root,None,self.manifest),self.prev)
        x = self.source("TRAIN")
        for n in self.gt["TRAIN"]:
            np.testing.assert_allclose(x["R"]["base"][n][:,:3,3],x["L"]["base"][n][:,:3,3]*(1.25/1.1))
        self.scales["train_oof_learned"]["traj_000"] = 1.2
        with self.assertRaises(AssertionError):
            self.source("TRAIN")
        (self.prev/"VAL_B3.npz").write_bytes(b"invalid")
        with self.assertRaises(ValueError):
            run.find_run(self.root,self.prev,self.manifest)

    def test_two_inputs_five_new_fits_and_freeze_before_scoring(self):
        prior = PoseRepresentation("C", [.01, -.02, .03], 1.2)
        x = train.tensor(self.source("TRAIN")["L"]["base"],"cpu")
        y = train.tensor(self.gt["TRAIN"],"cpu")
        rng = np.random.default_rng(SEED)
        ids = np.stack([rng.choice(14,train.BATCH,replace=False) for _ in range(2)]).astype("<i8")
        old = read(OLD/"pilot_metrics.json")
        old["identity"].update(train_tensor_sha256=digest(dict(x=x,y=y)),d1_state_sha256=digest(prior.state_dict()),
                               train_schedule_sha256=hashlib.sha256(ids.tobytes()).hexdigest())
        for row in old["arms"].values():
            row["steps"] = 2
        out,figs = self.root/"results",self.root/"figures"
        events = []

        def source(s):
            events.append(s)
            if s=="VAL":
                for q in ("L","R"):
                    self.assertTrue(read(out/q/"paired_checkpoint_manifest.json")["frozen"])
            return self.source(s)

        def label(s):
            events.append(s)
            if s=="val":
                frozen = read(out/"frozen_pose_manifest.json")
                self.assertEqual(len(frozen),20)
                self.assertTrue(all(sha(self.root/f)==h for f,h in frozen.items()))
            return self.gt[s.upper()]

        with patch.multiple(train, SMOKE=1, PILOT=2), patch.object(scoring,"_figures"):
            scores = run.study(source,label,lambda g: prior,old,out,figs,self.root,"cpu")
        self.assertEqual(events,["TRAIN","train","VAL","val"])
        self.assertEqual(len(scores["paired"]["VAL"]),21)
        self.assertEqual(len((out/"L"/"replayed_initial_gradients.csv").read_text().splitlines()),37)
        self.assertEqual(set(read(out/"L"/"pilot_metrics.json")["arms"]),{"M1"})
        self.assertEqual(set(read(out/"R"/"pilot_metrics.json")["arms"]),set(paired.ARMS))
        self.assertEqual(scores["VAL"]["L"]["M6"],scores["VAL"]["L"]["D1"])
        with patch.object(run,"ROOT",self.root/"6dof"):
            dest = {d:run.ROOT/d/"sample" for d in ("results","figures")}
            files = run.publish(self.root,dest)
            self.assertFalse(any(f.endswith((".npz",".pt",".npy")) for f in files))
            with self.assertRaises(ValueError):
                run.publish(self.root,dest)


if __name__ == "__main__":
    unittest.main()
