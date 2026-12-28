"""Synthetic integration check, private temporary folders and a short training loop."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from src.cameras.se3 import se3_exp
from src.se3_deeplie_v1.representation import PoseRepresentation
from step14a import train, assets
from step14a.metrics import relative
from . import run, archived, scale, cache


class RunTests(TestCase):
    def fixture(self, folder, use_signal):
        entry,_ = assets.history(run.ROOT)
        split = entry["split"]
        ids = sorted([k for part in split.values() for k in part])
        rng = np.random.default_rng(124)
        x = se3_exp(torch.tensor(rng.normal(size=(17,15,6)).cumsum(1)*.08)).numpy()
        y = x @ se3_exp(torch.tensor(rng.normal(size=(17,15,6))*.01)).numpy()
        scales = np.exp(np.linspace(.2,1.3,17))
        if not use_signal:
            scales[:] = 2.
            scales[0] = 6. # A single outlier skews a log-intercept fit more than a median.
        y[:,:,:3,3] *= scales[:,None,None]
        y[6,:,:3,3] *= 3. # VAL corruption must not affect the training decision.
        raw,gt = dict(zip(ids,x)),dict(zip(ids,y))
        signals = np.log(scales) if use_signal else np.zeros(17)
        feats = {k:dict.fromkeys(cache.FEATURE_NAMES,float(z)) for k,z in zip(ids,signals)}
        def subset(d,s):
            return {k:d[k] for k in split[s]}
        def source(s):
            if s=="val":
                self.assertTrue((folder/"out"/"train_scale_gate.json").is_file())
            return (subset(raw,s),subset(feats,s),
                    dict(transforms_sha256=entry["transforms_sha256"],
                         paths={k:dict(frame_ids=v) for k,v in split[s].items()}))
        def labels(s):
            if s=="val":
                self.assertTrue((folder/"out"/"frozen_pose_manifest.json").is_file())
                self.assertTrue((folder/"work"/"VAL_B0-L.npz").is_file())
            return subset(gt,s)
        def radius(rows):
            return {k:{archived.COLUMNS[0]:float(np.log(np.sqrt(
                ((relative(t)[:,:3,3]-relative(t)[:,:3,3].mean(0))**2).sum(1).mean())))}
                    for k,t in rows.items()}
        targets = {k:scale.Target.from_paths(raw[k],gt[k]) for k in split["train"]}
        f = scale.crossfit(radius(subset(raw,"train")),targets,archived.COLUMNS,split["train"])
        val = scale.predict(f["final"],radius(subset(raw,"val")))
        summary,locked = {},{}
        for s in ("train","val"):
            values = {k:scale.Target.from_paths(raw[k],gt[k]) for k in split[s]}
            locked[s.upper()] = dict(B0=dict.fromkeys(values,1.))
            locked[s.upper()]["B0-S"] = f["oof_shared"] if s=="train" else dict.fromkeys(values,f["final"]["shared"])
            locked[s.upper()]["B0-R"] = f["oof_learned"] if s=="train" else val
            summary[s.upper()] = {m:scale.score_scales(values,v) for m,v in locked[s.upper()].items()}
        assets.write(folder/"radius_model.json",f)
        assets.write(folder/"frozen_scales.json",locked)
        assets.write(folder/"radius_results.json",dict(scores=summary))
        return entry,source,labels

    def test_training_gate_and_no_val_until_frozen(self):
        torch.manual_seed(740)
        for stage, signal, expected in [("pilot",True,"metric"), ("pilot",False,"rotation"),
                                        ("scale",False,"scale_only")]:
            with self.subTest(mode=expected), TemporaryDirectory() as td:
                folder = Path(td)
                entry,source,labels = self.fixture(folder,signal)
                d1 = PoseRepresentation("C",[.5,-.7,.18],1.77)
                def prior(_):
                    self.assertEqual(stage,"pilot")
                    return d1
                out,figs,work = [folder/k for k in ("out","figs","work")]
                work.mkdir()
                verify = run.verify_radius
                with (patch.object(run,"verify_radius",lambda *args:verify(*args,folder=folder)),
                      patch.multiple(train,SMOKE=1,PILOT=2),patch("step14as.scoring._plot")):
                    decision = run.run_study(stage,source,labels,entry,prior,out,figs,work,"cpu")
                self.assertEqual(decision["mode"],expected)
                self.assertTrue(assets.read(out/"per_frame_radius_replay.json")["passed"])
                self.assertEqual((out/"equivariance_audit.json").is_file(),stage=="pilot")
                self.assertFalse(decision["start_3dgs"] or decision["expand_to_nine"])
