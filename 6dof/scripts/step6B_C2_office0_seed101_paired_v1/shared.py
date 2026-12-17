"""Office_0-only inputs, protected source hashes, and frozen framework imports."""
import csv
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
NAME = HERE.name
SIX = HERE.parents[1]
ROOT = SIX.parent
OUT = SIX / 'outputs/MS_SE3_DeepLie' / NAME
CONFIG = SIX / 'configs' / NAME / 'protocol_lock.json'
PREFLIGHT = SIX / 'results/step6B_C2_office0_pilot_v1'


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prior = load_module('office0_prior',HERE.parent/'step6B_C2_office0_pilot_v1/preflight.py')
old = prior.old
historic_run = load_module('step6a_train',HERE.parent/'step6A_relative_sequence_v1/run.py')
from core import (evaluate, jacobian_audit, left_steps, normalizer, pose_metrics,
                  PoseRepresentation, relative_left, rms, rotation_geodesic, se3_exp,
                  transport, window_pool)
from src.cameras.se3 import inverse

read = prior.read
sha = prior.sha
def write(name,value):
    old.pilot.write_json(OUT/name,value)
BASE = old.A6/'formal/office_0/seed101'


def rows(name, records):
    columns = list(dict.fromkeys(key for row in records for key in row))
    with (OUT/name).open('x',newline='') as file:
        writer = csv.DictWriter(file,columns,lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


def inventory():
    result = {}
    for top in (ROOT/'3dof',SIX):
        for folder, dirs, entries in os.walk(top):
            dirs[:] = [d for d in dirs if d not in (NAME,'.git','__pycache__')]
            for entry in entries:
                path = Path(folder)/entry
                if path.suffix != '.pyc':
                    s = path.lstat()
                    result[str(path.relative_to(ROOT))] = [s.st_size,s.st_mtime_ns,s.st_mode,s.st_ino]
    return result


def checkpoint(path):
    return torch.load(path, map_location='cpu',weights_only=True)


def model_from(path, train):
    ck = checkpoint(path)
    m = PoseRepresentation('C', **normalizer(train))
    m.load_state_dict(ck['model'],strict=True)
    return m,ck


def usable_data(config):
    index,_,_ = prior.scenes()
    train,val = (index['office_0',split] for split in ('train','val'))
    actual = normalizer(train)
    assert np.allclose(actual['center'].numpy(),config['augmentation']['normalizer_center_from_train'],rtol=0,atol=1e-14)
    assert abs(float(actual['scale'])-config['augmentation']['normalizer_scale_from_train'])<=1e-14
    assert sorted(set(val['trajectory']))==config['evaluation']['validation_trajectories']
    return train,val


def verify_inputs(cfg):
    paths = dict(read(PREFLIGHT/'protection_verification.json')['source_sha256'])
    paths.update({str((BASE/name).relative_to(ROOT)):digest for name,digest in cfg['assets'].items()})
    extra = [PREFLIGHT/'support_rate_reproduction.json', PREFLIGHT/'decision.json',
             old.A6/'protocol.json', old.A6/'formal_console.log', CONFIG]
    old_manifest = read(old.A6/'training_summary.json')['runs']
    for method in ('C0','C1'):
        r = old_manifest[f'office_0/101/{method}']
        paths[str((BASE/method/'step5000.pt').relative_to(ROOT))] = r['checkpoint_hashes']['5000']
        extra.append(BASE/method/'summary.json')
    # Numerical inputs and historical code. The prior protection manifest also lists
    # unused seed202/303 and only train/val data. No test or office_1 files visited.
    paths = {p:h for p,h in paths.items() if '/seed202/' not in p and '/seed303/' not in p}
    for p in extra:
        paths[str(p.relative_to(ROOT))] = sha(p)
    for name,expected in paths.items():
        if sha(ROOT/name)!=expected:
            raise ValueError(f'SHA-256 mismatch: {name}')
    return paths
