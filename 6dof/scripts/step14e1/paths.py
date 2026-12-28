"""Shared paths. TRAIN readers and evaluation readers live in separate modules."""
from pathlib import Path
import numpy as np
from step14a.assets import read, write, sha, LOCK, SPLIT

ROOT = Path(__file__).resolve().parents[2]
D = ROOT.parents[1] / 'LiePoseGS-step14d/6dof/outputs/step14D_vggt_deeplie_3dgs_v1'
DR = ROOT / 'results' / D.name
W, R, FIG = (ROOT / x / 'step14E1' for x in ('outputs', 'results', 'figures'))
for path in (W, R, FIG):
    path.mkdir(exist_ok=True, parents=True)
BASE = 'f9d590519aa111a907edb7b4df510d5598fc40f9'
SPLIT_FILE = ROOT / 'results' / SPLIT


def split():
    if sha(SPLIT_FILE) != LOCK:
        raise ValueError("Step9 manifest changed")
    return read(SPLIT_FILE)['scenes']['office_2']


def train_ids():
    s = split()['split']
    ids = np.concatenate([t for _,t in sorted(s['train'].items())])
    assert len(set(ids)) == 210 and set(ids).isdisjoint(sum(s['val'].values(), []))
    return ids


def exclusive(path, **arrays):
    with path.open('xb') as f:
        np.savez(f, **arrays)
