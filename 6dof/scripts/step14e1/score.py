"""Evaluate specified frozen endpoints with no checkpoint search."""
import argparse
import time
import numpy as np
import torch
from .paths import W, R, read, sha
from .evaluate import evaluate, frozen_renderer


def score(run):
    meta = read(R/f'{run}_fit.json')
    ck = W/meta['checkpoint']
    key = meta['scene']
    scene = W/f'{key}.npz'
    family = 'E2' if key.startswith(('E2','E3','E4')) else 'E5a' if key.startswith('E5') else key
    shared = W/f'{family}.npz'
    assert sha(ck)==meta['checkpoint_sha'] and sha(scene)==meta['scene_sha']
    state = torch.load(ck,map_location='cuda',weights_only=True)
    assert state['step']==meta['steps'] and state['run']==run
    with np.load(scene) as s:
        ids, k, rgb, initial = [s[n] for n in ('ids','K','rgb','c2w')]
    with np.load(shared) as base:
        np.testing.assert_array_equal(ids,base['ids'])
        reference = base['c2w']
    native = W/'highres_val.npz' if run=='E2-F' or key.startswith('E5') else None
    hashes = {str(p):sha(p) for p in (ck,scene,shared,native) if p is not None}
    with torch.no_grad():
        evaluate(run,frozen_renderer(state),state['c2w'].cpu().numpy(),initial,reference,k,rgb,
                 highres_val=native,ids=ids,provenance=hashes)
    assert all(sha(f)==d for f,d in hashes.items())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('runs',nargs='+')
    p.add_argument('--wait',action='store_true')
    args=p.parse_args()
    for name in args.runs:
        deadline = time.time()+7200
        while args.wait and not (R/f'{name}_fit.json').exists():
            if time.time()>deadline:
                raise TimeoutError(name)
            time.sleep(2)
        score(name)
