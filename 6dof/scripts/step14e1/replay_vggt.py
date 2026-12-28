"""Benchmark only. Never overwrite or replace predictions used by the historical baselines."""
import time
import os
from pathlib import Path

import numpy as np
import torch

from .global_vggt import GlobalVGGT, memory
from .vggt_audit import D, REPO, WEIGHTS, input_rows
from .paths import R, read, sha, write
from step14a.vggt import preflight


def main():
    dst = R / 'vggt_split_replay.json'
    if dst.exists():
        raise FileExistsError(dst)
    rows = input_rows()
    torch.cuda.set_per_process_memory_fraction(.60)
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    model = GlobalVGGT(preflight(REPO, WEIGHTS, R / 'vggt_split_preflight', 'cuda:0'))
    load = time.perf_counter() - t
    records = []
    for name, rec in sorted(read(D)['train'].items()):
        paths = [row[2] for row in rows if row[0] == name]
        archive = Path(rec['cache'])
        assert sha(archive) == rec['sha256'] and len(paths) == 15
        t = time.perf_counter()
        arrays, forward = model.predict(paths)
        elapsed = time.perf_counter() - t
        with np.load(archive) as ref:
            diffs = {k: float(np.max(np.abs(arrays[k] - ref[k])))
                     for k in ('pose_enc', 'w2c', 'K', 'depth', 'world_points')}
        records.append(dict(track=name, forward_s=forward, preprocess_to_cpu_s=elapsed,
                            max_abs_difference=diffs, tokens=model.observed[0]['tokens']))
        del arrays
    data = dict(split='TRAIN', status='benchmark only', device=torch.cuda.get_device_name(),
                gpu=os.getenv('CUDA_VISIBLE_DEVICES'), memory=memory(), preflight_s=load, runs=records,
                forward_s=sum(r['forward_s'] for r in records), identity=model.adapter.identity,
                max_abs_difference={key: max(r['max_abs_difference'][key] for r in records) for key in diffs})
    write(dst, data)
    print(data['memory'], data['forward_s'], data['max_abs_difference'])


if __name__ == '__main__':
    main()
