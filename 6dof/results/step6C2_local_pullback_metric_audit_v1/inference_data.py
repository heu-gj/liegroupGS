"""Output and read-only filesystem bookkeeping."""
import csv
import json
import os
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]


def inventory_for():
    results={}
    for top in (ROOT/'3dof',ROOT/'6dof'):
        for folder,dirs,names in os.walk(top):
            dirs[:]=[d for d in dirs if d not in (HERE.name,'.git','__pycache__')]
            for name in names:
                p=Path(folder)/name
                if p.suffix!='.pyc':
                    s=p.lstat()
                    results[str(p.relative_to(ROOT))]=(s.st_size,s.st_mtime_ns,s.st_mode,s.st_ino)
    return results


def write(name,obj):
    with (HERE/name).open('x') as stream:
        json.dump(obj,stream,indent=2,allow_nan=False)
        stream.write('\n')


def table(name,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (HERE/name).open('x',newline='') as stream:
        w=csv.DictWriter(stream,fields,lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def describe(values):
    values=np.asarray(values)
    return dict(mean=float(values.mean()),median=float(np.median(values)),p95=float(np.quantile(values,.95)))
