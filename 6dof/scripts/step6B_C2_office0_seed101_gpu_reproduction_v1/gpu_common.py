"""Path and hash checks for the GPU-only hardware reproduction."""
from pathlib import Path
import os
import sys

HERE = Path(__file__).resolve().parent
SIX = HERE.parents[1]
ROOT = SIX.parent
NAME = HERE.name
OUT = SIX/'outputs/MS_SE3_DeepLie'/NAME
CONFIG = SIX/'configs'/NAME/'protocol_lock.json'
CPU_NAME = 'step6B_C2_office0_seed101_paired_v1'
CPU = SIX/'outputs/MS_SE3_DeepLie'/CPU_NAME
REPORT = SIX/'results'/CPU_NAME
sys.path.insert(0,str(HERE.parent/CPU_NAME))
import shared as historical
from shared import BASE, old, read, sha

# Keep the historical namespace immutable and route new writes explicitly.
def write(name,value):
    old.pilot.write_json(OUT/name,value)


def verify_inputs(cfg):
    files = dict(read(CPU/'historical_input_manifest.json')['sha256'])
    for p,digest in read(REPORT/'delivery_verification.json')['archived_sha256'].items():
        if p.startswith(f'6dof/scripts/{CPU_NAME}/') or p.startswith(f'6dof/results/{CPU_NAME}/'):
            files[p]=digest
    paths = dict(C1_start=BASE/'C1/step0000.pt',C1_final=BASE/'C1/step5000.pt',
                 CPU_final=CPU/'checkpoints/step5000.pt',window_schedule=BASE/'sample_schedule.npz',
                 q_replay=CPU/'augmentation_schedule.csv')
    files.update({str(p.relative_to(ROOT)):cfg['asset_sha256'][name] for name,p in paths.items()})
    for artifact in read(CPU/'checkpoint_manifest.json')['checkpoints']:
        files[artifact['path']]=artifact['sha256']
    for name in ('training_log.csv','augmentation_exposure.json','protocol_lock.json','validation_curve.json'):
        relative = str((REPORT/name).relative_to(ROOT))
        files[str((CPU/name).relative_to(ROOT))]=files[relative]
    for path, digest in files.items():
        if sha(ROOT/path)!=digest:
            raise ValueError(f'Historical SHA-256 mismatch: {path}')
    return files, paths

def inventory():
    records={}
    for top in (ROOT/'3dof',SIX):
        for folder,dirs,files in os.walk(top):
            dirs[:]=[d for d in dirs if d not in (NAME,'.git','__pycache__')]
            for filename in files:
                p=Path(folder)/filename
                if p.suffix!='.pyc':
                    s=p.lstat()
                    records[str(p.relative_to(ROOT))]=[s.st_size,s.st_mtime_ns,s.st_mode,s.st_ino]
    return records
