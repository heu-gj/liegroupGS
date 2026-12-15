"""CPU setup and append-only phase artifacts."""
import hashlib,json,os,time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3];CODE=Path(__file__).resolve().parent
OUT=ROOT/'6dof/outputs/MS_SE3_DeepLie/step1C'

def setup(seed=0):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('Require CUDA_VISIBLE_DEVICES empty')
    torch.set_default_dtype(torch.float64);torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True);torch.manual_seed(seed)

def config():return json.loads((CODE/'config_v1.json').read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def thash(t):return hashlib.sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()
def values(t):return t.detach().tolist()
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:json.dump(x,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as f:torch.save(x,f)
def check_lock():
    lock=json.loads((OUT/'protocol_lock.json').read_text())
    assert all(sha(ROOT/p)==s for p,s in lock['files'].items()),'Protocol changed'
    return lock

def scales(cfg=None):
    import math
    cfg=cfg or config();s=cfg['physical_scales']
    return torch.tensor([math.radians(s['rotation_deg'])]*3+[s['translation_m']]*3)

def peak_mb():
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024

def stamp():return {'date':'2026-11-23','unix_ns':time.time_ns()}
