import json,hashlib,time
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/se3_deeplie_pretrain_v1'
def write_json(p,data):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def td(t):return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def stats(x):
 a=np.asarray(x,dtype=float)
 if not len(a):return {'count':0}
 return {'count':len(a),'min':float(a.min()),'p10':float(np.quantile(a,.1)),'p33':float(np.quantile(a,1/3)),'median':float(np.median(a)),'p67':float(np.quantile(a,2/3)),'p90':float(np.quantile(a,.9)),'p99':float(np.quantile(a,.99)),'max':float(a.max()),'mean':float(a.mean()),'std':float(a.std())}
def config():return json.loads((ROOT/'configs/se3_deeplie_pretrain_v1/protocol.json').read_text())
def state_digest(model):return hashlib.sha256(b''.join(k.encode()+v.detach().cpu().contiguous().numpy().tobytes() for k,v in sorted(model.state_dict().items()))).hexdigest()
