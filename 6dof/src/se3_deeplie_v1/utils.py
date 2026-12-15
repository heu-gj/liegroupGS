import json,hashlib
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/se3_deeplie_v1'
def write_json(path,data):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def protocol():return json.loads((ROOT/'configs/se3_deeplie_v1/protocol.json').read_text())
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def tensor_digest(t):return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def stats(values):
 a=np.asarray(values,dtype=float)
 if not len(a):return {'count':0}
 return {'count':int(len(a)),'min':float(a.min()),'p10':float(np.quantile(a,.1)),'median':float(np.median(a)),'p90':float(np.quantile(a,.9)),'max':float(a.max()),'mean':float(a.mean()),'std_population':float(a.std())}
