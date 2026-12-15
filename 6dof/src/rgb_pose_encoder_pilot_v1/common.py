import json,hashlib
from pathlib import Path
import torch,numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/rgb_pose_encoder_pilot_v1'
def write_json(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def td(t):return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def digest(m):return hashlib.sha256(b''.join(k.encode()+v.detach().cpu().contiguous().numpy().tobytes() for k,v in sorted(m.state_dict().items()))).hexdigest()
def config():return json.loads((ROOT/'configs/rgb_pose_encoder_pilot_v1/protocol.json').read_text())
