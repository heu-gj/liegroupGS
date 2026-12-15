import hashlib,json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read_config():return json.loads((ROOT/'configs/replica_6dof_baseline.yaml').read_text())
def write_json(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def code_hashes():
 return {str(p.relative_to(ROOT)):sha(p) for base in ['src','scripts','configs'] for p in (ROOT/base).rglob('*') if p.is_file() and p.suffix in ['.py','.yaml','.json','.sh']}
