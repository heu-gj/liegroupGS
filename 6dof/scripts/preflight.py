"""Read-only project/environment inventory. Output stays in 6dof."""
import hashlib,json,os,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
 legacy=ROOT.parent/'3dof'; hashes={}
 for base,dirs,files in os.walk(legacy,followlinks=False):
  for name in files:
   p=Path(base)/name
   if p.is_symlink():continue
   h=hashlib.sha256()
   with p.open('rb') as f:
    for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
   hashes[str(p.relative_to(legacy))]=h.hexdigest()
 target=ROOT/'outputs/replica_6dof_baseline_v1/preflight/3dof_sha256_before.json'
 with target.open('x') as f:json.dump(hashes,f,sort_keys=True)
 print('Frozen 3dof regular files',len(hashes))
