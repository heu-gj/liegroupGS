import os,json,hashlib,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path('/data1/users/zhangqun/projects/LiePoseGS');N='se3_deeplie_equivariance_attribution_v1';OUT=ROOT/'6dof/outputs'/N
EXCLUDE=[OUT,ROOT/'6dof/scripts'/N,ROOT/'6dof/configs'/N]
def files():
 for top in ['3dof','6dof']:
  for base,dirs,names in os.walk(ROOT/top,followlinks=False):
   dirs[:]=[d for d in dirs if Path(base)/d not in EXCLUDE]
   for name in names:
    p=Path(base)/name
    if p.is_file():yield p

def fp(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 s=p.stat();return str(p.relative_to(ROOT)),{'sha256':h.hexdigest(),'size':s.st_size,'mtime_ns':s.st_mtime_ns}
t0=time.monotonic()
with ThreadPoolExecutor(max_workers=2) as pool:now=dict(pool.map(fp,files()))
mode=sys.argv[1]
if mode=='before':
 target=OUT/'audit/protected_before.json';value=now
else:
 old=json.loads((OUT/'audit/protected_before.json').read_text());changed={p:{'before':old[p],'after':now[p]} for p in old.keys()&now.keys() if old[p]!=now[p]};missing=sorted(old.keys()-now.keys());added=sorted(now.keys()-old.keys());target=OUT/'audit/protection_verification.json';value={'passed':not(changed or missing or added),'date':'2026-11-17','protected_files':len(old),'changed':changed,'missing':missing,'added_outside_new_namespaces':added,'seconds':time.monotonic()-t0,'excluded_new_namespaces':list(map(str,EXCLUDE))}
with target.open('x') as f:json.dump(value,f,indent=2)
print(mode,'files',len(now),'seconds',time.monotonic()-t0,'passed',value.get('passed',True),flush=True)
