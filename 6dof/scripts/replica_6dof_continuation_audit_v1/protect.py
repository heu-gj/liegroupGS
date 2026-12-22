import os,json,hashlib,time,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path('/data1/users/zhangqun/projects/LiePoseGS');NS='replica_6dof_continuation_audit_v1';OUT=ROOT/'6dof/outputs'/NS
EX=[ROOT/'6dof'/x/NS for x in ['outputs','scripts','configs']];NEWREPORTS={ROOT/'results'/('6DOF_'+n+'.md') for n in ['HISTORY_AUDIT','MATHEMATICAL_AUDIT','RANK_DIAGNOSIS','MOTION_VALIDATION','CONTINUATION_REPORT']}
def paths():
 for name in ['3dof','6dof','results','configs','ms_se3_deeplie']:
  for base,dirs,files in os.walk(ROOT/name,followlinks=False):
   dirs[:]=[d for d in dirs if Path(base)/d not in EX]
   for name in files:
    p=Path(base)/name
    if p.is_file() and p not in NEWREPORTS:yield p

def record(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 s=p.stat();return str(p.relative_to(ROOT)),{'sha256':h.hexdigest(),'size':s.st_size,'mtime_ns':s.st_mtime_ns}
t0=time.monotonic()
with ThreadPoolExecutor(max_workers=2) as pool:d=dict(pool.map(record,paths()))
if sys.argv[1]=='before':
 # Never hide an existing requiredreport fromprotection.
 assert not any(p.exists() for p in NEWREPORTS),'Required report exists; need independent version'
 value=d;file=OUT/'audit/protected_before.json'
else:
 old=json.loads((OUT/'audit/protected_before.json').read_text());bad={p:{'before':old[p],'after':d[p]} for p in old.keys()&d.keys() if old[p]!=d[p]};missing=sorted(old.keys()-d.keys());added=sorted(d.keys()-old.keys());value={'passed':not(bad or missing or added),'date':'2026-12-14','protected_files':len(old),'changed':bad,'missing':missing,'unapproved_new_paths':added,'seconds':time.monotonic()-t0};file=OUT/'audit/protection_verification.json'
with file.open('x') as f:json.dump(value,f,indent=2)
print(sys.argv[1],'files',len(d),'seconds',time.monotonic()-t0,'passed',value.get('passed',True),flush=True)
