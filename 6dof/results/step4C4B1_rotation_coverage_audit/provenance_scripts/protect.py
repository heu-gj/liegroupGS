from pathlib import Path
import hashlib,json,time,sys,os
ROOT=Path('/shares2/zhangqun/LiePoseGS')
OUT=ROOT/'6dof/outputs/MS_SE3_DeepLie/step4C4B1_rotation_coverage_audit'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
ALLOWED=[OUT,ROOT/'6dof/results/step4C4B1_rotation_coverage_audit',ROOT/'6dof/figures/step4C4B1_rotation_coverage_audit',ROOT/'6dof/results/step4C4A_time_diagnostic_v1']
def inventory():
 d={}
 for base in ['3dof','6dof','results']:
  for root,dirs,files in os.walk(ROOT/base,followlinks=False):
   dirs[:]=[x for x in dirs if x not in ['.git','__pycache__'] and Path(root)/x not in ALLOWED]
   for name in files:
    p=Path(root)/name
    if p.is_symlink():continue
    if not p.is_file():continue
    st=p.stat();d[str(p.relative_to(ROOT))]={'sha256':sha(p),'size':st.st_size,'mtime_ns':st.st_mtime_ns}
 return d
if __name__=='__main__':
 t=time.monotonic();mode=sys.argv[1];d=inventory();target=OUT/'audit'/('protected_before.json' if mode=='before' else 'protection_verification.json')
 if mode=='before':value=d
 else:
  old=json.loads((OUT/'audit/protected_before.json').read_text());changed={k:{'before':v,'after':d[k]} for k,v in old.items() if k in d and v!=d[k]};missing=sorted(set(old)-set(d));added=sorted(set(d)-set(old));value={'date':'2026-12-15','passed':not changed and not missing and not added,'protected_files':len(old),'changed':changed,'missing':missing,'unexpected_additions_outside_new_audit_directory':added,'seconds':time.monotonic()-t}
 with target.open('x') as f:json.dump(value,f,indent=2,allow_nan=False)
 print(json.dumps({'mode':mode,'files':len(d),'GB':sum(v['size'] for v in d.values())/1e9,'seconds':time.monotonic()-t,'passed':value.get('passed')},ensure_ascii=False),flush=True)
