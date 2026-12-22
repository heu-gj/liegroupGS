"""Snapshot all pre-existing project files; exclude only this phase's namespaces."""
import hashlib,json,sys,time
from pathlib import Path
ROOT=Path('/data1/users/zhangqun/projects/LiePoseGS');OUT=ROOT/'6dof/outputs/rgb_pose_encoder_pilot_v1'
EXCLUDE=[ROOT/'6dof'/part/'rgb_pose_encoder_pilot_v1' for part in ['src','scripts','configs','outputs']]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()
def snapshot():
 return {str(p.relative_to(ROOT)):{'sha256':sha(p),'size':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for base in ['3dof','6dof'] for p in (ROOT/base).rglob('*') if p.is_file() and not p.is_symlink() and not any(ex==p or ex in p.parents for ex in EXCLUDE)}
mode=sys.argv[1];start=time.monotonic();current=snapshot();(OUT/f'protected_{mode}.json').write_text(json.dumps(current,indent=2)+'\n')
if mode=='after':
 before=json.loads((OUT/'protected_before.json').read_text());diff=[p for p in before.keys()|current.keys() if before.get(p)!=current.get(p)];r={'passed':not diff,'differences':diff,'files_before':len(before),'files_after':len(current),'seconds':time.monotonic()-start};(OUT/'protection_verification.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r));assert not diff
else:print('PROTECTED_SNAPSHOT',len(current),time.monotonic()-start)
