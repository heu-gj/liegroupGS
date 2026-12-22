"""Snapshot every preexisting file and verify only the authorized namespaces grow."""
import os,sys,json,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path('/data1/users/zhangqun/projects/LiePoseGS');OUT=ROOT/'outputs/GridCell_SE3/step01_prototype'
ALLOWED=[(ROOT/x).resolve() for x in ['src/gridcell','scripts/gridcell_se3','configs/gridcell_se3','outputs/GridCell_SE3/step01_prototype']]
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()
def scan():
    files=[];links={}
    for folder,dirs,names in os.walk(ROOT,followlinks=False):
        dirs[:]=[n for n in dirs if Path(folder,n).resolve()!=OUT.resolve()]
        for n in dirs+names:
            p=Path(folder,n)
            if p.is_symlink():links[str(p.relative_to(ROOT))]=os.readlink(p)
            elif p.is_file():files.append(p)
    previous=json.loads((ROOT/'outputs/GridCell_SE3/step00_replica_audit/protected_before.json').read_text())
    ext=[Path(p) for p in previous['external_files']]
    def entry(p):
        s=p.stat();v=dict(sha256=sha(p),size=s.st_size,mtime_ns=s.st_mtime_ns);assert p.stat().st_mtime_ns==s.st_mtime_ns
        return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p),v
    with ThreadPoolExecutor(max_workers=8) as pool:hist=dict(pool.map(entry,files));external=dict(pool.map(entry,ext))
    return dict(files=hist,external_files=external,links=links)
def main(mode):
    now=scan()
    if mode=='before':
        p=OUT/'protected_before.json'
        with p.open('x') as f:json.dump(now,f,indent=2)
    else:
        old=json.loads((OUT/'protected_before.json').read_text());changes=[k for k,v in old['files'].items() if now['files'].get(k)!=v];external=[k for k,v in old['external_files'].items() if now['external_files'].get(k)!=v];added=sorted(set(now['files'])-set(old['files']));unexpected=[k for k in added if not any((ROOT/k).resolve().is_relative_to(a) for a in ALLOWED)];passed=not changes and not external and not unexpected and now['links']==old['links']
        record=dict(passed=passed,protected_existing_project_files=len(old['files']),protected_external_files=len(old['external_files']),changed_or_missing=changes,external_changed=external,unexpected_new_files=unexpected,allowed_added_files=added,symlinks_unchanged=now['links']==old['links'])
        with (OUT/'protection_verification.json').open('x') as f:json.dump(record,f,indent=2)
        assert passed,record
    print('PROTECTION',mode,'PASS',len(now['files']),len(now['external_files']),flush=True)
if __name__=='__main__':main(sys.argv[1])
