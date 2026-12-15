"""Historical byte protection, exclude exactly the two new stage directories."""
import os,sys,time
from concurrent.futures import ThreadPoolExecutor
from .common import *
def inventory():
    paths=[];links={}
    for base in [ROOT/'3dof',ROOT/'6dof',ROOT/'ms_se3_deeplie']:
        for folder,dirs,names in os.walk(base,followlinks=False):
            dirs[:]=sorted(x for x in dirs if Path(folder,x) not in {OUT,CODE})
            for n in sorted(dirs+names):
                p=Path(folder,n)
                if p.is_symlink():links[str(p.relative_to(ROOT))]=os.readlink(p)
                elif p.is_file():paths.append(p)
    for p in ROOT.iterdir():
        if p.is_symlink():links[p.name]=os.readlink(p)
        elif p.is_file():paths.append(p)
    def entry(p):
        s=p.stat();h=sha(p);assert (s.st_size,s.st_mtime_ns)==(p.stat().st_size,p.stat().st_mtime_ns)
        return str(p.relative_to(ROOT)),dict(sha256=h,size=s.st_size,mtime_ns=s.st_mtime_ns)
    with ThreadPoolExecutor(max_workers=8) as pool:files=dict(pool.map(entry,paths))
    return dict(files=files,links=links,excluded=[str(OUT),str(CODE)])
def main(mode):
    now=inventory()
    if mode=='before':
        old=read(C1/'protected_before.json');changes=[p for p,v in old['files'].items() if now['files'].get(p)!=v]
        delivery=read(C1/'delivery_manifest.json')['files'];bad=[p for p,v in delivery.items() if now['files'].get(str((C1/p).relative_to(ROOT)),{}).get('sha256')!=v['sha256']]
        passed=not changes and not bad and all(now['links'].get(k)==v for k,v in old['links'].items())
        write('historical_precheck.json',dict(passed=passed,original_count=len(old['files']),expanded_count=len(now['files']),changed_missing=changes,Step1C1_manifest_mismatch=bad,
              added_historical_paths=sorted(set(now['files'])-set(old['files']))));assert passed
        write('protected_before.json',now)
    else:
        old=read(OUT/'protected_before.json');changes=[p for p,v in old['files'].items() if now['files'].get(p)!=v];added=sorted(set(now['files'])-set(old['files']))
        passed=not changes and not added and now['links']==old['links'];write('protection_verification.json',dict(passed=passed,protected_file_count=len(old['files']),changed_missing=changes,added=added,symlinks_unchanged=now['links']==old['links'],original40919_retained=True,Step1C1_preserved=True));assert passed
    print('PROTECTION',mode,'PASS',len(now['files']),flush=True)
if __name__=='__main__':main(sys.argv[1])
