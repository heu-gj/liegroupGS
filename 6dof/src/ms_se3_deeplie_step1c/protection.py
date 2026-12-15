"""Protect historical bytes, sizes, mtimes and symlinks without loading models."""
import hashlib,json,os,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[3]
CODE=ROOT/'6dof/src/ms_se3_deeplie_step1c'
OUT=ROOT/'6dof/outputs/MS_SE3_DeepLie/step1C'

def write(p,x):
    with p.open('x') as f:json.dump(x,f,indent=2,ensure_ascii=False);f.write('\n')

def inventory():
    paths=[];links={}
    for base in [ROOT/'3dof',ROOT/'6dof',ROOT/'ms_se3_deeplie']:
        for folder,dirs,names in os.walk(base,followlinks=False):
            dirs[:]=sorted(x for x in dirs if Path(folder,x) not in {CODE,OUT})
            for name in sorted(dirs+names):
                p=Path(folder,name)
                if p.is_symlink():links[str(p.relative_to(ROOT))]=os.readlink(p)
                elif p.is_file():paths.append(p)
    for p in ROOT.iterdir():
        if p.is_symlink():links[p.name]=os.readlink(p)
        elif p.is_file():paths.append(p)
    def entry(p):
        s=p.stat();h=hashlib.sha256()
        with p.open('rb') as f:
            for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
        assert (s.st_size,s.st_mtime_ns)==(p.stat().st_size,p.stat().st_mtime_ns),str(p)
        return str(p.relative_to(ROOT)),dict(sha256=h.hexdigest(),size=s.st_size,mtime_ns=s.st_mtime_ns)
    with ThreadPoolExecutor(max_workers=8) as pool:files=dict(pool.map(entry,paths))
    return dict(files=files,links=links,excluded=[str(CODE),str(OUT)])

def main(mode):
    started=time.perf_counter();now=inventory()
    if mode=='before':
        old=json.loads((ROOT/'6dof/outputs/MS_SE3_DeepLie/step1B_scale_gate_study/protected_before.json').read_text())
        changed=[p for p,v in old['files'].items() if now['files'].get(p)!=v]
        equal=all(now['links'].get(p)==v for p,v in old['links'].items())
        added=sorted(set(now['files'])-set(old['files']))
        result=dict(passed=len(old['files'])==40919 and not changed and equal,
                    original_count=len(old['files']),expanded_count=len(now['files']),
                    changed_missing=changed,original_symlinks_unchanged=equal,
                    additional_historical_paths=added,additional_count=len(added),
                    interpretation='Retain all original 40919 entries and additionally freeze Step1B.1 sources/results and any later delivery artifacts.',seconds=time.perf_counter()-started)
        write(OUT/'original_scope_comparison.json',result)
        if result['passed']:write(OUT/'protected_before.json',now)
    else:
        old=json.loads((OUT/'protected_before.json').read_text())
        changed=[p for p,v in old['files'].items() if now['files'].get(p)!=v]
        added=sorted(set(now['files'])-set(old['files']))
        result=dict(passed=not changed and not added and old['links']==now['links'],
                    protected_file_count=len(old['files']),changed_missing=changed,added=added,
                    symlinks_unchanged=old['links']==now['links'],original_40919_retained=True,
                    historical_checkpoint_deserialization=False,seconds=time.perf_counter()-started)
        write(OUT/'protection_verification.json',result)
    print(json.dumps({k:v for k,v in result.items() if not isinstance(v,list)}),flush=True)
    if not result['passed']:raise RuntimeError('Historical protection failed; stop')
if __name__=='__main__':main(sys.argv[1])
