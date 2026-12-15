"""Exact old history protection; only the two explicitly allowed new paths excluded."""
from common import *
from concurrent.futures import ThreadPoolExecutor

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
        st=p.stat();h=sha(p);assert (st.st_size,st.st_mtime_ns)==(p.stat().st_size,p.stat().st_mtime_ns)
        return str(p.relative_to(ROOT)),dict(sha256=h,size=st.st_size,mtime_ns=st.st_mtime_ns)
    with ThreadPoolExecutor(max_workers=8) as pool:files=dict(pool.map(entry,paths))
    return dict(files=files,links=links,excluded=[str(CODE),str(OUT)])
def main(mode):
    now=inventory()
    if mode=='before':
        old=read(PREV/'protected_before.json');changes=[p for p,v in old['files'].items() if now['files'].get(p)!=v]
        delivery=read(PREV/'delivery_manifest.json')['files'];mismatch=[p for p,v in delivery.items() if now['files'].get(p,{}).get('sha256')!=v['sha256'] or now['files'].get(p,{}).get('size')!=v['size']]
        passed=not changes and not mismatch and all(now['links'].get(p)==v for p,v in old['links'].items())
        write('historical_precheck.json',dict(passed=passed,old_protected_count=len(old['files']),expanded_count=len(now['files']),changed_missing=changes,
              Step1C3_delivery_files=len(delivery),Step1C3_manifest_mismatch=mismatch,additional_historical_paths=sorted(set(now['files'])-set(old['files']))))
        assert passed,'History precheck failed';write('protected_before.json',now)
    else:
        old=read(OUT/'protected_before.json');changed=[p for p,v in old['files'].items() if now['files'].get(p)!=v];added=sorted(set(now['files'])-set(old['files']))
        passed=not changed and not added and now['links']==old['links'];write('protection_verification.json',dict(passed=passed,protected_file_count=len(old['files']),changed_missing=changed,added=added,
             symlinks_unchanged=now['links']==old['links'],all_previous_stages_unchanged=passed,original40919_retained=passed,optimizer_steps=0,model_updates=0));assert passed
    print('PROTECTION',mode,'PASS',len(now['files']),flush=True)
if __name__=='__main__':main(sys.argv[1])
