from common import *
from concurrent.futures import ThreadPoolExecutor

def inventory():
    paths=[];links={}
    for folder,dirs,names in os.walk(ROOT,followlinks=False):
        dirs[:]=sorted(n for n in dirs if Path(folder,n).resolve() not in NEW_REAL)
        for n in dirs+names:
            p=Path(folder,n)
            if p.is_symlink():links[str(p.relative_to(ROOT))]=os.readlink(p)
            elif p.is_file():paths.append(p)
    external=[]
    if (EXTERNAL/'office_0').exists():external += [p for p in (EXTERNAL/'office_0').rglob('*') if p.is_file()]
    external += list(EXTERNAL.glob('*.json'))
    # Protect metadata of all available other Replica scenes as well.
    external += list(EXTERNAL.glob('*/habitat/*.json'))
    def entry(p):
        st=p.stat();h=sha(p);assert (st.st_size,st.st_mtime_ns)==(p.stat().st_size,p.stat().st_mtime_ns)
        key=str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
        return key,dict(sha256=h,size=st.st_size,mtime_ns=st.st_mtime_ns)
    with ThreadPoolExecutor(max_workers=8) as pool:
        files=dict(pool.map(entry,paths));ef=dict(pool.map(entry,sorted(set(external))))
    return dict(files=files,external_files=ef,links=links,excluded_new_namespaces=[str(p) for p in sorted(NEW_REAL)])
def main(mode):
    now=inventory()
    if mode=='before':
        prev=ROOT/'6dof/outputs/MS_SE3_DeepLie/step1D.1';old=read(prev/'protected_before.json');delivery=read(prev/'delivery_manifest.json')['files']
        errors=[k for k,v in old['files'].items() if now['files'].get(k)!=v]
        mismatches=[k for k,v in delivery.items() if now['files'].get(k,{}).get('sha256')!=v['sha256'] or now['files'].get(k,{}).get('size')!=v['size']]
        passed=not errors and not mismatches and all(now['links'].get(k)==v for k,v in old['links'].items())
        write('historical_precheck.json',dict(passed=passed,previous_count=len(old['files']),expanded_project_count=len(now['files']),external_protected_count=len(now['external_files']),changes=errors,previous_delivery_mismatches=mismatches))
        assert passed;write('protected_before.json',now)
    else:
        old=read(OUT/'protected_before.json');changes=[k for k,v in old['files'].items() if now['files'].get(k)!=v];added=sorted(set(now['files'])-set(old['files']));ex=[k for k,v in old['external_files'].items() if now['external_files'].get(k)!=v]
        passed=not changes and not added and not ex and old['links']==now['links']
        write('protection_verification.json',dict(passed=passed,protected_project_files=len(old['files']),protected_external_files=len(old['external_files']),changed_missing=changes,unexpected_added_history=added,external_changed=ex,symlinks_unchanged=old['links']==now['links'],new_namespaces_only=True,training_steps=0,CUDA_initialized=False));assert passed
    print('PROTECTION',mode,'PASS',len(now['files']),'project,',len(now['external_files']),'external files',flush=True)
if __name__=='__main__':setup();main(sys.argv[1])
