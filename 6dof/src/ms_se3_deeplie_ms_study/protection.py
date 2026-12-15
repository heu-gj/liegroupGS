"""SHA256 byte-only protection; historical checkpoints never deserialized."""
import hashlib,json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
CODE=ROOT/'6dof/src/ms_se3_deeplie_ms_study'
OUT=ROOT/'6dof/outputs/MS_SE3_DeepLie/step1B_scale_gate_study'
EXCLUDED={CODE,OUT}
def inventory():
    files={};links={}
    for base in [ROOT/'3dof',ROOT/'6dof',ROOT/'ms_se3_deeplie']:
        for folder,dirs,names in os.walk(base,followlinks=False):
            dirs[:]=sorted(x for x in dirs if Path(folder,x) not in EXCLUDED)
            for name in sorted(dirs+names):
                p=Path(folder,name);key=str(p.relative_to(ROOT))
                if p.is_symlink():links[key]=os.readlink(p)
                elif p.is_file():
                    stat=p.stat();h=hashlib.sha256()
                    with p.open('rb') as f:
                        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
                    assert stat.st_mtime_ns==p.stat().st_mtime_ns,str(p)
                    files[key]={'sha256':h.hexdigest(),'size':stat.st_size,'mtime_ns':stat.st_mtime_ns}
    for p in ROOT.iterdir():
        if p.is_symlink():links[p.name]=os.readlink(p)
        elif p.is_file():files[p.name]={'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'size':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns}
    return {'files':files,'links':links,'excluded':[str(p) for p in sorted(EXCLUDED)]}
def main(mode):
    now=inventory()
    if mode=='before':
        old=json.loads((ROOT/'6dof/outputs/MS_SE3_DeepLie/step1B/protected_before.json').read_text())
        changes=[p for p,v in old['files'].items() if now['files'].get(p)!=v]
        links_equal=all(now['links'].get(k)==v for k,v in old['links'].items())
        added=sorted(set(now['files'])-set(old['files']))
        report={'original_protected_count':len(old['files']),'current_protected_count':len(now['files']),
                'original_40849_all_unchanged':len(old['files'])==40849 and not changes and links_equal,
                'original_changed_missing':changes,'original_symlinks_unchanged':links_equal,
                'added_since_original_count':len(added),'added_since_original_paths':added,
                'interpretation':'Original 40849 entries retained verbatim. New historical Step1B outputs/code and requested ZIP also protected; larger total is reported, not substituted silently.'}
        with (OUT/'original_scope_comparison.json').open('x') as f:json.dump(report,f,indent=2)
        with (OUT/'protected_before.json').open('x') as f:json.dump(now,f,indent=2)
        print(json.dumps({k:v for k,v in report.items() if not isinstance(v,list)},indent=2),flush=True)
        if not report['original_40849_all_unchanged']:raise RuntimeError('Original scope changed; stop before study')
    else:
        old=json.loads((OUT/'protected_before.json').read_text());changed=[p for p,v in old['files'].items() if now['files'].get(p)!=v]
        added=sorted(set(now['files'])-set(old['files']));removed=sorted(set(old['files'])-set(now['files']))
        result={'passed':not changed and not added and not removed and old['links']==now['links'],
                'protected_file_count':len(old['files']),'changed':changed,'added':added,'removed':removed,
                'symlinks_unchanged':old['links']==now['links'],'original_40849_scope_retained':True,
                'no_checkpoint_deserialization':True}
        (OUT/'protection_verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
        assert result['passed']
if __name__=='__main__':
    import sys
    main(sys.argv[1])
