"""Full historical SHA256 protection, including Step 0 and all Step 1A files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
NEW = {ROOT / p for p in ['6dof/src/ms_se3_deeplie_v1', '6dof/tests/ms_se3_deeplie_v1',
       '6dof/scripts/ms_se3_deeplie', '6dof/configs/ms_se3_deeplie_v1',
       '6dof/outputs/MS_SE3_DeepLie/step1B']}
OUT = ROOT / '6dof/outputs/MS_SE3_DeepLie/step1B'

def snapshot():
    files, links = {}, {}
    for base in [ROOT/'3dof', ROOT/'6dof', ROOT/'ms_se3_deeplie']:
        for folder, dirs, names in os.walk(base, followlinks=False):
            dirs[:] = sorted(n for n in dirs if Path(folder, n) not in NEW)
            for n in sorted(dirs + names):
                p = Path(folder, n)
                k = str(p.relative_to(ROOT))
                if p.is_symlink():
                    links[k] = os.readlink(p)
                elif p.is_file():
                    stat = p.stat()
                    h = hashlib.sha256()
                    with p.open('rb') as f:
                        for chunk in iter(lambda:f.read(4*1024*1024), b''):
                            h.update(chunk)
                    assert p.stat().st_mtime_ns == stat.st_mtime_ns, k
                    files[k] = {'sha256': h.hexdigest(), 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
    for p in ROOT.iterdir():
        if p.is_symlink():
            links[p.name] = os.readlink(p)
        elif p.is_file():
            files[p.name] = {'sha256': hashlib.sha256(p.read_bytes()).hexdigest(),
                             'size': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns}
    return {'files': files, 'links': links, 'excluded_new_paths': sorted(str(p) for p in NEW)}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['before','after'])
    a = parser.parse_args()
    now = snapshot()
    if a.mode == 'before':
        with (OUT/'protected_before.json').open('x') as f:
            json.dump(now, f, indent=2)
        print('PROTECTION_BEFORE', len(now['files']), flush=True)
        return
    before = json.loads((OUT/'protected_before.json').read_text())
    changed = [p for p,v in before['files'].items() if now['files'].get(p) != v]
    added = sorted(set(now['files']) - set(before['files']))
    removed = sorted(set(before['files']) - set(now['files']))
    passed = not changed and not added and not removed and now['links'] == before['links']
    report = {'passed':passed,'historical_file_count':len(before['files']), 'changed':changed,
              'added':added,'removed':removed,'symlinks_unchanged':now['links']==before['links'],
              'Step0_Step1A_included':True, 'root_Step1A_code_included':True}
    (OUT/'protection_verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)
    assert passed
if __name__ == '__main__':main()
