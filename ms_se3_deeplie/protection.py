"""Snapshot existing research files without importing historical code."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NEW_OUTPUT = ROOT / '6dof/outputs/MS_SE3_DeepLie'

def inventory():
    files, links = {}, {}
    for base in (ROOT / '3dof', ROOT / '6dof'):
        for folder, dirs, names in os.walk(base, followlinks=False):
            dirs[:] = sorted(d for d in dirs if Path(folder, d) != NEW_OUTPUT)
            for name in sorted(dirs + names):
                p = Path(folder, name)
                key = str(p.relative_to(ROOT))
                if p.is_symlink():
                    links[key] = os.readlink(p)
                elif p.is_file():
                    h = hashlib.sha256()
                    before = p.stat()
                    with p.open('rb') as f:
                        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
                            h.update(chunk)
                    after = p.stat()
                    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                        raise RuntimeError(f'Historical file changed during read: {p}')
                    files[key] = {'sha256': h.hexdigest(), 'size': after.st_size,
                                  'mtime_ns': after.st_mtime_ns}
    for p in ROOT.iterdir():
        if p.is_symlink():
            links[str(p.relative_to(ROOT))] = os.readlink(p)
    return {'files': files, 'links': links,
            'excluded': str(NEW_OUTPUT), 'all_3dof_included': True}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['before', 'after'])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = inventory()
    if args.mode == 'before':
        path = args.output / 'protected_before.json'
        with path.open('x') as f:
            json.dump(data, f, indent=2)
        print('Protected historical files:', len(data['files']), flush=True)
        return
    before = json.loads((args.output / 'protected_before.json').read_text())
    changed = [p for p, row in before['files'].items() if data['files'].get(p) != row]
    added = sorted(set(data['files']) - set(before['files']))
    removed = sorted(set(before['files']) - set(data['files']))
    report = {'passed': not changed and not added and not removed and before['links'] == data['links'],
              'files_verified': len(before['files']), 'changed': changed, 'added': added,
              'removed': removed, 'symlinks_unchanged': before['links'] == data['links'],
              'all_3dof_included': True, 'scope': data['excluded'] + ' is the only excluded tree'}
    (args.output / 'protection_verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)
    if not report['passed']:
        raise RuntimeError('Historical protection verification failed')

if __name__ == '__main__':
    main()
