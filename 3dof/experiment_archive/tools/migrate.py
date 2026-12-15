#!/usr/bin/env python3
"""Resume only the explicit, preflighted 2026-11-09 migration; never overwrite."""
import ctypes
import errno
import json
import os
from pathlib import Path

ARCHIVE = Path(__file__).resolve().parents[1]
ROOT = ARCHIVE.parents[1]
PLAN = json.loads((ARCHIVE / 'audit/dry_run_plan.json').read_text())
BEFORE = json.loads((ARCHIVE / 'audit/inventory_before.json').read_text())
JOURNAL = ARCHIVE / 'audit/move_journal.jsonl'
libc = ctypes.CDLL(None, use_errno=True)
rename = libc.renameat2
rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
rename.restype = ctypes.c_int

def journal(event):
    with JOURNAL.open('a') as f:
        f.write(json.dumps(event) + '\n')
        f.flush()
        os.fsync(f.fileno())

def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)

if __name__ == '__main__':
    assert str(ROOT) == PLAN['root']
    for move in PLAN['top_level']:
        src, dst = Path(move['source']), Path(move['destination'])
        name = move['name']
        assert name not in ['3dof', '6dof', '.git', '.agents', '.codex']
        original = next(r for r in BEFORE['entries'] if r['path'] == name)
        if not os.path.lexists(src) and os.path.lexists(dst):
            st = dst.lstat()
            assert (st.st_dev, st.st_ino) == (original['dev'], original['inode']), name
            journal({'name': name, 'state': 'confirmed_already_moved'})
            continue
        assert os.path.lexists(src) and not os.path.lexists(dst), f'Conflict: {name}'
        st = src.lstat()
        assert (st.st_dev, st.st_ino) == (original['dev'], original['inode']), name
        assert st.st_dev == dst.parent.stat().st_dev, 'Cross-filesystem move prohibited by this plan'
        journal({'name': name, 'source': str(src), 'destination': str(dst), 'state': 'intent'})
        if rename(-100, os.fsencode(src), -100, os.fsencode(dst), 1) != 0:
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code), str(src))
        sync_dir(src.parent)
        sync_dir(dst.parent)
        journal({'name': name, 'state': 'moved'})
        print(f'MOVED {name}', flush=True)
