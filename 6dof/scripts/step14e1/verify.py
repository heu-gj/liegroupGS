"""Check the frozen scene, weight, evaluation and publication records. Run before publishing."""
from pathlib import Path
import re

import fitz
import numpy as np
import pandas as pd
from PIL import Image

from .paths import BASE, D, FIG, R, ROOT, W, read, sha, split, train_ids, write
from .report import ORDER, prefix

CODE = ROOT / 'scripts/step14e1'


def inventory(roots):
    files = sorted(p for root in roots for p in root.rglob('*') if p.is_file()
                   and '__pycache__' not in p.parts and p.suffix not in ('.log', '.pyc'))
    return {p: sha(p) for p in files if p != R / 'SHA256SUMS'}


def manifest(path, hashes):
    path.write_text(''.join(f'{digest}  {p.relative_to(ROOT)}\n' for p, digest in hashes.items()))


def check_models(h):
    train = train_ids()
    val = sum(split()['split']['val'].values(), [])
    assert len(set(val)) == 45 and not set(train).intersection(val)
    for level in ('low', 'high'):
        v = read(R / f'vggt_{level}.json')
        np.testing.assert_array_equal(train, [f['id'] for f in v['inputs']])
        assert v['status'] == 'complete' and v['split'] == 'TRAIN' and v['scene_forwards'] == 1
        assert not any(v[k] for k in ('overlap_registration', 'gt_extrinsics', 'gt_depth', 'input_K'))
        assert len(v['global_attention']) == 24 and {x['tokens'] for x in v['global_attention']} == {218610}
        for path, digest in v['files'].items():
            assert h[W / path] == digest
    for side, info in read(R / 'highres_capture.json')['output'].items():
        p = W / info['name']
        assert h[p] == info['sha256']
        with np.load(p) as z:
            assert set(z.files) == {'ids', 'K', 'rgb'}
            np.testing.assert_array_equal(z['ids'], train if side == 'train' else val)
    assert h[W / 'matches.npz'] == read(R / 'matches.json')['sha']
    assert h[W / 'E5b_init.pt'] == h[W / 'E5a_init.pt']
    rows, snapshots, shared = 0, set(), {}
    for name in ORDER:
        p = prefix(name)
        a = read(R / f'{p}_audit.json')
        assert a['frozen'] and not a['failures']
        rows += a['rows']
        for item in a['renders'].values():
            assert h[W / Path(item['path']).name] == item['sha256']
        if p.startswith('history_'):
            assert sha(D / f'{name}.pt') == a['inputs']['sha256']
            family = name[2]
        else:
            run = read(R / f'{name}_fit.json')
            key = run['scene']
            init = read(R / f'{key}_init.json')
            assert run['scene_sha'] == init['scene_sha'] == h[W / f'{key}.npz']
            assert run['init_sha'] == init['init_sha'] == h[W / f'{key}_init.pt']
            assert h[W / run['checkpoint']] == run['checkpoint_sha']
            assert len(pd.read_csv(R / f'{name}_curve.csv')) == run['steps']
            for entry in run['snapshots'].values():
                assert h[W / entry['path']] == entry['sha256']
                snapshots.add(entry['path'])
            family = 'low' if key.startswith(('E2', 'E3', 'E4')) else 'high' if key.startswith('E5') else key
        tr = a['transforms']['P2_shared']
        assert tr == shared.setdefault(family, tr)
    assert len(snapshots) == 59 and rows == 15840
    mid = read(R / 'steps_audit.json')
    assert mid['frames'] == 1755 and not mid['failures'] and mid['intermediate_count'] == 39
    assert len(pd.read_csv(R / 'steps_summary.csv')) == 59
    return dict(endpoints=len(ORDER), frozen_historical=16, new_endpoints=20, training_starts=19,
                new_updates=64000, intermediate_checkpoints=39, intermediate_views=mid['frames'],
                endpoint_render_rows=rows, failures=0, shared_families=list(shared))


def figures():
    stems = {p.stem for p in FIG.glob('*.png')}
    assert stems == {p.stem for p in FIG.glob('*.pdf')}
    assert {f'{i:02d}' for i in range(1, 21)} <= {p.removeprefix('vggt_')[:2] for p in stems}
    index = []
    for stem in sorted(stems, key=lambda x: x.removeprefix('vggt_')):
        png, pdf = (FIG / (stem + ext) for ext in ('.png', '.pdf'))
        with Image.open(png) as im:
            width, height = im.size
            im.verify()
        with fitz.open(pdf) as doc:
            assert len(doc) == 1
            doc[0].get_pixmap(matrix=fitz.Matrix(.3, .3))
        index.append(dict(figure=stem, width=width, height=height, png_sha256=sha(png), pdf_sha256=sha(pdf)))
    pd.DataFrame(index).to_csv(R / 'figure_index.csv', index=False)
    (R / 'figures.md').write_text('# 图表索引\n\n' + ''.join(
        f"- {r['figure']}　[PNG](../../figures/step14E1/{r['figure']}.png) · "
        f"[PDF](../../figures/step14E1/{r['figure']}.pdf)\n" for r in index))
    return len(index)


def main():
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    audit = read(R / 'audit.json')
    assert audit['base'] == audit['remote'] == BASE
    hashes = inventory([W])
    status = check_models(hashes)
    status['figure_pairs'] = figures()
    status['server_files_excluding_logs'] = len(hashes)
    for note in [*R.rglob('*.md'), *CODE.rglob('*.md')]:
        for ref in re.findall(r'\]\(([^)\n]+)\)', note.read_text()):
            if not ref.startswith(('https://', 'http://', '#')):
                assert (note.parent / ref.split('#')[0]).exists(), (note, ref)
    for p in (R / 'paper_tables.tex').read_text().splitlines():
        if '&' in p:
            assert p.count('&') == 10 and p.endswith(r'\\')
    write(R / 'verification.json', status)
    manifest(R / 'SERVER_SHA256SUMS', hashes)
    if (R / 'diagnosis.md').is_file():
        public = inventory([R, CODE, FIG])
        assert not any(p.suffix in ('.pt', '.npz', '.npy', '.ply', '.pth') for p in public)
        manifest(R / 'SHA256SUMS', public)
    print(status)


if __name__ == '__main__':
    main()
