"""Verify delivery independently against geometry and saved per-pair arrays."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

ROOT=Path(__file__).resolve().parents[3]
NAME=Path(__file__).resolve().parent.name
RESULT=ROOT/'6dof/results'/NAME
FIG=ROOT/'6dof/figures'/NAME
RAW=ROOT/'6dof/outputs/MS_SE3_DeepLie'/NAME
SOURCE=Path('/shares2/zhangqun/LiePoseGS')
REQUIRED=('protocol_lock.json','protocol.sha256','asset_hash_audit.json','transform_geometry_audit.json',
          'perturbation_manifest.csv','camera_center_displacement.csv','directional_sensitivity.csv','equivariance_residuals.csv',
          'paired_bootstrap_ci.csv','jacobian_audit.json','decision.json','diagnosis.md')


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for data in iter(lambda:f.read(1<<20),b''):
            h.update(data)
    return h.hexdigest()


def read(name):
    return json.loads((RESULT/name).read_text())


def rows(name):
    with (RESULT/name).open(newline='') as f:
        return list(csv.DictReader(f))


def replay_geometry():
    bases={r['base_pose_id']:np.array(json.loads(r['T_c2w'])) for r in rows('base_pose_manifest.csv')}
    expected={r['model'] for r in rows('equivariance_residuals.csv')}
    errors=[]; matches=0; seen={}
    # Independently reconstruct transforms with NumPy Rodrigues, from unique axis/angle
    # and the factorized base pose, then compare all saved instances.
    with gzip.open(RAW/'perturbation_instances.csv.gz','rt',newline='') as f:
        for r in csv.DictReader(f):
            mode=r['mode']; axis='xyz'.index(r['axis'])
            T=bases[r['base_pose_id']]
            key=(axis,int(r['motion_id']))
            if key not in seen:
                e=np.eye(3)[axis]
                x,y,z=e
                cross=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
                theta=float(r['angle_rad'])
                assert np.sign(theta)==int(r['sign'])
                seen[key]=np.eye(3)+np.sin(theta)*cross+(1-np.cos(theta))*(cross@cross)
            S=seen[key]
            X=T.copy()
            X[:3,:3]=T[:3,:3]@S if mode=='C' else S@T[:3,:3]
            if mode=='A':
                X[:3,3]=S@T[:3,3]
            g=np.array(json.loads(r['g_left']))
            h=np.array(json.loads(r['h_right']))
            target=np.array(json.loads(r['target_pose']))
            errors.append(max(np.max(np.abs(X-A)) for A in (target,g@T,T@h)))
            matches+=1
    assert matches==len(bases)*3*420*4
    assert max(errors)<1e-10
    return matches,max(errors),expected


def replay_residuals(models):
    summary=rows('equivariance_residuals.csv')
    tracks=[r['trajectory'] for r in rows('base_pose_manifest.csv')]
    checked=0
    maximum=0.
    with np.load(RAW/'latent_responses.npz',allow_pickle=False) as z:
        for r in summary:
            label=r['model']
            assert label in models
            select=np.ones(len(tracks),dtype=bool) if r['trajectory']=='all' else np.equal(tracks,r['trajectory'])
            a='xyz'.index(r['axis'])
            key=f'{label}__{r["mode"]}__{r["metric"]}'
            values=z[key][select,a].reshape(-1)
            for k,x in zip(('mean','median','p95'),(values.mean(),np.median(values),np.percentile(values,95))):
                maximum=max(maximum,abs(float(x)-float(r[k])))
                checked+=1
        for model in models:
            for mode in 'ABCD':
                k=f'{model}__{mode}__'
                assert np.max(np.abs(z[k+'ratio']-z[k+'residual']/np.maximum(z[k+'actual_displacement'],1e-6)))<1e-12
    assert maximum<1e-12
    return checked,maximum


def main():
    assert all((RESULT/n).is_file() for n in REQUIRED)
    assert len(list(FIG.glob('*.png')))==6
    for im in FIG.glob('*.png'):
        assert im.read_bytes().startswith(b'\x89PNG\r\n\x1a\n')
    n,geometric_delta,models=replay_geometry()
    rows_checked,matching=replay_residuals(models)
    decision=read('decision.json')
    assert decision['fd_pass'] and decision['geometry_pass'] and decision['updates']==0
    hashes=read('asset_hash_audit.json')['sha256']
    assert all(sha(SOURCE/p)==h for p,h in hashes.items())
    assert all(sha(RAW/k)==v for k,v in decision['raw_files'].items())
    assert subprocess.check_output(['git','-C',str(SOURCE),'status','--porcelain=v1'],text=True).strip().splitlines()==read('protection_verification.json')['original_status']
    artifacts={str(f.relative_to(ROOT)):sha(f) for directory in (RESULT,FIG) for f in directory.iterdir() if f.is_file()}
    with (RESULT/'delivery_verification.json').open('x') as f:
        json.dump(dict(independent_geometry_rows=n,max_abs_geometry_delta=geometric_delta,
            independent_residual_statistics=rows_checked,max_residual_statistic_delta=matching,figures=6,
            archived_assets=artifacts,historical_sha256_verified=len(hashes)),f,indent=2)
        f.write('\n')
    print(n,rows_checked,geometric_delta,matching)


if __name__=='__main__':
    main()
