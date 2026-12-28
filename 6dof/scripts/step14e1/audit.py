"""Run before any optimization, on a physical A100."""
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.spatial.transform import Rotation
from step14a import vggt
from step14d.adapter import resize, verify_pixels
from step14d.train import config
from src.gs.renderer_6dof import render_gaussians, project_points
from src.gs.gaussian_model import GaussianModel
from .paths import ROOT, D, DR, R, W, BASE, LOCK, read, write, sha, split, train_ids


def numeric():
    T = np.eye(4)
    T[:3,:3] = Rotation.from_rotvec([.4,-.25,.11]).as_matrix()
    T[:3,3] = [1.4,-.3,.9]
    K = np.array([[95.34,0,80],[0,95.34,60],[0,0,1.]])
    uv = np.array([[43.5,20.5],[110.5,56.5],[76.5,94.5]])
    points = (np.c_[uv,np.ones(3)] @ np.linalg.inv(K).T)*np.array([1.,2.,3.])[:,None]
    X = points @ T[:3,:3].T + T[:3,3]
    flip = np.diag([1,-1,-1,1])
    err = dict(cv_gl_cv=float(abs(T @ flip @ flip - T).max()),
               w2c_c2w=float(abs(vggt.to_c2w(np.linalg.inv(T)[None,:3])[0]-T).max()))
    values = GaussianModel(torch.tensor(X,device='cuda',dtype=torch.float32),
            torch.eye(3,device='cuda'),torch.full((3,1),.022,device='cuda')).values()
    render,alpha,_ = render_gaussians(values,torch.tensor(T).cuda().float(),torch.tensor(K).cuda().float(),160,120)
    peaks = np.array([np.unravel_index(int(render[0,:,:,c].argmax()),(120,160))[::-1] for c in range(3)])
    err['gsplat_color_peak_px'] = float(np.max(np.abs(peaks+.5-uv)))
    assert float(alpha.max()) > .45
    for scale,angle,key in [(1.,0.,'project'),(1.,.67,'rigid'),(3.7,.81,'similarity')]:
        rot = Rotation.from_rotvec([angle,.4*angle,0]).as_matrix()
        shift = np.array([2.,.7,-.32])*angle
        pose = T.copy()
        pose[:3,:3] = rot @ T[:3,:3]
        pose[:3,3] = scale*rot@T[:3,3]+shift
        pix,z = project_points(*map(torch.tensor,(scale*X@rot.T+shift,pose,K)))
        err[key+'_px'] = float(abs(pix.numpy()-uv).max())
        err[key+'_z'] = float(abs(z.numpy()-scale*points[:,2]).max())
    with np.load(next(iter(read(DR/'input_manifest.json')['train'].values()))['cache']) as cache:
        err['resize_px'] = max(verify_pixels(k,resize(k)) for k in cache['K'])
    assert max(err.values()) < 1e-6, err
    return err


def main():
    branch = 'exp/step14d-vggt-deeplie-3dgs-pilot'
    def git(*args):
        return subprocess.check_output(['git',*args],text=True).strip()
    assert git('-C',str(D.parents[1]),'rev-parse','HEAD') == BASE
    remote = git('ls-remote','origin','refs/heads/'+branch).split()[0]
    assert remote == BASE
    archive = read(DR/'frozen_manifest.json')
    manifest = read(DR/'input_manifest.json')
    files = {}
    def check(path,digest):
        actual = sha(path)
        assert actual == digest, path
        files[str(path)] = actual

    for record in archive['inputs'] + list(archive['runs'].values()) + [v['log'] for v in archive['runs'].values()]:
        check(record['path'],record['sha256'])
    assert len(archive['runs']) == 16 and archive['steps']==48000
    source = ROOT.parents[1]/'vggt-step14a'
    code = {}
    vggt._source(source,code)
    check(Path.home()/'.cache/vggt/model.pt',manifest['cache_identity']['weights_sha256'])
    check(D/'vision.npz',manifest['sha256'])
    check(D/'sift_train.npz',read(DR/'registration_audit.json')['raw_matches_sha256'])
    s = split()
    check(Path(s['root'])/'transforms.json',s['transforms_sha256'])
    ids = train_ids()
    assert set(ids) | set(sum(s['split']['val'].values(),[])) == set(range(255))
    for key, record in manifest['train'].items():
        assert record['frame_ids']==s['split']['train'][key]
        check(record['cache'],record['sha256'])
        for rgb in record['rgb']:
            check(Path(s['root'])/'rgb'/rgb['name'],rgb['sha256'])
    scene = np.load(D/'scene.npz')
    np.testing.assert_array_equal(ids,scene['ids'])
    k = scene['K']
    old = pd.read_csv(DR/'summary.csv').set_index('method')
    old1 = pd.read_csv(DR/'sensitivity.csv').set_index('method')
    train = pd.read_csv(DR/'train_view_diagnostics.csv').groupby('method').psnr.mean()
    rec = {name:dict(train=train[name],P0=old.psnr[name],P1=old1.psnr[name],
                blank=int(old.background_only[name])) for name in ['J-A0','J-B0']}
    np.testing.assert_allclose(list(rec['J-A0'].values()),[30.0307,9.9408,11.5313,22],atol=.0001)
    assert 'A100' in torch.cuda.get_device_name()
    cfg = config()
    def fov(k):
        return np.degrees(2*np.arctan(np.array([80,60])/np.diagonal(k,axis1=-2,axis2=-1)[...,:2])).mean(axis=0).tolist()
    report = dict(base=BASE,remote=remote,split_sha256=LOCK,train=ids.tolist(),val=s['split']['val'],
        history=rec,source=code,files=files,platform=sys.version,
        packages={n:version(n) for n in ['torch','torchvision','gsplat','lpips','scipy','numpy','matplotlib','pandas']},
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.total,memory.free,driver_version',
                                     '--format=csv'],text=True),renderer=cfg,
        historical_mean_K=k.mean(0).tolist(),historical_mean_fov_deg=fov(k),
        known_fov_deg=fov(np.array(read(Path(s['root'])/'transforms.json')['K'])[None]),tests=numeric())
    print(rec,len(files),report['tests'],flush=True)
    write(R/'audit.json',report)


if __name__=='__main__':
    main()
