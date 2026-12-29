"""V5.4. Fixed-camera matched-initialization novel-view comparison for Replica."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from run import inputs, signature, cloud, write_csv
from geometry import sim3

OFFSETS = np.array([15, 55, 95, 135, 155, 195, 235, 275, 305])


def query_poses(poses, reference, query):
    # Map unseen GT cameras into the prediction frame. Only source centers fit Sim(3).
    _, scale, R, t = sim3(poses.astype(float), reference)
    Q = query.copy()
    Q[:, :3, :3] = R.T @ query[:, :3, :3]
    Q[:, :3, 3] = (query[:, :3, 3] - t) @ R / scale
    return Q


def gpu(x):
    import torch
    return torch.as_tensor(x, device='cuda', dtype=torch.float32).contiguous()


def initial(z):
    P, C, d = cloud(z['c2w'], z['K'], z['depth'], z['rgb'])
    mask = d > 0
    count = int(mask.sum())
    radii = 2.4 * d[mask] / np.broadcast_to(z['K'][:, 0, 0:1], d.shape)[mask]
    return dict(means=gpu(P[mask]), colors=gpu(C[mask]/255.).clamp(.01, .99).logit(),
                rotations=gpu(np.tile([1, 0, 0, 0], (count, 1))),
                sizes=gpu(np.log(radii[:, None]).repeat(3, axis=1)),
                opacity=gpu(np.full(count, -1.4)))


def draw(params, view, k):
    from gsplat import rasterization
    rendered, _, _ = rasterization(
        means=params['means'], quats=params['rotations'], scales=params['sizes'].exp(),
        opacities=params['opacity'].sigmoid(), colors=params['colors'].sigmoid(),
        viewmats=view[None], Ks=k[None], width=512, height=288, packed=False,
        near_plane=.001, far_plane=1e4)
    return rendered[0].clamp(0, 1)


def fit(init, poses, k, images, order, unit):
    import torch
    cameras = gpu(np.linalg.inv(poses))
    p = {key: torch.nn.Parameter(x.clone()) for key, x in init.items()}
    lr = dict(means=.0002*unit, colors=.018, rotations=.002, sizes=.004, opacity=.02)
    optimizer = torch.optim.Adam([{'params': [v], 'lr': lr[key]} for key, v in p.items()])
    for index in order:
        optimizer.zero_grad(set_to_none=True)
        pred = draw(p, cameras[index], k[index])
        loss = (pred-images[index]).abs().mean()
        loss.backward()
        optimizer.step()
    if not torch.isfinite(loss).item():
        raise ValueError('non-finite training loss')
    return {key: v.detach() for key, v in p.items()}


def scores(pred, target, perceptual):
    from skimage.metrics import structural_similarity
    x = pred.cpu().numpy()
    y = target.cpu().numpy()
    ssim = structural_similarity(x, y, channel_axis=2, data_range=1., gaussian_weights=True,
                                 sigma=1.5, use_sample_covariance=False)
    def batch(a):
        return a.permute(2, 0, 1)[None]*2-1
    lp = perceptual(batch(pred), batch(target)).item()
    psnr = -10*np.log10(max(float(np.mean((x-y)**2)), 1e-12))
    if not np.isfinite([psnr, ssim, lp]).all():
        raise ValueError('non-finite image metric')
    return dict(psnr_db=psnr, ssim=ssim, lpips_squeeze=lp)


def aggregate(out, rows, arms):
    metrics = ('psnr_db', 'ssim', 'lpips_squeeze')
    table = []
    for window in sorted({r['window'] for r in rows}):
        for arm in arms:
            sample = [r for r in rows if r['window']==window and r['arm']==arm]
            if len(sample) != len(OFFSETS):
                raise ValueError('incomplete paired window')
            table.append(dict(window=window, arm=arm,
                              **{k: np.mean([x[k] for x in sample]) for k in metrics}))
    write_csv(out/'views.csv', rows)
    write_csv(out/'windows.csv', table)
    means = []
    def values(arm, key):
        return np.array([r[key] for r in table if r['arm']==arm])
    for arm in arms:
        row = dict(arm=arm, windows=len(table)//len(arms))
        for k in metrics:
            a = values(arm, k)
            d = a-values('direct', k)
            row[k] = a.mean()
            row[k+'_delta'] = d.mean()
            row[k+'_wins'] = int((d < 0 if k=='lpips_squeeze' else d > 0).sum())
        means.append(row)
    write_csv(out/'summary.csv', means)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--controls', action='store_true')
    a = parser.parse_args()
    meta = json.loads((a.run/'run.json').read_text())
    if meta['source']!='omega_cache' or meta['status']!='complete' or a.steps<1:
        raise ValueError('requires completed Replica run and positive step count')
    import torch
    import lpips
    torch.manual_seed(42)
    lp = lpips.LPIPS(net='squeeze', verbose=False).cuda().eval()
    arms = ['direct', 'lie'] + (['solver', 'one', 'plain'] if a.controls else [])
    out = a.run/f'gs_{a.steps}_{len(arms)}arms'
    out.mkdir(exist_ok=False)
    rows = []
    for name, z, gt, _ in inputs(a.root, 'val', meta['starts']):
        with np.load(a.run/name/'poses.npz', allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved['direct'], z['c2w'])
            np.testing.assert_array_equal(saved['K'], z['K'])
            if saved['signature'].item() != signature(z):
                raise ValueError('inputs changed since V5.3')
            variants = {arm: saved[arm] for arm in arms}
        scene, start = name.rsplit('_', 1)
        ids = int(start)+OFFSETS
        if np.intersect1d(ids, z['frame_ids']).size:
            raise ValueError('query overlaps sources')
        base = a.root/'data'/'Replica'/scene
        Q = np.loadtxt(base/'traj.txt').reshape(-1, 4, 4)[ids]
        truth = []
        for idx in ids:
            with Image.open(base/'results'/f'frame{idx:06d}.jpg') as im:
                truth.append(np.asarray(im.convert('RGB').resize((512, 288), Image.Resampling.BICUBIC)))
        targets = gpu(np.stack(truth))/255
        testK = gpu([[256, 0, 255.5], [0, 600*288/680, 143.5], [0, 0, 1]])
        k, images = gpu(z['K']), gpu(z['rgb'])/255
        init = initial(z)
        rng = np.random.default_rng(42)
        order = np.concatenate([rng.permutation(32) for _ in range((a.steps+31)//32)])[:a.steps].tolist()
        example = [truth[4]]
        for arm, T in variants.items():
            model = fit(init, T, k, images, order, float(np.median(z['depth'])))
            views = gpu(np.linalg.inv(query_poses(T, gt, Q)))
            with torch.no_grad():
                for j, fid in enumerate(ids):
                    pred = draw(model, views[j], testK)
                    rows.append(dict(window=name, arm=arm, frame=fid,
                                     **scores(pred, targets[j], lp)))
                    if j == 4:
                        example.append((pred*255).round().byte().cpu().numpy())
            print(name, arm, flush=True)
        Image.fromarray(np.concatenate(example, axis=1)).save(out/f'{name}.png')
        aggregate(out, rows, arms)
    (out/'complete.json').write_text(json.dumps(dict(arms=arms, steps=a.steps, seed=42)))
    print((out/'summary.csv').read_text())


if __name__ == '__main__':
    main()
