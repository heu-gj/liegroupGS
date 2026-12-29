"""V5.0 input checks, V5.2 training, V5.3 paired reconstruction on held-out windows."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse, csv, json, hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from geometry import sim3,lift
from graph import train,prepare,predict,ARMS

TRAIN=('room0','room1','office0','office1')
VAL=('room2','office3')


def inputs(root,split,starts):
    if root is None:
        from demo import scene
        for seed in (range(4) if split=='train' else range(100,104)):
            z,gt,dep=scene(seed)
            yield f'synthetic_{seed}',z,gt,dep
        return
    for name in TRAIN if split=='train' else VAL:
        path=root/'data'/'Replica'/name
        trajectory=np.loadtxt(path/'traj.txt').reshape(-1,4,4)
        for start in starts:
            options=[root/'outputs'/'camera_cache'/name/f'{start}_native.npz',
                     root/'outputs'/'windows'/name/f'{start}.npz']
            fn=next((f for f in options if f.is_file()),None)
            if fn is None: raise FileNotFoundError(options)
            with np.load(fn,allow_pickle=False) as data:
                z={k:data[k] for k in ('rgb','depth','K','c2w','tokens','frame_ids','confidence') if k in data}
            ids=start+np.arange(32)*10
            np.testing.assert_array_equal(ids,z['frame_ids'])
            if 'tokens' not in z:
                tokens=root/'outputs'/'v2_tokens'/name/f'{start}.npy'
                z['tokens']=np.load(tokens,allow_pickle=False)
            if z['tokens'].shape[0]!=32 or not np.isfinite(z['tokens']).all():
                raise ValueError('invalid camera tokens')
            if z['depth'].shape!=(32,288,512): raise ValueError('use 512 x 288 native windows')
            dep=None
            if split=='val':
                dep=np.stack([np.asarray(Image.open(path/'results'/f'depth{j:06d}.png').resize(
                    (512,288),Image.Resampling.NEAREST),float)/6553.5 for j in ids])
            yield f'{name}_{start}',z,trajectory[ids],dep


def cloud(T,K,D,rgb,stride=8):
    n,h,w=D.shape
    y,x=np.mgrid[:h:stride,:w:stride]
    uv=np.broadcast_to(np.stack([x,y],-1).reshape(1,-1,2),(n,x.size,2))
    d=D[:,::stride,::stride].reshape(n,-1)
    local=lift(uv,d,K)
    pts=local@T[:,:3,:3].transpose(0,2,1)+T[:,None,:3,3]
    return pts,rgb[:,::stride,::stride].reshape(n,-1,3),d


def save_ply(path,pts,colors,good):
    v=np.empty(int(good.sum()),dtype=[('xyz','<f4',(3,)),('rgb','u1',(3,))])
    v['xyz'],v['rgb']=pts[good],colors[good]
    header=f'ply\nformat binary_little_endian 1.0\nelement vertex {len(v)}\n'
    header+=''.join('property float '+a+'\n' for a in 'xyz')
    header+=''.join('property uchar '+a+'\n' for a in ('red','green','blue'))
    with open(path,'wb') as f:
        f.write((header+'end_header\n').encode())
        v.tofile(f)


def metrics(z,T,gt,truth,synthetic,ply=None):
    aligned,s,_,_=sim3(T,gt)
    pos=np.linalg.norm(aligned[:,:3,3]-gt[:,:3,3],axis=1)
    dR=aligned[:,:3,:3].transpose(0,2,1)@gt[:,:3,:3]
    angle=np.rad2deg(np.arccos(np.clip((np.trace(dR,axis1=1,axis2=2)-1)*.5,-1,1)))
    def relative(A):
        return A[:-1,:3,:3].transpose(0,2,1)@A[1:,:3,:3]
    delta=relative(gt).transpose(0,2,1)@relative(T.astype(float))
    from scipy.spatial.transform import Rotation
    rpe=np.rad2deg(Rotation.from_matrix(delta).magnitude()).mean()
    # Point-wise Euclidean errors on a fixed raster, no mesh metric or RGB-D input to the solver.
    P,C,d=cloud(aligned,z['K'],z['depth']*s,z['rgb'])
    k=np.array([[112.,0,79.5],[0,112.,47.5],[0,0,1.]]) if synthetic else np.array(
        [[256.,0,255.5],[0,600*288/680,143.5],[0,0,1.]])
    Q,_,dz=cloud(gt,np.tile(k,(len(gt),1,1)),truth,z['rgb'])
    good=(d>0)&(dz>0)
    if not good.any(): raise ValueError('no valid points')
    errors=np.linalg.norm(P[good]-Q[good],axis=1)
    if ply is not None: save_ply(ply,P,C,d>0)
    return dict(ate_mm=1000*np.mean(pos**2)**.5,rotation_deg=angle.mean(),rpe_deg=rpe,
                point_cm=100*errors.mean(),within5cm_pct=100*np.mean(errors<.05))


def write_csv(fn,rows):
    with open(fn,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def main():
    p=argparse.ArgumentParser()
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--root',type=Path,help='external Replica + VGGT-Omega cache root')
    source.add_argument('--synthetic',action='store_true')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--pilot',action='store_true',help='use start=0 per real scene')
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    starts=[0] if a.pilot else list(range(0,1920,320))
    out=a.out
    out.mkdir(parents=True,exist_ok=False)
    meta={'source':'synthetic' if a.synthetic else 'omega_cache','seed':a.seed,
          'starts':[] if a.synthetic else starts,'status':'incomplete'}
    (out/'run.json').write_text(json.dumps(meta,indent=2))
    def training():
        for name,z,gt,_ in inputs(a.root,'train',starts):
            print('train',name,flush=True)
            yield z,gt
    models=train(training(),a.seed)
    for arm,m in models.items(): np.savez(out/f'{arm}.npz',**m)
    rows=[]
    for name,z,gt,truth in inputs(a.root,'val',starts):
        print('validation',name,flush=True)
        folder=out/name
        folder.mkdir()
        fixed={k:z[k].copy() for k in ('K','depth','c2w')}
        prepared=prepare(z)
        preds={}
        sig=signature(z)
        for arm in ARMS:
            T=predict(z,prepared,arm,models.get(arm))
            for k,val in fixed.items(): np.testing.assert_array_equal(val,z[k])
            if arm=='direct': np.testing.assert_array_equal(T,z['c2w'])
            preds[arm]=T
            ply=folder/f'{arm}.ply' if arm in ('direct','lie') else None
            rows.append(dict(window=name,arm=arm,edges=len(prepared[2][0]),
                        **metrics(z,T,gt,truth,a.synthetic,ply)))
        np.savez(folder/'poses.npz',**preds,K=z['K'],ids=z['frame_ids'],signature=sig)
    write_csv(out/'windows.csv',rows)
    summary=[]
    for arm in ARMS:
        subset=[r for r in rows if r['arm']==arm]
        summary.append(dict(source=meta['source'],arm=arm,windows=len(subset),
            **{k:np.mean([r[k] for r in subset]) for k in list(rows[0])[3:]}))
    write_csv(out/'summary.csv',summary)
    meta['status']='complete'
    (out/'run.json').write_text(json.dumps(meta,indent=2))
    print((out/'summary.csv').read_text())


def signature(z):
    h=hashlib.sha256()
    for k in sorted(z):
        a=np.ascontiguousarray(z[k])
        h.update(str((k,a.shape,a.dtype)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


if __name__=='__main__': main()
