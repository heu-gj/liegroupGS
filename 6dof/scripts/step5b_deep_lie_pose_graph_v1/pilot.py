"""Frozen 2B representations on the Step5A graph."""
import csv
import json
import mmap
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy
import torch
from scipy.optimize import least_squares

SIX = Path(__file__).resolve().parents[2]
STEP5A = SIX / 'outputs/rgbd_se3_pose_graph_pilot_v1'
OUT = SIX / 'outputs/step5b_deep_lie_pose_graph_v1'
PRE = SIX / 'outputs/se3_deeplie_pretrain_v1'
SEEDS = (101, 202, 303)
METHODS = ('P0', 'P1', 'P2')
EDGE_SHA = '60aef14d291fe86f4bce15bd477a1715b8221b2c33768bec2ee8c628708065c8'
BASE = '05b415a52e57a00b3614f2c81950e5d99f8d2899'
INDEX = STEP5A / 'estimator_input_train_val_rgbd_only.json'
OBS = STEP5A / 'observations/rgbd_edge_manifest.json'
sys.path.insert(0, str(SIX / 'scripts/rgbd_se3_pose_graph_pilot_v1'))
import evaluate as step5a
from common import sha256, read_json, write_json, write_csv
from src.cameras.se3 import inverse, se3_exp, se3_log, rotation_geodesic
from src.se3_deeplie_pretrain_v1.inference import load_representation

SCALE = torch.from_numpy(step5a.SCALE)
SOLVER = dict(method='trf', jac='2-point', f_scale=1., max_nfev=500,
              xtol=1e-10, ftol=1e-10, gtol=1e-10)
GRAPH_WEIGHT = .1


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def inputs():
    groups = defaultdict(list)
    for frame in read_json(INDEX)['frames']:
        assert frame['split'] in ('train','val')
        groups[frame['split'],frame['trajectory_id']].append(frame)
    assert len(groups)==17 and all(len(f)==15 for f in groups.values())
    manifest = read_json(OBS)
    assert sha256(OBS)==EDGE_SHA and len(manifest['edges'])==619
    edges = defaultdict(list)
    for e in manifest['edges']:
        assert e['edge_weight']==1 and e['accepted'] and not e['GT_used']
        assert (e['split'],e['trajectory_id']) in groups
        edges[e['split'],e['trajectory_id']].append(e)
    graphs = {}
    for key, frames in sorted(groups.items()):
        chain=step5a.chain(frames,edges[key])
        ids=sorted(chain)
        used=[e for e in edges[key] if e['frame_i'] in chain and e['frame_j'] in chain]
        graphs[key]=(ids,torch.from_numpy(np.stack([chain[i] for i in ids])),used)
    return groups,graphs


def allowed_gt(groups,split):
    """Read frame offsets from the shared manifest. Decode only the allowlist."""
    assert split in ('train','val')
    allowed={f['frame_id']:f for (s,_),frames in groups.items() if s==split for f in frames}
    result={}
    with (step5a.DATA/'transforms.json').open('rb') as handle, mmap.mmap(
        handle.fileno(),0,access=mmap.ACCESS_READ
    ) as raw:
        for m in re.finditer(rb'^    \{\n      "frame_id": (\d+),',raw,re.MULTILINE):
            i=int(m[1])
            if i not in allowed:
                continue
            end=raw.find(b'\n    }',m.end())
            assert end!=-1
            row=json.loads(raw[m.start():end+6])
            assert all(row[k]==allowed[i][k] for k in allowed[i])
            result[i]=np.asarray(row['T_c2w'],dtype=np.float64)
    assert result.keys()==allowed.keys()
    return result


def teacher(entry):
    m,p=load_representation(SIX/entry['best_path'],expected_sha256=entry['best_sha256'])
    assert (p['seed'],p['kind'],p['step'])==(entry['seed'],entry['kind'],entry['best_step'])
    assert m.parameter_counts()['total']==11985
    return m.double().requires_grad_(False),p


def lock():
    assert not OUT.exists()
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=SIX.parent,text=True).strip()==BASE
    _,graphs=inputs()
    assert sha256(SIX/'results/rgbd_se3_pose_graph_pilot_v1/observations/rgbd_edge_manifest.json')==EDGE_SHA
    paths=[p for p in STEP5A.rglob('*') if p.is_file()]
    paths += [PRE/'checkpoint_manifest.json', SIX/'configs/se3_deeplie_pretrain_v1/protocol.json',
        SIX/'src/se3_deeplie_v1/representation.py',SIX/'src/se3_deeplie_v1/losses.py',SIX/'src/cameras/se3.py',
        SIX/'src/se3_deeplie_pretrain_v1/inference.py', SIX/'scripts/rgbd_se3_pose_graph_pilot_v1/evaluate.py']
    paths += sorted(Path(__file__).parent.glob('*.py'))
    entries={}
    manifest=read_json(PRE/'checkpoint_manifest.json')
    assert manifest['selected_before_final_test']
    for seed in SEEDS:
        pair={e['kind']:e for e in manifest['entries'] if e['seed']==seed and e['kind'] in ('B','C')}
        mb,b=teacher(pair['B'])
        mc,c=teacher(pair['C'])
        assert torch.equal(mb.normalizer.center,mc.normalizer.center)
        assert torch.equal(mb.normalizer.scale,mc.normalizer.scale)
        for k in ('initialization_digest','schedule_sha256','data_sha256','config'):
            assert b[k]==c[k]
        for e in pair.values():
            log=PRE/f"seed{seed}/{e['kind']}/training.jsonl"
            entries[f"{seed}/{e['kind']}"]=dict(e,training_log=str(log.relative_to(SIX)),log_sha256=sha256(log),
                initialization_digest=b['initialization_digest'],schedule_sha256=b['schedule_sha256'],data_sha256=b['data_sha256'])
            paths.extend([SIX/e['best_path'],log])
    OUT.mkdir()
    for d in ('training_logs','checkpoints'):
        (OUT/d).mkdir()
    write_json(OUT/'source_hashes.json',{str(p.relative_to(SIX)):sha256(p) for p in sorted(set(paths))})
    protocol=dict(baseline_commit=BASE,edge_sha256=EDGE_SHA,source_hashes_sha256=sha256(OUT/'source_hashes.json'),
        seeds=SEEDS,methods=METHODS,solver=SOLVER,device='CPU float64, 2 threads',
        graph='Step5A offset-1 chain prefix, all offset 1/2/3 edges on common prefix, first pose fixed I, unit physical weights',
        physical='Huber(Log(inv(Z) inv(Xi) Xj) / [50 mm, 5 deg]) componentwise',
        chart='A=(diag(1,-1,-1), 2B train normalization center), same for B/C, independent of current global gauge',
        P1='E_C(A D)-M_C(A Z inv(A)) E_C(A), D=inv(Xi) Xj',
        P2='E_B(A D)-E_B(A Z)',
        latent=dict(weight=GRAPH_WEIGHT,robust='radial Huber (1) on normalized latent vector norm',
            normalization='RMS of 16D vector changes around measured endpoints A Z, all 508 train edges, 12 signed axis right perturbations (50mm,5deg), separate per model, GT-free'),
        smoke=dict(seed=101,train_effective_rank_min=2.,variance_min=1e-4,fd_max_abs=1e-6,
            jacobian_singular_rank_threshold=1e-7,group_law_max_abs=1e-9,graph='first complete train trajectory'),
        decision=dict(gain_min=.05,other_ate_max_degradation=.02,severe_ate_degradation=.10,
            replication='mean and at least 2/3 paired seeds must pass on same primary ATE axis',
            C='no qualifying P0 gain, no >10% mean ATE degradation nor numerical failure; C beats B on normalized validation equivariance in >=2/3 seeds'),
        validation='fixed evaluation after pose state hashes, no sweep or new model selection',
        test='no test image/depth accesses or test pose record parsing; shared transforms manifest indexed only by frame ID')
    write_json(OUT/'protocol_lock.json',protocol)
    (OUT/'protocol_lock.sha256').write_text(sha256(OUT/'protocol_lock.json')+'\n')
    cfg=read_json(SIX/'configs/se3_deeplie_pretrain_v1/protocol.json')
    write_json(OUT/'training_config.json',dict(current_network_updates=0,
        runtime=dict(python=sys.version.split()[0],torch=str(torch.__version__),numpy=np.__version__,scipy=scipy.__version__),
        historical_GT='Replica office_0/office_1 train GT numeric poses and train-anchored synthetic pairs; validation for historical checkpoint selection',
        historical_config={k:cfg[k] for k in ('scene_datasets','seeds','steps','batch_size','optimizer','learning_rate',
            'gradient_clip_norm','validation_every','loss_weights','variance_floor','selection','sampling')},teacher_entries=entries))
    (OUT/'implementation_audit.md').write_text("""# Step5B 实现审计

使用经过三种子配对预训练的 Replica 6DoF 2B B/C。现有 3DoF E3 无完整 SE(3) 接口。单种子 C0 和 PCGrad 缺少同协议三种子普通编码对照。B/C 输入归一化 t 与完整 3×3 R，12→64→64→16 SiLU 编码器，解码器输出三维平移和旋转前两列。每组 11985 参数。S 由 120 个参数构成反对称矩阵，再取矩阵指数。checkpoint 验证了 B/C 各 seed 的初始化、训练序列和数据哈希一致。

2B 使用 office_0/office_1 的 train GT 位姿及 train-only 合成 pair。每组 Adam 5000 步，重建/距离/方差下限权重 1/0.1/0.1。C 额外加入系数 1 的左作用等变 MSE。公共验证重建准则确定历史 best。Step5B 冻结六个 checkpoint。

采用 T_c2w、OpenCV 相机轴和右局部更新，twist 顺序 [rho,phi]。Z 从 j 到 i。用固定 A 将预测相对运动表示为 A inv(Xi) Xj。观测 Z 在左作用接口中的输入为 A Z inv(A)。C 使用历史 M(g)=S[I4⊗(N g N^-1)]S^T。B 使用直接编码的观测端点。固定 A 由共同训练中心与固定朝向组成，使约束保持全局规范不变。代价只取当前相对运动与同一条 RGB-D 观测。两组 latent 响应只用训练边进行名义扰动归一化。P1 对 P2 的差异包含等变训练监督及运行时群作用。

群矩阵复合可以达到机器精度，编码器仍可能对真实运动存在闭合偏差。历史 office_0 验证有效秩 2.300–2.357。Smoke 检查六轴 Jacobian、有限差分、编码谱和几何满足处的残余梯度。理论上 P1 可以在物理残差为零处产生梯度。最终以实际定位为主，有效秩 2 仅作本次预注册 smoke 门槛。
""")
    print('LOCKED',len(graphs),'trajectories and',sum(len(g[2]) for g in graphs.values()),'solver edges',flush=True)


def verified():
    assert sha256(OUT/'protocol_lock.json')==(OUT/'protocol_lock.sha256').read_text().strip()
    protocol=read_json(OUT/'protocol_lock.json')
    assert sha256(OUT/'source_hashes.json')==protocol['source_hashes_sha256']
    for p,digest in read_json(OUT/'source_hashes.json').items():
        assert sha256(SIX/p)==digest,p
    return protocol


def tensors(edges):
    return torch.as_tensor(np.asarray([e['T_ij_obs'] for e in edges]),dtype=torch.float64)


class Latent:
    def __init__(self,model,train_Z):
        self.model=model
        self.anchor=torch.diag(torch.tensor([1.,-1.,-1.,1.],dtype=torch.float64))
        self.anchor[:3,3]=model.normalizer.center
        perturb=torch.cat([torch.diag(SCALE),-torch.diag(SCALE)])
        base=model(self.anchor@train_Z)
        shifted=model(self.anchor@(train_Z[:,None]@se3_exp(perturb)))
        self.scale=float((shifted-base[:,None]).square().sum(-1).mean().sqrt())
        assert np.isfinite(self.scale) and self.scale>1e-8

    def target(self,Z):
        if self.model.kind=='B':
            return self.model(self.anchor@Z)
        return self.act(Z)

    def act(self,Z):
        return self.model.action(self.anchor@Z@inverse(self.anchor),self.model(self.anchor).expand(len(Z),-1))

    def vector(self,D,target):
        return (self.model(self.anchor@D)-target)/self.scale


def models(seed):
    entries=read_json(OUT/'training_config.json')['teacher_entries']
    train=tensors([e for e in read_json(OBS)['edges'] if e['split']=='train'])
    return {m:Latent(teacher(entries[f'{seed}/{k}'])[0],train) for m,k in [('P1','C'),('P2','B')]}


def solve(graph,constraint):
    ids,initial,edges=graph
    start=time.perf_counter()
    if len(ids)==1:
        return initial.numpy(),dict(status='missing_chain',seconds=0,nfev=0,success=False)
    lookup={n:k for k,n in enumerate(ids)}
    i=[lookup[e['frame_i']] for e in edges]
    j=[lookup[e['frame_j']] for e in edges]
    Z=tensors(edges)
    inv_Z=inverse(Z)
    target=constraint.target(Z) if constraint else None

    def poses(x):
        d=torch.from_numpy(x.reshape(-1,6).copy())
        return initial@se3_exp(torch.cat([torch.zeros_like(d[:1]),d]))

    def residual(x):
        X=poses(x)
        D=inverse(X[i])@X[j]
        physical=(se3_log(inv_Z@D)/SCALE).flatten()
        if constraint:
            physical=torch.cat([physical,constraint.vector(D,target).norm(dim=-1)])
        return physical.numpy()

    def robust(z):
        rho=np.stack([z.copy(),np.ones_like(z),np.zeros_like(z)])
        above=z>1.
        x=z[above]
        rho[:,above]=np.stack([2*np.sqrt(x)-1,x**(-.5),-.5*x**(-1.5)])
        rho[:,6*len(edges):]*=GRAPH_WEIGHT
        return rho

    fit=least_squares(residual,np.zeros(6*(len(ids)-1)),loss=robust,**SOLVER)
    X=poses(fit.x)
    R=X[:,:3,:3]
    orth=float((R.transpose(-1,-2)@R-torch.eye(3)).abs().max())
    det=float((torch.linalg.det(R)-1).abs().max())
    assert torch.isfinite(X).all() and np.isfinite(fit.jac).all()
    assert max(orth,det)<1e-8 and np.array_equal(X[0].numpy(),np.eye(4))
    s=np.linalg.svd(fit.jac,compute_uv=False)
    return X.numpy(),dict(status=int(fit.status),message=fit.message,success=bool(fit.success),
        seconds=time.perf_counter()-start,nfev=int(fit.nfev),cost=float(fit.cost),
        rank=int(np.linalg.matrix_rank(fit.jac)),columns=fit.jac.shape[1],min_singular=float(s[-1]),
        condition=float(s[0]/s[-1]) if s[-1]>0 else None,orth_max=orth,det_error_max=det)


def spectrum(model,T):
    z=model(T)
    centered=z-z.mean(0)
    eig=torch.linalg.eigvalsh(centered.T@centered/(len(z)-1)).clamp_min(0)
    p=eig/eig.sum().clamp_min(1e-20)
    return dict(effective_rank=float(torch.exp(-(p*p.clamp_min(1e-20).log()).sum())),
                total_variance=float(eig.sum()),eigenvalues=eig.flip(0).tolist(),count=len(T))


def smoke():
    p=verified()
    groups,graphs=inputs()
    key=next(k for k,g in graphs.items() if k[0]=='train' and len(g[0])==15)
    T=torch.from_numpy(np.stack(list(allowed_gt(groups,'train').values())))
    c=models(101)
    results={}
    limits=p['smoke']
    try:
        for method,lc in c.items():
            model=lc.model
            observed=tensors(graphs[key][2][:9])
            target=lc.target(observed)
            axes=torch.eye(6,dtype=torch.float64)
            probes=[]
            for i in range(len(observed)):
                def f(v):
                    return lc.vector((observed[i]@se3_exp(v))[None],target[i:i+1])[0]
                z=torch.zeros(6,dtype=torch.float64,requires_grad=True)
                J=torch.autograd.functional.jacobian(f,z)
                singular=torch.linalg.svdvals(J)
                fd=torch.stack([(f(a*1e-6)-f(-a*1e-6))/2e-6 for a in axes],dim=-1)
                loss=f(z).square().sum()
                grad,=torch.autograd.grad(loss,z)
                probes.append(dict(fd_max_abs=float((J-fd).detach().abs().max()),singular=singular.tolist(),
                    rank=int((singular>limits['jacobian_singular_rank_threshold']).sum()),
                    finite=bool(torch.isfinite(grad).all() and torch.isfinite(J).all()),
                    closure=float(loss.detach().sqrt()),exact_geometry_gradient=grad.tolist()))
            a,b=se3_exp(axes[3]*.27),se3_exp(axes[1]*.18+axes[5]*.32)
            code=model(lc.anchor)
            group=max(float((model.motion_matrix(b@a)-model.motion_matrix(b)@model.motion_matrix(a)).abs().max()),
                float((model.action(b@a,code)-model.action(b,model.action(a,code))).abs().max()))
            direction=float(((lc.anchor@observed@inverse(lc.anchor))@lc.anchor-lc.anchor@observed).abs().max())
            stats=spectrum(model,T)
            results[method]=dict(latent=stats,probes=probes,train_scale=lc.scale,group_error=group,direction_error=direction)
            assert stats['effective_rank']>=limits['train_effective_rank_min'], (method,'rank')
            assert stats['total_variance']>=limits['variance_min'], (method,'variance')
            assert all(q['finite'] and q['rank']==6 and q['fd_max_abs']<limits['fd_max_abs'] for q in probes), (method,'FD')
            assert max(group,direction)<limits['group_law_max_abs'], (method,'group')
        for method in METHODS:
            _,opt=solve(graphs[key],c.get(method))
            results.setdefault(method,{})['optimizer']=opt
            assert opt['success'] and opt['rank']==opt['columns'], (method,'solve')
    except Exception as error:
        write_json(OUT/'smoke.json',dict(passed=False,results=results,error=repr(error)))
        (OUT/'smoke_report.md').write_text(f'# Smoke 未通过\n\n{error!r}\n')
        raise
    write_json(OUT/'smoke.json',dict(passed=True,trajectory=key,results=results))
    lines=['# Smoke 通过','',f'种子 101 的 {key[1]} 训练轨迹上三组收敛，图 Jacobian 满列秩。','']
    for m in ('P1','P2'):
        r=results[m]
        lines.append(f"- {m} 训练有效秩 {r['latent']['effective_rank']:.4f}，九条边均为六维满秩，最大有限差分误差 {max(q['fd_max_abs'] for q in r['probes']):.2e}，几何满足处最大归一化闭合残差 {max(q['closure'] for q in r['probes']):.4f}。")
    (OUT/'smoke_report.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)


def optimize():
    verified()
    assert read_json(OUT/'smoke.json')['passed']
    _,graphs=inputs()
    entries=read_json(OUT/'training_config.json')['teacher_entries']
    manifest={}
    baseline=None
    for seed in SEEDS:
        c=models(seed)
        for method in METHODS:
            if method=='P0' and baseline is not None:
                results=baseline
            else:
                results={}
                for (split,traj),g in graphs.items():
                    X,opt=solve(g,c.get(method))
                    results[traj]=dict(split=split,ids=g[0],edge_ids=[e['edge_id'] for e in g[2]],
                        initial=g[1].numpy(),poses=X,optimizer=opt)
                if method=='P0':
                    baseline=results
            pair=entries.get(f"{seed}/"+('C' if method=='P1' else 'B')) if method!='P0' else None
            name=f'{seed}_{method}'
            metadata=dict(protocol_sha=sha256(OUT/'protocol_lock.json'),edge_sha=EDGE_SHA,
                teacher_sha=pair['best_sha256'] if pair else None,latent_scale=c[method].scale if pair else None,
                deterministic_P0_reused=method=='P0' and seed!=101)
            path=OUT/'checkpoints'/f'{name}.json'
            write_json(path,dict(seed=seed,method=method,graphs=results,provenance=metadata))
            manifest[name]=dict(sha256=sha256(path),**metadata)
            write_csv(OUT/'training_logs'/f'{name}_pose_optimization.csv',
                [dict(split=v['split'],trajectory_id=t,**v['optimizer']) for t,v in results.items()])
            if pair:
                (OUT/'training_logs'/f'{name}_2B_training.jsonl').write_bytes((SIX/pair['training_log']).read_bytes())
            print(name,'success',sum(v['optimizer']['success'] for v in results.values()),flush=True)
    write_json(OUT/'checkpoint_manifest.json',manifest)
    write_json(OUT/'optimization_lock.json',dict(checkpoint_manifest_sha256=sha256(OUT/'checkpoint_manifest.json'),
        edge_sha=EDGE_SHA,frozen_before_validation_GT=True,optimizer_GT=False))


if __name__=='__main__':
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    phases={'lock':lock,'smoke':smoke,'optimize':optimize}
    phases[sys.argv[1]]()
