"""Freeze protocol, fit uncertainty heads, then seal held-out edge weights."""
from collections import Counter
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'step5b2r_weighted_pose_graph_interface_v1'))
from weighted_solver import pilot, WeightedPoseGraph, SCALE, SOLVER
from src.cameras.se3 import inverse, se3_log

NAME=Path(__file__).parent.name
ROOT=pilot.SIX.parent
SIX=pilot.SIX
OUT=SIX/'outputs'/NAME
BASE='19b37901d6ccb3e7496e36cb80d9bacfaaa43fde'
OLD=SIX/'results/step5b2_observation_aware_uncertainty_pilot_v1'
REPAIR=SIX/'results/step5b2r_weighted_pose_graph_interface_v1'
SEEDS=pilot.SEEDS
METHODS=('M1','M2','M3')
EPS=1e-6
DECAYS=(0.,.001,.01)
STEPS=(50,100,200,300,400)
CV_FOLDS=4
LR=.003


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()


def write(name,data):
    pilot.write_json(OUT/name,data)


def table(name,rows):
    import csv
    with (OUT/name).open('x',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def stat_inventory():
    result={}
    for top in (ROOT/'3dof',SIX):
        for d,dirs,files in os.walk(top):
            dirs[:]=[p for p in dirs if p not in (NAME,'.git','__pycache__')]
            for name in files:
                if name.endswith('.pyc'):
                    continue
                p=Path(d)/name
                s=p.lstat()
                result[str(p.relative_to(ROOT))]=[s.st_size,s.st_mtime_ns,s.st_mode,s.st_ino]
    return result


def verify_sources():
    lock=pilot.read_json(OUT/'protocol_lock.json')
    assert pilot.sha256(OUT/'protocol_lock.json')==(OUT/'protocol_lock.sha256').read_text().strip()
    for path,sha in lock['source_hashes'].items():
        assert pilot.sha256(ROOT/path)==sha,path
    return lock


def freeze():
    assert git('rev-parse','HEAD')==BASE
    assert git('branch','--show-current')=='main'
    assert git('ls-remote','origin','refs/heads/main').split()[0]==BASE
    assert git('status','--porcelain=v1')==f'?? 6dof/scripts/{NAME}/'
    OUT.mkdir(exist_ok=False)
    for folder in ('checkpoints','training_logs'):
        (OUT/folder).mkdir()
    p=pilot.read_json(OLD/'protocol_lock.json')
    quality=p['quality_fields']
    old_labels=pilot.read_json(OLD/'train_supervision_audit.json')
    old_models=pilot.read_json(OLD/'encoder_input_audit.json')['teachers']
    fixed=pilot.read_json(REPAIR/'decision.json')
    chart=pilot.read_json(REPAIR/'chart_distribution_audit.json')
    assert fixed['Weight Interface']==fixed['chart_A']=='PASS' and fixed['chart_B']=='FAIL'
    assert (REPAIR/'weighted_solver_definition.md').is_file()
    assert np.array_equal(old_labels['D'],SCALE)
    expected=pilot.read_json(SIX/'results/step5b_deep_lie_pose_graph_v1/training_config.json')['teacher_entries']
    official={(e['seed'],e['kind']):e for e in pilot.read_json(pilot.PRE/'checkpoint_manifest.json')['entries']}
    teacher={}
    for seed,kind in product(SEEDS,('B','C')):
        key=f'{seed}/'+kind
        e=expected[key]
        alias=f"{seed}_"+('P1' if kind=='C' else 'P2')
        sha=pilot.sha256(SIX/e['best_path'])
        assert sha==old_models[alias]['sha256']==chart['checkpoints'][alias]['sha256']==e['best_sha256']==official[seed,kind]['best_sha256']
        teacher[key]=e
    original=pilot.read_json(pilot.OBS)
    train=[e for e in original['edges'] if e['split']=='train']
    fold_ids=[sorted({e['trajectory_id'] for e in train})[i::CV_FOLDS] for i in range(CV_FOLDS)]
    assert len(train)==508 and sum(map(len,fold_ids))==14
    assert sum(e['split']=='val' for e in original['edges'])==111
    assert pilot.sha256(pilot.OBS)==pilot.EDGE_SHA
    assert pilot.sha256(SIX/'results/rgbd_se3_pose_graph_pilot_v1/observations/rgbd_edge_manifest.json')==pilot.EDGE_SHA
    historic=pilot.read_json(REPAIR/'source_hashes.json')
    paths={ROOT/k for k in historic if 'final_test_geometric_probes' not in k}
    for folder in (REPAIR,SIX/'outputs'/REPAIR.name,SIX/'figures'/REPAIR.name,SIX/'scripts'/REPAIR.name):
        paths.update(f for f in folder.rglob('*') if f.is_file())
    paths.update([pilot.PRE/'checkpoint_manifest.json',pilot.INDEX,Path(pilot.__file__),pilot.OBS])
    paths.update(Path(__file__).parent.glob('*.py'))
    sha={str(x.relative_to(ROOT)):pilot.sha256(x) for x in sorted(paths)}
    assert all(sha[k]==v for k,v in historic.items() if k in sha)
    write('protected_metadata_before.json',stat_inventory())
    lock={
        'head':BASE,'data':'Replica office_0, historical Step5A','edge_sha256':pilot.EDGE_SHA,
        'train_edges':508,'val_edges':111,'teacher_entries':teacher,'anchor_A':chart['chart_anchor'],
        'quality_fields':quality,'log1p_fields':quality[:5]+['reprojection_rmse_px'],
        'M2':'E_B(A @ Z)-E_B(A), frozen Latent.target',
        'M3':'rho_C(A @ Z @ inv(A)) E_C(A)-E_C(A), frozen Latent.target/motion',
        'input_normalization':'column means and population SD from fitting partition; floor on SD 1e-8; no clipping',
        'D':SCALE.tolist(),'labels':'Log(inv(inv(T_i_gt) @ T_j_gt) @ Z_obs)/D; [rho,phi]',
        'head':'float64 Linear(d,32), SiLU, Linear(32,1), softplus+epsilon; trainable dims M1=9, M2/M3=25',
        'epsilon':EPS,'nll':'0.5*(energy/sigma2+6*log(sigma2)); no additive constant',
        'optimizer':'full batch AdamW; lr .003; default betas and eps; no scheduler/gradient clipping',
        'regularizers':DECAYS,'candidate_steps':STEPS,'cv_folds':fold_ids,
        'selection':'min macro internal holdout trajectory NLL; tie earlier step then smaller decay',
        'seeds':SEEDS,'refit':'full train for chosen steps; reset same seed; no validation reads',
        'edge_weights':'exact reciprocal of positive variance; no clipping or weight normalization; external Huber multiplier',
        'solver':SOLVER,'primary':'translation_ATE_RMSE_m','secondary':'rotation_ATE_RMSE_deg',
        'decision':{'relative_primary_gain':.05,'other_ATE_max_degradation':.02,
            'pair_stability':'macro across seeds; at least 2 of 3 seed macro comparisons and 2 of 3 trajectory means improve translation; no seed or trajectory mean rotation degrades >2%',
            'additional_value':'M3 vs both M1 and M2 on translation: positive macro improvement, consistency rule and <=2% rotation degradation',
            'uncertainty':'lower macro validation trajectory NLL than comparison and >=2 of 3 paired seed wins; calibration and rank correlation reported separately',
            'outcomes':'A if M3 passes P0 and M1/M2 contrasts, B if any learned method passes P0 but A fails, C if M3 paired NLL improves over M2 without qualifying localization, else D'},
        'calibration':'quintile boundaries from own full-train fitted predictions, fixed before external evaluation; outer bins open; compare P0 unit weights only for positioning, and constant train variance as uncertainty reference',
        'evaluation_seal_order':['heads','validation RGB-D predictions/weights','graph solutions and P0 pose/cost parity','validation GT numeric scoring'],
        'source_hashes':sha,
    }
    write('protocol_lock.json',lock)
    (OUT/'protocol_lock.sha256').write_text(pilot.sha256(OUT/'protocol_lock.json')+'\n')
    (OUT/'protocol_addendum.md').write_text("""# Step5B-2V 协议补充

2B 的普通 B 和 Deep Lie C 继续冻结。Step5B 的 Latent.target 返回运动后的编码值，Step5B 在图损失内把它和预测端点编码相减。本阶段只用观测，显式减去同模型 E(A)。M2 的目标由编码器重编码 AZ。M3 由历史左作用接收 A Z inv(A)。两组运动向量都是 16 维。输入不含身份标识，计数和重投影 RMSE 使用 log1p。质量与隐空间列采用相同的标准化策略。

训练内部四折按训练轨迹 ID 排序轮转，每折训练独立的标准化和头。相同头配置、全批 AdamW、学习率 0.003。权重衰减 0、0.001、0.01，每项最多 400 步，在 50/100/200/300/400 步比较留轨迹 NLL。比较先在每条轨迹求均值再等权平均。选定后按相同种子重新初始化并全量拟合。严格共同种子的 M2/M3 头结构和随机初值一致。数值稳定项为 1e-6，不对边权额外截断。

沿用 5%/2% 门槛。预先指定平移 ATE 为主要轴，因为本轮问题来自长期平移漂移和现有 6DoF 平移校正较弱。稳定性和增量价值判据在 protocol_lock.json。Chart A 来自 2R 哈希固定资产。验证仅在头锁后提取 RGB-D 观测特征，外部 GT 等到所有预测和求解封存后才查询。
""", encoding='utf-8')
    return lock


def energies(groups,edges,split):
    gt=pilot.allowed_gt(groups,split)
    Ti=torch.from_numpy(np.stack([gt[e['frame_i']] for e in edges]))
    Tj=torch.from_numpy(np.stack([gt[e['frame_j']] for e in edges]))
    Z=pilot.tensors(edges)
    E=se3_log(inverse(inverse(Ti)@Tj)@Z)/torch.from_numpy(SCALE)
    assert torch.isfinite(E).all()
    return E.square().sum(-1).numpy()


def head(dim,seed):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(dim,32),torch.nn.SiLU(),torch.nn.Linear(32,1)).double()


def variance(model,features):
    v=torch.nn.functional.softplus(model(features).squeeze(-1))+EPS
    assert torch.isfinite(v).all() and (v>0).all()
    return v


def nll(v,y):
    return .5*(y/v+6*v.log())


def normalize(X):
    return X.mean(0),X.std(0,unbiased=False).clamp_min(1e-8)


@torch.no_grad()
def make_features(lock,seed,edges):
    Q=np.array([[e[k] for k in lock['quality_fields']] for e in edges],float)
    assert np.isfinite(Q).all() and np.all(Q>=0)
    for k in lock['log1p_fields']:
        col=lock['quality_fields'].index(k)
        Q[:,col]=np.log1p(Q[:,col])
    quality=torch.from_numpy(Q)
    Z=pilot.tensors(edges)
    train_Z=pilot.tensors([e for e in pilot.read_json(pilot.OBS)['edges'] if e['split']=='train'])
    A=torch.as_tensor(lock['anchor_A'],dtype=torch.float64)
    result={'M1':quality}
    information={}
    for kind,method in [('B','M2'),('C','M3')]:
        model,_=pilot.teacher(lock['teacher_entries'][f'{seed}/{kind}'])
        expected=torch.diag(A.new_tensor([1.,-1.,-1.,1.]))
        expected[:3,3]=model.normalizer.center
        assert torch.equal(expected,A)
        adapter=pilot.Latent(model,train_Z)
        assert torch.equal(adapter.anchor,A)
        ea=model(A)
        H=adapter.target(Z)-ea
        if kind=='B':
            check=model(A@Z)-ea
        else:
            check=model.action(A@Z@inverse(A),ea.expand(len(Z),-1))-ea
        assert H.shape==(len(Z),16) and torch.isfinite(H).all()
        mismatch=float((H-check).abs().max())
        assert mismatch<1e-12
        result[method]=torch.cat([quality,H],dim=1)
        information[method]=dict(input_dim=25,latent_dim=16,max_formula_difference=mismatch,
                                  feature_sd=torch.std(H,dim=0,unbiased=False).tolist())
    return result,information


def fit(X,y,ids,seed,decay,total,heldout=None):
    tr=np.arange(len(X)) if heldout is None else np.flatnonzero(~heldout)
    mu,sd=normalize(X[tr])
    normalized=(X-mu)/sd
    model=head(X.shape[1],seed)
    opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=decay)
    results=[]
    for step in range(1,total+1):
        opt.zero_grad(set_to_none=True)
        l=nll(variance(model,normalized[tr]),y[tr]).mean()
        assert torch.isfinite(l)
        l.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters())
        opt.step()
        if heldout is None or step in STEPS:
            rec=dict(step=step,train_nll=float(l.detach()))
            if heldout is not None:
                with torch.no_grad():
                    losses=nll(variance(model,normalized[heldout]),y[heldout]).numpy()
                h_ids=ids[heldout]
                rec['holdout_by_trajectory']={str(t):float(losses[h_ids==t].mean()) for t in sorted(set(h_ids))}
            results.append(rec)
    return model,mu,sd,results


def train(lock):
    all_edges=pilot.read_json(pilot.OBS)['edges']
    edges=[e for e in all_edges if e['split']=='train']
    groups={}
    for frame in pilot.read_json(pilot.INDEX)['frames']:
        if frame['split']=='train':
            groups.setdefault(('train',frame['trajectory_id']),[]).append(frame)
    assert len(groups)==14
    y=torch.from_numpy(energies(groups,edges,'train'))
    traj=np.array([e['trajectory_id'] for e in edges])
    audited=pilot.read_json(OLD/'train_supervision_audit.json')
    assert abs(np.median(y.numpy())-audited['energy_summary']['median'])<1e-12
    write('training_supervision_audit.json',dict(count=len(y),trajectories=dict(Counter(traj)),
        median_energy=float(y.median()),mean_target_variance=float(y.mean()/6),
        D=SCALE.tolist(),train_GT_only=True,val_GT_read=False))
    manifest={}
    checks={}
    cv_table=[]
    for seed in SEEDS:
        f,checks[str(seed)]=make_features(lock,seed,edges)
        for method in METHODS:
            X=f[method]
            trials=[]
            for decay in DECAYS:
                grouped={step:{} for step in STEPS}
                for fold,tids in enumerate(lock['cv_folds']):
                    mask=np.isin(traj,tids)
                    assert not set(traj[mask]).intersection(traj[~mask])
                    _,_,_,logs=fit(X,y,traj,seed,decay,max(STEPS),mask)
                    for row in logs:
                        step=row['step']
                        grouped[step].update(row['holdout_by_trajectory'])
                        cv_table.append(dict(seed=seed,method=method,decay=decay,fold=fold,step=step,
                            train_nll=row['train_nll'],holdout_by_trajectory=json.dumps(row['holdout_by_trajectory'])))
                for step,values in grouped.items():
                    assert len(values)==14
                    trials.append((float(np.mean(list(values.values()))),step,decay))
            cv_nll,step,decay=min(trials)
            model,mu,sd,logs=fit(X,y,traj,seed,decay,step)
            name=f'{seed}_{method}'
            path=OUT/'checkpoints'/f'{name}.pt'
            with torch.no_grad():
                vv=variance(model,(X-mu)/sd).numpy()
            bins=np.quantile(vv,[.2,.4,.6,.8]).tolist()
            assert np.all(np.diff(bins)>0)
            torch.save(dict(state=model.state_dict(),mu=mu,sd=sd,dim=X.shape[1],seed=seed,method=method,
                            bins=bins,decay=decay,step=step,protocol_sha256=pilot.sha256(OUT/'protocol_lock.json')),path)
            manifest[name]=dict(path=str(path.relative_to(OUT)),sha256=pilot.sha256(path),
                                selected_steps=step,weight_decay=decay,cv_macro_nll=cv_nll,bins=bins,
                                parameters=sum(p.numel() for p in model.parameters()))
            table(f'training_logs/{name}.csv',logs)
            print(name,'selected',step,decay,'CV NLL',round(cv_nll,5),flush=True)
    table('training_logs/internal_cv.csv',cv_table)
    write('feature_mapping_audit.json',dict(A=lock['anchor_A'],GT_features=False,seeds=checks,
        chart='Frozen historical A, same observed Z for all groups',feature_offset='E(A) subtracted'))
    write('head_checkpoint_manifest.json',manifest)
    write('heads_lock.json',dict(checkpoint_manifest_sha256=pilot.sha256(OUT/'head_checkpoint_manifest.json'),
                                 train_constant_variance=float(y.mean()/6),external_validation_GT_read=False))


def sealed_heads():
    lock=pilot.read_json(OUT/'heads_lock.json')
    assert pilot.sha256(OUT/'head_checkpoint_manifest.json')==lock['checkpoint_manifest_sha256']
    manifest=pilot.read_json(OUT/'head_checkpoint_manifest.json')
    assert len(manifest)==9
    for entry in manifest.values():
        assert pilot.sha256(OUT/entry['path'])==entry['sha256']
    return manifest


def predict(lock):
    manifest=sealed_heads()
    edges=[e for e in pilot.read_json(pilot.OBS)['edges'] if e['split']=='val']
    assert len(edges)==111
    predictions=[]
    checks={}
    for seed in SEEDS:
        features,checks[str(seed)]=make_features(lock,seed,edges)
        for method in METHODS:
            name=f'{seed}_{method}'
            ck=torch.load(OUT/manifest[name]['path'],map_location='cpu',weights_only=True)
            assert ck['protocol_sha256']==pilot.sha256(OUT/'protocol_lock.json')
            assert (ck['seed'],ck['method'])==(seed,method)
            model=head(ck['dim'],seed)
            model.load_state_dict(ck['state'],strict=True)
            with torch.no_grad():
                values=variance(model,(features[method]-ck['mu'])/ck['sd']).numpy()
            for edge,v in zip(edges,values):
                w=float(1/v)
                assert np.isfinite(w) and w>0
                predictions.append(dict(seed=seed,method=method,edge_id=edge['edge_id'],
                    trajectory_id=edge['trajectory_id'],offset=edge['temporal_offset'],
                    predicted_variance=float(v),edge_weight=w,head_sha256=manifest[name]['sha256']))
    table('variance_predictions.csv',predictions)
    write('heldout_feature_audit.json',checks)
    write('prediction_lock.json',dict(head_lock_sha256=pilot.sha256(OUT/'heads_lock.json'),
        predictions_sha256=pilot.sha256(OUT/'variance_predictions.csv'),edge_manifest_sha256=pilot.EDGE_SHA,
        validation_GT_read=False,expected_predictions=999))


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    cmd=sys.argv[1]
    if cmd=='freeze':
        freeze()
    elif cmd=='fit':
        lock=verify_sources()
        train(lock)
        predict(lock)
    else:
        raise ValueError(cmd)


if __name__=='__main__':
    main()
