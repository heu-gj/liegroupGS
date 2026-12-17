"""Step6B interface checks. No test records or training are used."""
import csv
import importlib.util
import json
import mmap
import os
from collections import Counter, defaultdict
from pathlib import Path
import re
import subprocess
import sys
import time

import cv2
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
SIX=HERE.parents[1]
ROOT=SIX.parent
NAME=HERE.name
OUT=SIX/'outputs/MS_SE3_DeepLie'/NAME
A6=SIX/'outputs/MS_SE3_DeepLie/step6A_relative_sequence_v1'
for leaf in ('step5b2r_weighted_pose_graph_interface_v1','rgbd_se3_pose_graph_pilot_v1','step6A_relative_sequence_v1'):
    sys.path.insert(0,str(HERE.parent/leaf))
from weighted_solver import pilot
from solver_checks import unit_weight_check
from chart_audit import TrainDomain, pose_features, read_reference
from core import load_data, normalizer
import estimate_edges as matcher
from src.cameras.se3 import inverse, se3_exp, se3_log
from src.se3_deeplie_v1.representation import PoseRepresentation
from src.se3_deeplie_pretrain_v1.inference import load_representation
from matches import feature_cache, trajectory, pnp

SEEDS=pilot.SEEDS
OBS=pilot.OBS
REPAIR=SIX/'results/step5b2r_weighted_pose_graph_interface_v1'
SOURCES={}
MODEL_CHECKS={}


def track(p,digest=None):
    p=Path(p)
    h=pilot.sha256(p)
    if digest is not None:
        assert h==digest,p
    SOURCES[str(p.relative_to(ROOT))]=h
    return h


def verified_json(p):
    track(p)
    return pilot.read_json(p)


def save(path,x):
    pilot.write_json(OUT/path,x)


def table(path,rows):
    with (OUT/path).open('x',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def stat_paths():
    state={}
    for folder in (ROOT/'3dof',SIX):
        for d,dirs,files in os.walk(folder):
            dirs[:]=[q for q in dirs if q not in (NAME,'__pycache__','.git')]
            for n in files:
                if n.endswith('.pyc'):
                    continue
                p=Path(d)/n
                s=p.lstat()
                state[str(p.relative_to(ROOT))]=[s.st_size,s.st_mtime_ns,s.st_mode,s.st_ino]
    return state


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()


def allowed_index(scene,root,idx):
    # Read only frame IDs globally. Only train/val records are decoded.
    lookup={}
    allow={int(n):(split,t,pose) for split in ('train','val')
           for n,t,pose in zip(idx[scene,split]['id'],idx[scene,split]['trajectory'],idx[scene,split]['T'])}
    fields=('frame_id','split','trajectory_id','trajectory_frame','rgb','depth','rgb_sha256','depth_sha256')
    with (root/'transforms.json').open('rb') as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as m:
        header=json.loads(m[:m.find(b'  "frames": [')].rstrip().rstrip(b',')+b'}')
        for match in re.finditer(rb'^    \{\n      "frame_id": (\d+),',m,re.MULTILINE):
            n=int(match[1])
            if n not in allow:
                continue
            end=m.find(b'\n    }',match.end())
            assert end>=0
            record=json.loads(m[match.start():end+6])
            split,traj,pose=allow[n]
            assert (record['split'],record['trajectory_id'])==(split,traj)
            assert np.array_equal(np.asarray(record['T_c2w']),pose.numpy())
            lookup[n]={x:record[x] for x in fields}
    assert lookup.keys()==allow.keys()
    assert header['scene_id']==scene and 'OpenCV' in header['coordinate_convention']
    frames=list(lookup.values())
    for f in frames:
        for k in ('rgb','depth'):
            track(root/f[k],f[k+'_sha256'])
    return frames,header


def model_assets(idx):
    history=verified_json(A6/'training_summary.json')
    official=verified_json(pilot.PRE/'checkpoint_manifest.json')['entries']
    kinds={'A':'A','B':'B','C0':'C','C1':'C'}
    result={}
    for name,r in history['runs'].items():
        scene,s,method=name.split('/')
        path=A6/r['path']/'step5000.pt'
        h=track(path,r['checkpoint_hashes']['5000'])
        ck=torch.load(path,map_location='cpu',weights_only=True)
        assert (ck['scene'],ck['seed'],ck['method'],ck['step'])==(scene,int(s),method,5000)
        assert ck['protocol_sha256']==track(A6/'protocol.json')
        n=normalizer(idx[scene,'train'])
        m=PoseRepresentation(kinds[method],**n)
        m.load_state_dict(ck['model'],strict=True)
        assert torch.allclose(m.normalizer.center,n['center'].float()) and torch.allclose(m.normalizer.scale,n['scale'].float())
        result[scene,int(s),method]=m
        MODEL_CHECKS[name]=dict(checkpoint=str(path.relative_to(ROOT)),sha256=h,counts=m.parameter_counts(),
            latent_dim=m.latent_dim,center=m.normalizer.center.tolist(),scale=float(m.normalizer.scale),step=5000)
    for e in official:
        if e['kind']!='C':
            continue
        path=SIX/e['final_path']
        track(path,e['final_sha256'])
        m,ck=load_representation(path,expected_sha256=e['final_sha256'])
        assert ck['step']==5000 and ck['kind']=='C' and ck['seed']==e['seed']
        result['joint',e['seed'],'2B-C']=m
        MODEL_CHECKS[f"joint/{e['seed']}/2B-C"]=dict(checkpoint=str(path.relative_to(ROOT)),sha256=e['final_sha256'],
            counts=m.parameter_counts(),latent_dim=m.latent_dim,center=m.normalizer.center.tolist(),
            scale=float(m.normalizer.scale),step=5000)
    assert len(result)==27
    for key,m in result.items():
        assert all(torch.isfinite(p).all() for p in m.state_dict().values()),key
        m.eval().double().requires_grad_(False)
        count=m.parameter_counts()
        assert count['total']==(5833 if key[-1]=='A' else 11985)
    return result


def math_check(models,cfg):
    a=torch.tensor([.1,-.04,.08,.3,-.1,.12],dtype=torch.float64)
    b=torch.tensor([-.06,.14,.1,-.1,.25,.2],dtype=torch.float64)
    Ti=se3_exp(a)
    Z=se3_exp(b)
    Tj=Ti@Z
    g=Tj@inverse(Ti)
    errors={}
    for key,model in models.items():
        v=model(Ti)
        r1,r2=model.motion_matrix(g),model.motion_matrix(Ti)
        e=[float((model.motion_matrix(g@Ti)-r1@r2).abs().max()),
           float((model.action(g,model.action(Ti,v))-model.action(g@Ti,v)).abs().max()),
           float((model.action(g,v)-r1@v).abs().max())]
        if key[-1]=='A':
            e.append(float((model.action(g,v)-model(Tj)).abs().max()))
        errors['/'.join(map(str,key))]=max(e)
    rng=np.random.default_rng(14)
    pj=rng.uniform([-.45,-.35,1.5],[.45,.35,3.5],size=(48,3))
    pi=pj@Z[:3,:3].numpy().T+Z[:3,3].numpy()
    pix=pi@cfg['K'].T
    xy=pix[:,:2]/pix[:,2:3]-.5
    result,_,pred=pnp(xy,pj,np.ones(len(pj),bool),cfg)
    assert result['accepted']
    convention=float(np.max(np.abs(pred-Z.numpy())))
    assert convention<1e-7 and max(errors.values())<1e-9
    # G0 geometry-term sanity: under consistent observations, transformed points,
    # reprojection and forward-depth agree. This does not claim G0 solver parity.
    Xi=pj@Tj[:3,:3].numpy().T+Tj[:3,3].numpy()
    Xj=pi@Ti[:3,:3].numpy().T+Ti[:3,3].numpy()
    error=float(np.max(np.abs(Xi-Xj)))
    assert error<1e-10
    return dict(pnp_j_to_i_pose_max_abs=convention,left_action_max_abs=max(errors.values()),
                checkpoint_errors=errors,synthetic_3d_geometry_max_abs=error,
                exact_direction='Z maps j into i, left motion g=(Ti Z) inv(Ti)')


def g2_checks(models,idx):
    path=HERE.parent/'step5b1a_latent_geometry_audit_v1/audit.py'
    track(path)
    spec=importlib.util.spec_from_file_location('previous_latent_audit',path)
    previous=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    rows={}
    for scene in ('office_0','office_1'):
        # Fit exclusively on train, then measure train-side held-trajectory diagnostics.
        T=idx[scene,'train']['T']
        tags=idx[scene,'train']['trajectory']
        keep=tags!=sorted(set(tags))[0]
        axes=torch.eye(6,dtype=T.dtype)*1e-6
        for seed in SEEDS:
            m=models[scene,seed,'B']
            J=((m(T[:,None]@se3_exp(axes))-m(T[:,None]@se3_exp(-axes)))/(2e-6)).transpose(-1,-2)
            z=m(T).numpy()
            _,held=previous.fit_right(z,J.numpy(),keep)
            # Fit final operators on all train after the diagnostic, with no val/test or parameter updates.
            Q=z.T@z/len(z)
            lam=previous.RULE['fit_ridge_relative']*np.trace(Q)/len(Q)
            A=np.stack([np.linalg.solve(Q+lam*np.eye(16),z.T@J[:,:,k].numpy()/len(z)).T for k in range(6)])
            assert np.isfinite(A).all()
            rows[f'{scene}/{seed}']=dict(locked_all_train=previous.generators(A,-1),
                inner_train_relative=held['train']['relative'],holdout_train_trajectory_relative=held['val']['relative'],
                ridge_lambda=lam,heldout_train_trajectory=sorted(set(tags))[0],
                semantics='right local derivative, exp(sum Log(Z)_k A_k), anti-homomorphic sign')
    return rows


def chart_checks(models,idx,all_graphs,groups,anchor):
    ref,med=read_reference()
    scale=np.deg2rad(med)
    output={}
    for scene in ('office_0','office_1'):
        blocks=defaultdict(list)
        for (s,split,tid),obs in all_graphs.items():
            if s!=scene:
                continue
            # Check A-only deployment plus the full-match chain as a diagnostic.
            for source in ('A','full'):
                edges=obs[source]
                if not edges:
                    continue
                by=pilot.step5a.chain(groups[s,split,tid],edges)
                for e in edges:
                    z=torch.tensor(e['T_ij_obs'],dtype=torch.float64)
                    blocks[source,'AZ',split,tid].append(anchor@z)
                    i,j=e['frame_i'],e['frame_j']
                    if i in by and j in by:
                        Ui=anchor@torch.from_numpy(by[i])
                        Uj=anchor@torch.from_numpy(by[j])
                        blocks[source,'source',split,tid].append(Ui)
                        blocks[source,'initial_target',split,tid].append(Uj)
                        blocks[source,'observed_target',split,tid].append(Ui@z)
        for method,seeds in [('B',SEEDS),('C0',SEEDS),('C1',SEEDS),('2B-C',SEEDS)]:
            for seed in seeds:
                m=models[scene if method!='2B-C' else 'joint',seed,method]
                r=ref[scene]
                if method!='2B-C':
                    r=dict(r,synthetic=r['synthetic'][:0],synthetic_groups=r['synthetic_groups'][:0])
                domain=TrainDomain(r,m.normalizer,scale)
                per={}
                train=defaultdict(list)
                passed=True
                val_groups=set()
                for (source,stage,split,tid),mat in sorted(blocks.items()):
                    T=torch.stack(mat)
                    z=m(T)
                    assert torch.isfinite(z).all()
                    summary=domain.diagnose(T,np.repeat(tid,len(T)),split=='train')
                    stress={}
                    if stage in ('source','initial_target','observed_target'):
                        for label,a in [('moderate',1),('high',2)]:
                            axes=torch.diag(torch.tensor(pilot.SCALE,dtype=T.dtype))*a
                            shifted=(T[:,None]@se3_exp(torch.cat([axes,-axes]))).reshape(-1,4,4)
                            _,_,F=pose_features(shifted,m.normalizer,scale)
                            nn,_,_=domain.nearest(F,tid if split=='train' else None)
                            stress[label]=float((nn<=domain.support_threshold).mean())
                    rec=dict(count=len(T),support=summary['support_fraction'],mmd=summary['mmd_to_train_real'],
                        p95_joint_nn=summary['joint_nn_distance']['quantiles']['0.95'],
                        latent_rms=float(z.norm(dim=-1).square().mean().sqrt()),stress_support=stress)
                    per[f'{source}/{split}/{tid}/{stage}']=rec
                    if source=='A' and stage!='AZ' and split=='val':
                        val_groups.add((tid,stage))
                        passed=passed and len(T)>=10 and summary['support_pass'] and summary['joint_distribution_pass']
                    if source=='A' and stage!='AZ' and split=='train':
                        train[stage].append((tid,T))
                for stage,mats in train.items():
                    N=torch.cat([v for _,v in mats])
                    tags=np.concatenate([np.repeat(t,len(v)) for t,v in mats])
                    d=domain.diagnose(N,tags,True)
                    per[f'A/train/pooled/{stage}']=dict(count=len(N),support=d['support_fraction'],mmd=d['mmd_to_train_real'])
                    passed=passed and len(N)>=10 and d['support_pass'] and d['joint_distribution_pass']
                passed=bool(passed and len(val_groups)==9 and len(train)==3)
                output[f'{scene}/{seed}/{method}']=dict(passed=passed,calibration=domain.calibration,rows=per)
    return output


def plot_audit(infos,domain,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    path=OUT/'figures'
    path.mkdir()
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for a,s in zip(axes,('office_0','office_1')):
        sel=[d for d in infos if d['scene']==s and d['split']=='val']
        x=np.arange(len(sel))
        for i,key in enumerate(('full','A')):
            a.bar(x+(i-.5)*.36,[len(d[key]['chain_nodes']) for d in sel],.36,label=key)
        a.axhline(14,color='k',ls=':',label='Coverage threshold')
        a.set(xticks=x,xticklabels=[d['trajectory'] for d in sel],ylabel='Frames in anchor chain',title=s,ylim=(0,16))
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path/'validation_graph_coverage.png',dpi=165)
    plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
    for a,s in zip(axes,('office_0','office_1')):
        for i,m in enumerate(('B','C0','C1','2B-C')):
            values=[]
            for seed in SEEDS:
                report=domain[f'{s}/{seed}/{m}']['rows']
                values.append(min((v['support'] for k,v in report.items()
                                   if k.startswith('A/val/') and not k.endswith('/AZ')),default=0.))
            a.scatter(i+np.linspace(-.1,.1,3),values,s=36,label=m)
        a.axhline(.90,color='k',ls=':',label='Support threshold')
        a.set(xticks=range(4),xticklabels=('B','C0','C1','2B-C'),ylim=(-.03,1.04),
              title=s,ylabel='Worst observed validation endpoint support fraction')
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path/'preflight_chart_support.png',dpi=165)
    plt.close(fig)


def report(decision,preflight,parity,domain,infos):
    delta=max(q['max_pose_abs_difference'] for q in parity['rows'])
    lines=['# Step6B 前置审计与决策','',
           f"**决策 {decision['code']}。在预检结束，正式几何假设未检验。**",'',
           f"历史 G1 的单位权重回放在 office_0 三条验证轨迹复现，位姿最大绝对差 {delta:.2e}。这一回放使用旧边及其冻结初值，验证 GT 只用于历史指标对账。新的独立 A/B 边与这三次回放无依赖关系。",
           f"27 个预训练 checkpoint 的哈希、独立加载及前向数学检查通过。最大左作用组合误差 {preflight['math']['left_action_max_abs']:.2e}。PnP 方向合成核对误差 {preflight['math']['pnp_j_to_i_pose_max_abs']:.2e}。新 A/B 以检测画面和整数像素为单位，连同所有待匹配边组成的观测连通分量一起划分。跨 A/B 的特征分量为零。不同图像中发生但未检测到的物理点重复不在可核实范围。",
           '', '|场景|划分|全量 PnP 接受|A-only 接受|全量链帧数|A-only 链帧数|B 有对应点的 A 边|',
           '|---|---|---:|---:|---:|---:|---:|']
    for scene in ('office_0','office_1'):
        for split in ('train','val'):
            c=[x for x in infos if x['scene']==scene and x['split']==split]
            counts=[sum(x[k]['edges'] for x in c) for k in ('full','A')]
            chain=[sum(len(x[k]['chain_nodes']) for x in c) for k in ('full','A')]
            n=sum(x['A']['B_supported_accepted_edges'] for x in c)
            lines.append(f'|{scene}|{split}|{counts[0]}|{counts[1]}|{chain[0]}/{15*len(c)}|{chain[1]}/{15*len(c)}|{n}|')
    lines+=['', '预注册要求每条验证轨迹至少保留 14/15 帧，并有独立 B 对应观测。各轨迹覆盖详见匹配清单。轨迹间没有人为连接，断链未被 GT 修补。',
            '', '|场景|模型|通过的种子|最差验证端点支持率（已有链可评分处）|',
            '|---|---|---:|---:|']
    for scene in ('office_0','office_1'):
        for m in ('B','C0','C1','2B-C'):
            rec=[domain[f'{scene}/{k}/{m}'] for k in SEEDS]
            support=[q['support'] for r in rec for name,q in r['rows'].items()
                     if name.startswith('A/val/') and not name.endswith('/AZ')]
            shown=f'{min(support):.1%}' if support else '无可审计端点'
            lines.append(f"|{scene}|{m}|{sum(r['passed'] for r in rec)}/3|{shown}|")
    lines+=['', '对实际初值与观测传送端点，采用固定 Chart A 与历史训练分布。2B-C 的近邻参考沿用其真实与合成训练支持；Step6A 冻结模型只接受其真实训练范围作参考。即使 AZ 单独存在近邻，也不能确保沿 Chain 起点变化后的编码输入合格。',
            '', '阻断条件为 '+ '；'.join(decision['blockers'])+'。',
            '', 'C1 与 G1、普通 MLP、C0、历史 2B-C 的三维独立点对照，以及噪声下的收益、三视图闭合、ATE 与三维几何是否分离，均未进入验证。当前证据不能支持或否定 Deep Lie 的实际几何收益，也不支持进入 Step6C。',
            'G0 的相机变换与一致三维点方程通过合成检查。G0/G1 多项几何求解、100 步 smoke 和正式对照因前置门槛停止。保存 CSV 的未运行状态，图表仅反映实测预检资产。']
    (OUT/'diagnosis.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    start=time.perf_counter()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    cv2.setNumThreads(2)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    protocol=verified_json(OUT/'protocol.json')
    # The source protocol is part of this phase and excluded from historical hashes.
    SOURCES.pop(str((OUT/'protocol.json').relative_to(ROOT)))
    assert pilot.sha256(SIX/'configs'/NAME/'protocol.json')==(OUT/'protocol.sha256').read_text().strip()==pilot.sha256(OUT/'protocol.json')
    before=stat_paths()
    head=git('rev-parse','HEAD')
    assert head==protocol['historical_commit'] and git('branch','--show-current')=='main'
    assert git('ls-remote','origin','refs/heads/main').split()[0]==head
    status=git('status','--porcelain')
    historical=verified_json(A6/'history_hashes.json')
    for path,digest in historical.items():
        if 'final_test_geometric_probes' not in path:
            track(ROOT/path,digest)
    for path in (A6/'decision.json',A6/'preflight_audit.json',A6/'delivery_verification.json',
                 pilot.PRE/'frozen_data.pt',pilot.PRE/'protocol_freeze.json',pilot.PRE/'data_sampling_manifest.json',
                 pilot.INDEX, Path(pilot.__file__),Path(matcher.__file__)):
        track(path)
    track(OBS,pilot.EDGE_SHA)
    track(SIX/'results/rgbd_se3_pose_graph_pilot_v1/observations/rgbd_edge_manifest.json',pilot.EDGE_SHA)
    for name in ('jacobian_observability.csv','graph_connectivity.csv','pose_graph_trajectory_metrics.csv','observations/trajectory_results.npz'):
        track(pilot.STEP5A/name)
    for name in ('diagnosis.md','decision.json','chart_distribution_audit.json'):
        track(REPAIR/name)
    _,idx,meta=load_data()
    models=model_assets(idx)
    anchor=torch.tensor(verified_json(REPAIR/'chart_distribution_audit.json')['chart_anchor'],dtype=torch.float64)
    old_cfg=verified_json(pilot.STEP5A/'protocol_lock.json')
    indices={}; groups={}
    for scene in ('office_0','office_1'):
        dataset=SIX/Path(meta['sources'][scene]['path']).parent
        frames,head_meta=allowed_index(scene,dataset,idx)
        indices[scene]=(dataset,frames,head_meta)
        for f in frames:
            groups.setdefault((scene,f['split'],f['trajectory_id']),[]).append(f)
    # 34 disjoint train/val trajectories and the complete allowed RGB-D assets.
    assert len(groups)==34 and all(len(g)==15 for g in groups.values())
    cfgs={scene:dict(old_cfg,K=np.array(h['K']),height=h['height'],width=h['width'])
          for scene,(_,_,h) in indices.items()}
    maths=math_check(models,cfgs['office_0'])
    parity=unit_weight_check(*pilot.inputs())
    save('historical_G1_reproduction.json',parity)
    if not parity['passed']:
        raise RuntimeError('Historical G1 parity failed')
    print('Frozen checkpoints, PnP direction and historical G1 parity passed',flush=True)
    rows=[]; infos=[]; graphs={}
    cache=OUT/'match_arrays'
    cache.mkdir()
    for scene,(dataset,frames,_) in indices.items():
        cfg=cfgs[scene]
        features=feature_cache(frames,dataset,cfg,matcher)
        for key,fs in sorted(groups.items()):
            if key[0]!=scene:
                continue
            fs=sorted(fs,key=lambda f:f['trajectory_frame'])
            groups[key]=fs
            r,g,info,arrays=trajectory(*key,fs,features,cfg,protocol['match_split'],matcher,pilot.step5a)
            rows.extend(r)
            graphs[key]=g
            info['local_match_array_path']=f'match_arrays/{scene}_{key[1]}_{key[2]}.npz'
            data=OUT/info['local_match_array_path']
            np.savez_compressed(data,**arrays)
            info['local_match_array_sha256']=pilot.sha256(data)
            infos.append(info)
        print(scene,'matched',flush=True)
    table('rgbd_edge_audit.csv',rows)
    save('match_split_manifest.json',dict(split_policy=protocol['match_split'],tracks=infos,passed=True,
         same_component_in_A_and_B=0,ground_truth_used=False,independence_scope='observed tracked ORB keypoint and rounded pixel identities'))
    save('pnp_edges_train_val.json',[dict(scene=s,split=k,trajectory=t,**obs) for (s,k,t),obs in graphs.items()])
    domain=chart_checks(models,idx,graphs,groups,anchor)
    save('input_distribution_audit.json',dict(chart_A=anchor.tolist(),entries=domain,ground_truth_in_candidates=False,
        optimized_iterates_measured=False,stress='hypothetical fixed local probe coverage only'))
    gen=g2_checks(models,idx)
    save('G2_generator_audit.json',gen)
    val_infos=[r for r in infos if r['split']=='val']
    graph_fails=[f"{r['scene']}/{r['trajectory']}" for r in val_infos if len(r['A']['chain_nodes'])<14 or r['A']['B_supported_accepted_edges']==0]
    model_fails=[k for k,v in domain.items() if not v['passed'] and not k.endswith('/2B-C')]
    excluded=[k for k,v in domain.items() if not v['passed'] and k.endswith('/2B-C')]
    blockers=[]
    if graph_fails:
        blockers.append('A-only 验证轨迹覆盖未达门槛：'+', '.join(graph_fails))
    if model_fails:
        blockers.append(f'G2/G3/G4 中 {len(model_fails)} 个场景–种子模型未通过冻结输入范围检查')
    assert blockers, 'Stage A passed. A separate Stage B runner is required.'
    decision=dict(code='D',stage='preflight',blockers=blockers,graph_failures=graph_fails,model_failures=model_fails,
        excluded_G5=excluded,smoke_started=False,formal_started=False,step6c_started=False)
    save('decision.json',decision)
    counts=Counter((r['scene'],r['split'],r['full_accepted']) for r in rows)
    preflight=dict(passed=False,head=head,initial_git_status=status,math=maths,checkpoints=MODEL_CHECKS,
        rgbd_frame_counts={s:dict(Counter(f['split'] for f in fs)) for s,(_,fs,_) in indices.items()},
        historical_step5a_edge_audit=dict(candidates=663,accepted=619,sha256=pilot.EDGE_SHA,
         full_replay_counts=[dict(scene=s,split=k,accepted=p,count=n) for (s,k,p),n in sorted(counts.items())],
         historical_edges='read only, held out from the new independent experimental graph'),
        split_independence_passed=True,G0_geometry_equations='synthetic check only, solver gated',
        G1_old_pose_graph_parity_pass=parity['passed'],G2_train_only_generator_fit=True)
    save('preflight_audit.json',preflight)
    status_rows=[dict(scene=s,seed=k,method=m,status='not_run_preflight_blocked')
                 for s in indices for k in SEEDS for m in ('G0','G1','G2','G3','G4','G5')]
    for path in ('main_comparison.csv','per_scene_seed_metrics.csv','cross_view_geometry_metrics.csv',
                 'robustness_comparison.csv','loop_closure_metrics.csv'):
        table(path,status_rows)
    save('training_or_optimization_summary.json',dict(model_updates=0,smoke_updates=0,formal_solves=0,
        legacy_p0_regression_solves=3,g2_train_generator_fits=6,test_records_decoded=0))
    plot_audit(infos,domain,rows)
    report(decision,preflight,parity,domain,infos)
    after=stat_paths()
    assert before==after, sorted(k for k in before.keys()|after.keys() if before.get(k)!=after.get(k))[:20]
    changed=[k for k,h in SOURCES.items() if pilot.sha256(ROOT/k)!=h]
    assert not changed,changed
    save('source_hashes.json',SOURCES)
    save('delivery_verification.json',dict(passed=True,scientific_preflight_passed=False,history_sha256=len(SOURCES),
          historical_metadata_paths=len(before),changed_history=changed,test_files_opened=0,test_pose_records_decoded=0,
          cpu_threads=2,gpu=False,elapsed=time.perf_counter()-start,
          local_artifacts={str(p.relative_to(OUT)):pilot.sha256(p) for p in OUT.rglob('*') if p.is_file()}))
    print(decision,flush=True)


if __name__=='__main__':
    main()
