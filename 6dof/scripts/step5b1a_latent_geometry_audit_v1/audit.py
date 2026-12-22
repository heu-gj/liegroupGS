"""Read-only geometry audit. Run prepare then run, with CUDA hidden."""
import csv
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'step5b_deep_lie_pose_graph_v1'))
import pilot
from pilot import SIX, SEEDS, EDGE_SHA, STEP5A, OBS, allowed_gt, inputs, teacher, sha256, se3_exp, se3_log, inverse
from src.cameras.se3 import hat

NAME='step5b1a_latent_geometry_audit_v1'
ROOT=SIX.parent
OUT=SIX/'outputs'/NAME
ARCHIVE=SIX/'results'/NAME
FIG=SIX/'figures'/NAME
SOURCE=SIX/'results/step5b_deep_lie_pose_graph_v1'
OLD_OUT=SIX/'outputs/step5b_deep_lie_pose_graph_v1'
AXES=['rho_x','rho_y','rho_z','phi_x','phi_y','phi_z']
FD=(1e-3,1e-4,1e-5)
RULE=dict(whitening_ridge_relative=1e-4,whitening_sensitivity=[1e-5,1e-3],fit_ridge_relative=1e-4,
          fd_relative_max=1e-5,rank_relative_threshold=1e-7,group_max=1e-8,
          distinct_relative_floor=.05,numerical_margin=10,contrast_train_val_cos_min=.8,
          p1_cross_seed_dispersion_relative_max=.10,minimum_orbit_advantage=.10,orbit_relative_cap=.35)
TENSOR=torch.from_numpy


def write(name,obj):
    pilot.write_json(OUT/name,obj)


def table(name,rows):
    assert rows,name
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (OUT/name).open('x',newline='') as f:
        w=csv.DictWriter(f,fields,lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()


def protected_metadata():
    """Stat all historical project files, including files forbidden to open."""
    result={}
    for top in (ROOT/'3dof',SIX):
        for directory,dirs,files in os.walk(top):
            dirs[:]=[d for d in dirs if d!=NAME and d not in ('__pycache__','.git')]
            for file in files:
                if file.endswith('.pyc'):
                    continue
                p=Path(directory)/file
                st=p.lstat()
                result[str(p.relative_to(ROOT))]=[st.st_size,st.st_mtime_ns,st.st_mode,st.st_ino]
    return result


def historic_hashes(groups,cfg):
    paths=set()
    for d in (STEP5A,OLD_OUT,SOURCE,SIX/'results/rgbd_se3_pose_graph_pilot_v1'):
        paths.update(p for p in d.rglob('*') if p.is_file())
    # Historical neural checkpoint binaries (exclude frozen datasets and test artifacts).
    for d in (SIX/'outputs/se3_deeplie_pretrain_v1',SIX/'outputs/MS_SE3_DeepLie'):
        paths.update(p for p in d.rglob('*.pt') if any(k in p.name.lower() for k in ('best','final','step','checkpoint')))
    paths.update(SIX/v['best_path'] for v in cfg['teacher_entries'].values())
    for members in groups.values():
        for f in members:
            for kind in ('rgb','depth'):
                paths.add(pilot.step5a.DATA/f[kind])
    for path in ('src/cameras/se3.py','src/se3_deeplie_v1/representation.py','src/se3_deeplie_v1/losses.py',
                 'src/se3_deeplie_pretrain_v1/inference.py','scripts/step5b_deep_lie_pose_graph_v1/pilot.py',
                 'data/manifests/replica_office0_6dof_v2.json'):
        paths.add(SIX/path)
    return {str(p.relative_to(ROOT)):sha256(p) for p in sorted(paths)}


def make_probes():
    probes=[]
    for size,factor in [('small',.25),('nominal',1.),('large',2.)]:
        def append(name,family,first,second=None):
            probes.append(dict(id=f'{size}/{name}',size=size,family=family,first=(factor*first).tolist(),
                               second=None if second is None else (factor*second).tolist()))
        for k,n in enumerate(AXES):
            for sign in (1,-1):
                append(n+('+' if sign>0 else '-'),'single_translation' if k<3 else 'single_rotation',sign*np.eye(6)[k])
        for sign in (1,-1):
            key='+' if sign>0 else '-'
            axes=np.eye(6)
            append('translate_rotate'+key,'translation_rotation',sign*(axes[0]+axes[4]))
            append('two_rotation'+key,'two_rotation_axes',sign*(axes[3]+axes[4]))
            append('three_rotation'+key,'three_rotation_axes',sign*(axes[3]-.5*axes[4]+axes[5]))
            append('all'+key,'translation_three_rotation',sign*np.array([1,-.5,.7,1,-.5,1.]))
            append('ordered'+key,'sequential',sign*(axes[0]+axes[3]),sign*(axes[2]+axes[4]))
    return probes


def load_poses(groups,split):
    poses=allowed_gt(groups,split)
    records=[dict(frame_id=f['frame_id'],trajectory=t,trajectory_frame=f['trajectory_frame'])
             for (s,t),group in sorted(groups.items()) if s==split for f in sorted(group,key=lambda f:f['trajectory_frame'])]
    return records,np.stack([poses[m['frame_id']] for m in records])


def thash(x):
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def prepare():
    assert not OUT.exists() and not ARCHIVE.exists() and not FIG.exists()
    state=dict(head=git('rev-parse','HEAD'),branch=git('branch','--show-current'),worktree=git('status','--porcelain=v1'),
               remote_main=git('ls-remote','origin','refs/heads/main').split()[0])
    assert state['head']==state['remote_main'] and state['branch']=='main'
    OUT.mkdir()
    try:
        metadata=protected_metadata()
        groups,_=inputs()
        cfg=pilot.read_json(SOURCE/'training_config.json')
        ck=pilot.read_json(SOURCE/'checkpoint_manifest.json')
        assert sha256(SOURCE/'protocol_lock.json')==(SOURCE/'protocol_lock.sha256').read_text().strip()
        models={}
        failures=[]
        for seed,method,kind in itertools.product(SEEDS,('P1','P2'),('B','C')):
            if (method,kind) not in [('P1','C'),('P2','B')]:
                continue
            name=f'{seed}_{method}'
            entry=cfg['teacher_entries'][f'{seed}/{kind}']
            try:
                assert ck[name]['teacher_sha']==entry['best_sha256']
                assert sha256(OLD_OUT/'checkpoints'/f'{name}.json')==ck[name]['sha256']
                model,payload=teacher(entry)
                assert model.latent_dim==16 and not any(p.requires_grad for p in model.parameters())
                assert all(torch.isfinite(v).all() for v in model.state_dict().values())
                models[name]=dict(path=entry['best_path'],sha256=entry['best_sha256'],step=payload['step'],
                    schedule=payload['schedule_sha256'],initializer=payload['initialization_digest'],
                    train_data=payload['data_sha256'],normalizer_center=model.normalizer.center.tolist(),
                    normalizer_scale=float(model.normalizer.scale),parameters=model.parameter_counts())
            except Exception as error:
                failures.append(dict(key=name,path=entry['best_path'],error=repr(error)))
        if failures:
            write('asset_failures.json',failures)
            raise RuntimeError('Recorded asset failures')
        for seed in SEEDS:
            for key in ('schedule','initializer','train_data','normalizer_center','normalizer_scale','parameters'):
                assert models[f'{seed}_P1'][key]==models[f'{seed}_P2'][key],key
        hashes=historic_hashes(groups,cfg)
        for fs in groups.values():
            for f in fs:
                for key in ('rgb','depth'):
                    assert hashes[str((pilot.step5a.DATA/f[key]).relative_to(ROOT))]==f[key+'_sha256']
        write('protection_before.json',dict(git=state,metadata=metadata,sha256=hashes))
        train,T=load_poses(groups,'train')
        # Only train motion observations are used to determine units.
        es=[e for e in pilot.read_json(OBS)['edges'] if e['split']=='train']
        Z=np.array([e['T_ij_obs'] for e in es])
        d=np.median(np.linalg.norm(Z[:,:3,3],axis=1))/np.sqrt(3)
        a=np.median(np.linalg.norm(se3_log(TENSOR(Z)).numpy()[:,3:],axis=1))/np.sqrt(3)
        assert d>0 and a>0 and len(es)==508
        scales=[d]*3+[a]*3
        val=[dict(frame_id=f['frame_id'],trajectory=t,trajectory_frame=f['trajectory_frame'])
             for (s,t),group in sorted(groups.items()) if s=='val' for f in sorted(group,key=lambda f:f['trajectory_frame'])]
        write('probe_manifest.json',dict(frames={'train':train,'val':val},train_pose_array_sha256=thash(T),
            motion_scales_m_rad=scales,step5b_nominal_scales=pilot.SCALE.tolist(),
            scale_rule='median train observed physical translation or rotation norm / sqrt(3), replicated on each block',
            train_edge_count=len(es), perturbations=make_probes(),fd_multipliers=FD, axes=AXES))
        write('protocol_lock.json',dict(rules=RULE,manifest_sha256=sha256(OUT/'probe_manifest.json'),
            edge_sha256=EDGE_SHA,git=state,teacher_assets=models,source_sha256=sha256(Path(__file__)),
            commands=['CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 /data1/users/zhangqun/conda-envs/py310/bin/python 6dof/scripts/'+NAME+'/audit.py '+mode for mode in ('prepare','run')],
            decision=dict(C='Numerics, separated metrics for every paired seed/val trajectory beyond 5% and 10x FD noise; all train-to-val paired contrast cosines >=0.8; P1 val cross-seed mean-metric distances <=0.10; all validation seed/trajectory/size bins normalized whitened orbit error <=0.35 and >=10% lower than P2 fitted orbit error',
                          B='All paired train and val contrasts resolved, but at least one C stability or orbit gate fails',
                          A='No val trajectory/seed contrast resolved and no consistent orbit advantage',
                          D='Asset/numerical failure or inconclusive intermediate pattern')))
        (OUT/'protocol_lock.sha256').write_text(sha256(OUT/'protocol_lock.json')+'\n')
        (OUT/'preflight_report.md').write_text(f"""# Step5B-1A 预检通过

核对三个配对种子的六个 2B teacher 与九个 Step5B 位姿状态 SHA-256。原始冻结边 SHA-256 为 {EDGE_SHA}。210 张训练姿态和 45 张验证姿态使用 Step5B 轨迹清单。各组分别覆盖所有帧。预检仅解析训练位姿，核对 510 个 train/val RGB 与深度文件的哈希。诊断阶段只读取数值姿态。节选清单按 frame ID 解析，测试相机记录不解码。

对 {len(hashes)} 个指定历史文件保存内容 SHA-256，对 {len(metadata)} 个历史路径保存文件元数据。共享位姿清单中测试部分不执行字节哈希，其全文件元数据与 train/val 允许记录单独核验。开始时本地和远端 main 均为 {state['head']}。

共同切空间尺度为 {d:.6f} m 和 {a:.6f} rad，按冻结训练边位移和旋转幅度的中位数除以 √3。用同一尺度定义有限差分及大小运动，沿用 Step5B 各向同性块尺度。阈值和探针在计算验证指标前锁定。
""")
        (OUT/'implementation_audit.md').write_text("""# 接口审计

P1 对应 2B C，P2 对应 2B B。两者均为 12→64→64→16 SiLU，11985 个参数，输入为归一化三维平移和完整旋转矩阵。同 seed 的数据、初始化和批次顺序哈希相同。训练用两个 Replica 场景的训练数值位姿与合成运动。历史 C 单独带等变性监督，B 的模型类虽然保留公共矩阵接口，历史 B 损失没有使用该项，本轮 P2 推理也不调用它。

所有探针使用 OpenCV T_c2w，右乘局部更新，twist 顺序 rho、phi。C 的公开算子是左作用，故对右扰动 h 应用 M(T h T⁻¹)。先后两次局部运动使用真实中间位姿作共轭，只把预测编码传递到下一次作用。各生成元的 Lie 括号使用项目 hat 和 [rho,phi] 坐标。C 的左生成元满足同号括号。B 从右乘变化拟合的常系数算子使用反号括号，且连续作用按逆序组合。拟合使用训练端点的未中心化编码和固定 ridge 参数。

P0 以 Log(T⁻¹ T′) 为局部物理读出。其单位尺度来自公共 D，固定无量纲度量为 I/6。它是本轮选定的解析参照。白化只用于 P1/P2，使用各自训练协方差和冻结相对 ridge。J 与 G 只依赖编码器，移除推理期 M 不会改变它们。训练附加等变项对 G 的影响需结合已匹配的训练协议理解，P1/P2 的单个局部度量差异不能独立归因给运行时算子。C 额外比较原有右运动矩阵，仅作同编码器诊断。
""")
        print('PREFLIGHT',len(hashes),'SHA256',len(metadata),'metadata',flush=True)
    except Exception as error:
        (OUT/'preflight_report.md').write_text(f'# 预检失败\n\n{error!r}\n')
        write('decision.json',dict(decision='D',reason=repr(error)))
        raise


def whitening(z, relative):
    covariance=np.cov(z,rowvar=False,ddof=1)
    e,V=np.linalg.eigh(covariance)
    ridge=relative*e.mean()
    assert ridge>0 and e.min()+ridge>0
    W=(V*(1/np.sqrt(e+ridge)))@V.T
    return W,dict(eigenvalues=e.tolist(),lambda_absolute=ridge,min_eigenvalue=e.min(),
                  condition_regularized=(e.max()+ridge)/(e.min()+ridge),matrix=W.tolist())


def jacobians(model,T,d):
    def encode(v):
        moved=T[:,None]@se3_exp(v)
        return model(moved) if model is not None else se3_log(inverse(T[:,None])@moved)
    js=[]
    for eps in FD:
        steps=torch.diag(d*eps)
        j=(encode(steps)-encode(-steps))/(2*eps*d[None,:,None])
        js.append(j.transpose(-1,-2).numpy())
    return js


def metric(J,W,d):
    j=(W@J)*d
    gram=j.transpose(0,2,1)@j
    return gram/gram.trace(axis1=1,axis2=2)[:,None,None]


def coupling(g):
    diag=np.sqrt(np.diag(g))
    unit=g/diag[:,None]/diag[None,:]
    return unit[:3,3:],np.linalg.norm(unit[:3,:3]-np.eye(3)),np.linalg.norm(unit[3:,3:]-np.eye(3))


def describe_matrix(g):
    eig,V=np.linalg.eigh(g)
    tr,t,r=coupling(g)
    return dict(eigenvalues=eig.tolist(),metric_condition=eig[-1]/eig[0],cross_fro=np.linalg.norm(tr),
                within_translation_fro=t,within_rotation_fro=r,translation_trace=np.trace(g[:3,:3]),
                top2_projector=(V[:,-2:]@V[:,-2:].T).tolist())


def relative_distance(a,b):
    return np.linalg.norm(a-b)/max((np.linalg.norm(a)+np.linalg.norm(b))/2,1e-20)


def cosine(a,b):
    denom=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.sum(a*b)/denom) if denom>1e-15 else None


def bracket_coeffs():
    v=torch.eye(6,dtype=torch.float64)
    return {(i,j):torch.cat((torch.linalg.cross(v[i,3:],v[j,:3])-torch.linalg.cross(v[j,3:],v[i,:3]),
                             torch.linalg.cross(v[i,3:],v[j,3:]))).numpy() for i,j in itertools.combinations(range(6),2)}


def generators(mats,sign):
    magnitudes=[]
    for (i,j),coefficient in bracket_coeffs().items():
        p=mats[i]@mats[j]
        q=mats[j]@mats[i]
        target=sign*np.einsum('i,ijk->jk',coefficient,mats)
        err=np.linalg.norm(p-q-target)
        magnitudes.append(dict(i=AXES[i],j=AXES[j],absolute=err,
                               relative=err/max(np.linalg.norm(p)+np.linalg.norm(q)+np.linalg.norm(target),1e-20)))
    singular=np.linalg.svd(mats.reshape(6,-1),compute_uv=False)
    indiv=[np.linalg.svd(a,compute_uv=False) for a in mats]
    return dict(brackets=magnitudes,stack_singular=singular.tolist(),stack_condition=singular[0]/singular[-1],
                individual_nonzero_condition=[s[0]/s[s>s[0]*1e-10][-1] for s in indiv],
                individual_rank=[int(sum(s>s[0]*1e-10)) for s in indiv], matrices=mats.tolist())


def fit_right(z,J,train):
    Z=z[train]
    gram=Z.T@Z/len(Z)
    lam=RULE['fit_ridge_relative']*np.trace(gram)/len(gram)
    design=gram+lam*np.eye(len(gram))
    A=np.stack([np.linalg.solve(design,Z.T@J[train,:,k]/len(Z)).T for k in range(6)])
    pred=np.einsum('kij,nj->nik',A,z)
    def stats(mask):
        per=np.linalg.norm((pred-J)[mask],axis=(0,1))/np.linalg.norm(J[mask],axis=(0,1))
        return dict(per_axis_relative=per.tolist(),relative=np.linalg.norm((pred-J)[mask])/np.linalg.norm(J[mask]))
    return A,dict(lambda_absolute=lam,normal_matrix_condition=np.linalg.cond(design),
                  train=stats(train),val=stats(~train),**generators(A,-1))


def rms_ratio(err,motion,W):
    return np.linalg.norm(err@W.T)/max(np.linalg.norm(motion@W.T),1e-20)


def orbit(model,T,d,probes,A,W,metadata,seed,method):
    z=model(T)
    rows=[]
    for probe in probes:
        u=d*TENSOR(np.array(probe['first']))
        h1=se3_exp(u)
        T1=T@h1
        if probe['second'] is None:
            h=h1
            target_pose=T1
            second=None
        else:
            v=d*TENSOR(np.array(probe['second']))
            second=se3_exp(v)
            h=h1@second
            target_pose=T@h
        xi=se3_log(h)
        target=model(target_pose)
        motion=(target-z).numpy()
        if method=='P1':
            pred=model.action(target_pose@inverse(T),z)
            right=(model.right_motion_matrix(h)@z[...,None]).squeeze(-1)
            alternate=float(rms_ratio((right-target).numpy(),motion,W))
            if second is not None:
                mid=model.action(T1@inverse(T),z)
                seq=model.action(target_pose@inverse(T1),mid)
            else:
                seq=pred
        else:
            def transport(w,q):
                return (torch.matrix_exp(torch.einsum('k,kij->ij',w,A))@q[...,None]).squeeze(-1)
            pred=transport(xi,z)
            seq=transport(v,transport(u,z)) if second is not None else pred
            alternate=None
        err=(pred-target).numpy()
        err_seq=(seq-target).numpy()
        gap=(seq-pred).numpy()
        for idx, f in enumerate(metadata):
            rows.append(dict(seed=seed,method=method,**f,probe=probe['id'],size=probe['size'],family=probe['family'],
                translation_m=float(torch.linalg.vector_norm(h[:3,3])),rotation_deg=float(torch.linalg.vector_norm(xi[3:])*180/np.pi),
                residual_raw_l2=np.linalg.norm(err[idx]),motion_raw_l2=np.linalg.norm(motion[idx]),
                residual_white_l2=np.linalg.norm(W@err[idx]),motion_white_l2=np.linalg.norm(W@motion[idx]),
                sequential_white_l2=np.linalg.norm(W@err_seq[idx]),composition_gap_white_l2=np.linalg.norm(W@gap[idx]),
                p1_native_right_relative_all_poses=alternate))
    return rows


def qnorm(rows,err,motion):
    return float(np.linalg.norm([r[err] for r in rows])/max(np.linalg.norm([r[motion] for r in rows]),1e-20))


def run():
    started=time.perf_counter()
    cpu=time.process_time()
    p=pilot.read_json(OUT/'protocol_lock.json')
    manifest=pilot.read_json(OUT/'probe_manifest.json')
    protect=pilot.read_json(OUT/'protection_before.json')
    assert sha256(OUT/'probe_manifest.json')==p['manifest_sha256']
    assert sha256(OUT/'protocol_lock.json')==(OUT/'protocol_lock.sha256').read_text().strip()
    assert sha256(Path(__file__))==p['source_sha256']
    groups,_=inputs()
    rows=[]; poses=[]
    for split in ('train','val'):
        fields,T=load_poses(groups,split)
        assert fields==manifest['frames'][split]
        if split=='train':
            assert thash(T)==manifest['train_pose_array_sha256']
        rows.extend(dict(split=split,**f) for f in fields)
        poses.append(T)
    pose_hashes={split:thash(arr) for split,arr in zip(('train','val'),poses)}
    T=TENSOR(np.concatenate(poses))
    d=TENSOR(np.array(manifest['motion_scales_m_rad']))
    train=np.array([r['split']=='train' for r in rows])
    labels=np.array([r['trajectory'] for r in rows])
    position=T[:,:3,3].numpy()
    methods={}; fd_rows=[]; j_rows=[]; metrics=[]; cross=[]; traj_rows=[]; orbits=[]
    white={}; lie={}; ordinary={}; numerics=[]
    cfg=pilot.read_json(SOURCE/'training_config.json')
    for seed,method in [(0,'P0')]+list(itertools.product(SEEDS,('P1','P2'))):
        key=f'{seed}_{method}'
        model=None
        if seed:
            model,_=teacher(cfg['teacher_entries'][f"{seed}/"+('C' if method=='P1' else 'B')])
        jac_steps=jacobians(model,T,d)
        J=jac_steps[-1]
        nm=np.linalg.norm(J,axis=(1,2))
        for eps,v in zip(FD,jac_steps):
            err=np.linalg.norm(J-v,axis=(1,2))/nm
            for n,row in enumerate(rows):
                fd_rows.append(dict(seed=seed,method=method,**row,epsilon_multiplier=eps,
                                    relative_to_smallest=err[n],max_abs=np.max(np.abs(v[n]-J[n]))))
        fd_max=max(np.max(np.linalg.norm(J-q,axis=(1,2))/nm) for q in jac_steps)
        if model is None:
            W=np.eye(6)
        else:
            z=model(T).numpy()
            W,white[key]=whitening(z[train],RULE['whitening_ridge_relative'])
        G_raw=J.transpose(0,2,1)@J
        G_white=(W@J).transpose(0,2,1)@(W@J)
        G=metric(J,W,d.numpy())
        # Physical raw local coordinates use actual se(3); the selected physical prior
        # is the Euclidean reference in coordinates xi / D.
        if model is None:
            G=np.broadcast_to(np.eye(6)/6,(len(J),6,6)).copy()
        spectrum=np.linalg.svd(J,compute_uv=False)
        scaled=np.linalg.svd((W@J)*d.numpy(),compute_uv=False)
        numerical_groups=0.
        if method=='P1':
            basis=torch.eye(6,dtype=torch.float64)
            eps=1e-6
            mats=((model.motion_matrix(se3_exp(basis*eps))-model.motion_matrix(se3_exp(-basis*eps)))/(2*eps)).numpy()
            right_mats=((model.right_motion_matrix(se3_exp(basis*eps))-model.right_motion_matrix(se3_exp(-basis*eps)))/(2*eps)).numpy()
            h1=se3_exp(basis[0]*.31+basis[4]*.25)
            h2=se3_exp(basis[1]*.2+basis[3]*.4)
            m1,m2=model.motion_matrix(h1),model.motion_matrix(h2)
            law=torch.linalg.matrix_norm(model.motion_matrix(h1@h2)-m1@m2)
            identity=torch.linalg.matrix_norm(model.motion_matrix(torch.eye(4,dtype=torch.float64))-torch.eye(16))
            inv=torch.linalg.matrix_norm(model.motion_matrix(inverse(h1))@m1-torch.eye(16))
            agreement=torch.linalg.vector_norm(model.action(h1,model(T[0]))-m1@model(T[0]))
            left=generators(mats,1)
            numerical_groups=max(float(law),float(identity),float(inv),float(agreement),max(x['absolute'] for x in left['brackets']))
            lie[key]=dict(left=left,right=generators(right_mats,-1),composition_error=float(law),
                          identity_error=float(identity),inverse_error=float(inv),actual_forward_vs_matrix_error=float(agreement))
        if method=='P2':
            A,ordinary[key]=fit_right(z,J,train)
        else:
            A=None
        if model is not None:
            orbits.extend(orbit(model,T,d,manifest['perturbations'],TENSOR(A) if A is not None else None,W,rows,seed,method))
            white[key]['sensitivity']={}
            for reg in RULE['whitening_sensitivity']:
                other,info=whitening(z[train],reg)
                gtmp=metric(J,other,d.numpy())
                white[key]['sensitivity'][str(reg)]=dict(lambda_absolute=info['lambda_absolute'],
                    regularized_condition=info['condition_regularized'],
                    mean_per_pose_relative_metric_shift=float(np.mean([relative_distance(x,y) for x,y in zip(G,gtmp)])))
                methods[key+f'_ridge_{reg}']=gtmp
        methods[key]=G
        ranks=(spectrum>spectrum[:,:1]*RULE['rank_relative_threshold']).sum(-1)
        numerics.append(dict(key=key,minimum_rank=int(ranks.min()),fd_relative_max=fd_max,group_max=numerical_groups,
                             all_finite=bool(np.isfinite(J).all() and np.isfinite(G).all())))
        for n,row in enumerate(rows):
            s=spectrum[n]
            p_energy=s**2/(s**2).sum()
            j_rows.append(dict(seed=seed,method=method,**row,rank=ranks[n],min_singular=s[-1],
                condition=s[0]/s[-1],whitened_scaled_condition=scaled[n,0]/scaled[n,-1],
                local_effective_rank=np.exp(-(p_energy*np.log(p_energy)).sum()),
                singular_values=json.dumps(s.tolist()),scaled_singular_values=json.dumps(scaled[n].tolist()),
                jacobian=json.dumps(J[n].tolist()),axis_norms=json.dumps(np.linalg.norm(J[n],axis=0).tolist())))
            info=describe_matrix(G[n])
            cross_mat,_,_=coupling(G[n])
            metrics.append(dict(seed=seed,method=method,**row,x_m=position[n,0],y_m=position[n,1],z_m=position[n,2],
                G_raw=json.dumps(G_raw[n].tolist()),G_white=json.dumps(G_white[n].tolist()),
                G_normalized=json.dumps(G[n].tolist()),**{k:json.dumps(v) if isinstance(v,list) else v for k,v in info.items()}))
            cross.append(dict(seed=seed,method=method,**row,**{f'{AXES[i]}_{AXES[j+3]}':cross_mat[i,j] for i in range(3) for j in range(3)},
                    cross_fro=info['cross_fro'],within_translation_fro=info['within_translation_fro'],
                    within_rotation_fro=info['within_rotation_fro']))
        for label in ['train','val']+sorted(set(labels)):
            mask=train if label=='train' else (~train if label=='val' else labels==label)
            mean=G[mask].mean(axis=0)
            info=describe_matrix(mean)
            spectra=np.linalg.eigvalsh(G[mask])
            tr=np.stack([coupling(g)[0] for g in G[mask]])
            traj_rows.append(dict(seed=seed,method=method,group=label,split='train' if np.all(train[mask]) else 'val',
                n=int(mask.sum()),G_mean=json.dumps(mean.tolist()),G_component_sd=json.dumps(G[mask].std(axis=0,ddof=1).tolist()),
                mean_eigenvalues=json.dumps(spectra.mean(axis=0).tolist()),sd_eigenvalues=json.dumps(spectra.std(axis=0,ddof=1).tolist()),
                cross_mean=json.dumps(tr.mean(axis=0).tolist()),cross_sd=json.dumps(tr.std(axis=0,ddof=1).tolist()),
                pose_variation_mean=np.mean([relative_distance(x,mean) for x in G[mask]]),
                **{k:json.dumps(v) if isinstance(v,list) else v for k,v in info.items()}))
        print(key,'FD max',fd_max,'minimum rank',ranks.min(),flush=True)
    finish(rows,labels,train,methods,fd_rows,j_rows,metrics,cross,traj_rows,orbits,white,lie,ordinary,numerics,protect,pose_hashes,started,cpu)


def stability(train,labels,G,numerics):
    val_labels=sorted(set(labels[~train]))
    selections={'train':train,'val':~train}
    selections.update({t:labels==t for t in sorted(set(labels))})
    seed_rows=[]; trajectory_rows=[]; contrasts=[]
    for split,mask in selections.items():
        compare_sets=(('P1',),('P2',))
        for group, in compare_sets:
            for sa,sb in itertools.combinations(SEEDS,2):
                a=G[f'{sa}_{group}'][mask]
                b=G[f'{sb}_{group}'][mask]
                ma,mb=a.mean(0),b.mean(0)
                va=np.linalg.eigh(ma)[1][:,-2:]
                vb=np.linalg.eigh(mb)[1][:,-2:]
                seed_rows.append(dict(group=split,method=group,seed_a=sa,seed_b=sb,
                    mean_metric_relative_distance=relative_distance(ma,mb),
                    paired_pose_relative_distance=np.mean([relative_distance(x,y) for x,y in zip(a,b)]),
                    top2_largest_principal_angle_deg=np.rad2deg(np.arccos(np.clip(np.linalg.svd(va.T@vb,compute_uv=False)[-1],0,1))),
                    coupling_direction_cosine=cosine(coupling(ma)[0],coupling(mb)[0]),
                    eigen_spectrum_relative_distance=relative_distance(np.linalg.eigvalsh(ma),np.linalg.eigvalsh(mb))))
        for seed in SEEDS:
            a,b=[G[f'{seed}_{m}'] for m in ('P1','P2')]
            delta=a[mask].mean(0)-b[mask].mean(0)
            rawdiff=relative_distance(a[mask].mean(0),b[mask].mean(0))
            ridge_diffs={}
            for reg in RULE['whitening_sensitivity']:
                start,end=[G[f'{seed}_{m}_ridge_{reg}'][mask].mean(0) for m in ('P1','P2')]
                ridge_diffs[str(reg)]=relative_distance(start,end)
            contrasts.append(dict(group=split,seed=seed,relative_difference=rawdiff,
                relative_difference_sensitivity=json.dumps(ridge_diffs),
                contrast_cosine_to_train=cosine(delta,a[train].mean(0)-b[train].mean(0)),
                paired_pose_difference=float(np.mean([relative_distance(x,y) for x,y in zip(a[mask],b[mask])]))))
    noise=max(n['fd_relative_max'] for n in numerics)
    floor=max(RULE['distinct_relative_floor'],RULE['numerical_margin']*noise)
    for seed in SEEDS:
        for method in ('P0','P1','P2'):
            dist=G['0_P0' if method=='P0' else f'{seed}_{method}']
            a=dist[train].mean(0)
            for key,mask in selections.items():
                if key=='train':
                    continue
                b=dist[mask].mean(0)
                trajectory_rows.append(dict(seed=seed,method=method,target=key,
                   split='train' if np.all(train[mask]) else 'val',distance_to_train=relative_distance(a,b),
                   coupling_direction_cosine=cosine(coupling(a)[0],coupling(b)[0]),
                   eigenspectrum_distance=relative_distance(np.linalg.eigvalsh(a),np.linalg.eigvalsh(b)),
                   within_target_pose_variation=np.mean([relative_distance(x,b) for x in dist[mask]])))
    return seed_rows,trajectory_rows,contrasts,val_labels,floor


def orbit_summary(rows):
    bins={}
    for r in rows:
        for group in (r['trajectory'],'all_'+r['split']):
            for family in (r['family'],'all'):
                for size in (r['size'],'all'):
                    bins.setdefault((r['seed'],r['method'],r['split'],group,family,size),[]).append(r)
    result=[]
    for (seed,m,split,tr,family,size),group in sorted(bins.items()):
        result.append(dict(seed=seed,method=m,split=split,trajectory=tr,family=family,size=size,n=len(group),
            relative_raw=qnorm(group,'residual_raw_l2','motion_raw_l2'),
            relative_white=qnorm(group,'residual_white_l2','motion_white_l2'),
            sequential_relative_white=qnorm(group,'sequential_white_l2','motion_white_l2'),
            composition_gap_white=qnorm(group,'composition_gap_white_l2','motion_white_l2'),
            white_abs_rmse=np.linalg.norm([r['residual_white_l2'] for r in group])/np.sqrt(len(group))))
    return result


def decide(seed_rows,contrasts,orb,val_labels,floor,numerics):
    relevant=[v for v in contrasts if v['group'] in ['train',*val_labels]]
    relevant_val=[v for v in relevant if v['group']!='train']
    distinct=[v['relative_difference']>floor and all(x>floor for x in json.loads(v['relative_difference_sensitivity']).values()) for v in relevant]
    distinct_val=sum(v['relative_difference']>floor for v in relevant_val)
    contrast_stable=all((v['contrast_cosine_to_train'] or 0)>=RULE['contrast_train_val_cos_min'] for v in relevant_val)
    dispersion=max(r['mean_metric_relative_distance'] for r in seed_rows if r['method']=='P1' and r['group'] in val_labels)
    lookup={(r['seed'],r['method'],r['trajectory'],r['size']):r['relative_white'] for r in orb if r['family']=='all'}
    orbit_checks=[]
    for seed,tr,size in itertools.product(SEEDS,val_labels,('small','nominal','large')):
        a,b=[lookup[(seed,m,tr,size)] for m in ('P1','P2')]
        orbit_checks.append(dict(seed=seed,trajectory=tr,size=size,C=a,B=b,
            passes=a<=RULE['orbit_relative_cap'] and a<=(1-RULE['minimum_orbit_advantage'])*b))
    num=all(r['all_finite'] and r['minimum_rank']==6 and r['fd_relative_max']<=RULE['fd_relative_max'] and r['group_max']<=RULE['group_max'] for r in numerics)
    orbit_pass=all(r['passes'] for r in orbit_checks)
    if not num:
        result='D'
    elif all(distinct) and contrast_stable and dispersion<=RULE['p1_cross_seed_dispersion_relative_max'] and orbit_pass:
        result='C'
    elif all(distinct):
        result='B'
    elif distinct_val==0 and not orbit_pass:
        result='A'
    else:
        result='D'
    return dict(decision=result,numerics_pass=num,distinctness_pass=all(distinct),distinct_count=sum(distinct),
        paired_groups=len(distinct),train_val_contrast_stable=contrast_stable,maximum_P1_cross_seed_dispersion=dispersion,
        orbit_gate_pass=orbit_pass,orbit_checks=orbit_checks,distinct_floor=floor,thresholds=RULE,numerical_details=numerics)


def figures(rows,G,labels,train,positions,orbit_stats):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plots=OUT/'figures'
    plots.mkdir()
    methods=('P0','P1','P2')
    color=dict(P0='#444444',P1='#8c2981',P2='#168d8a')
    def data(m):
        return np.stack([G['0_P0']] if m=='P0' else [G[f'{s}_{m}'] for s in SEEDS])
    def done(fig,name):
        fig.tight_layout()
        fig.savefig(plots/f'{name}.png',dpi=150)
        plt.close(fig)

    fig,axs=plt.subplots(1,2,figsize=(9,4))
    for ax,mask,split in zip(axs,(train,~train),('Train','Validation')):
        for m in methods:
            x=np.linalg.eigvalsh(data(m)[:,mask]).reshape(-1,6)
            mu=x.mean(0); sd=x.std(0)
            ax.plot(range(1,7),mu,'o-',label=m,color=color[m])
            ax.fill_between(range(1,7),np.maximum(1e-8,mu-sd),mu+sd,color=color[m],alpha=.15)
        ax.set(xlabel='Eigenvalue index (ascending)',ylabel='Trace-normalized eigenvalue',title=split)
        ax.legend()
    done(fig,'metric_spectrum')

    fig,axs=plt.subplots(2,3,figsize=(10,6),layout='constrained')
    for i,(mask,split) in enumerate(zip((train,~train),('Train','Validation'))):
        for j,m in enumerate(methods):
            mat=np.mean([coupling(g)[0] for g in data(m)[:,mask].reshape(-1,6,6)],axis=0)
            im=axs[i,j].imshow(mat,cmap='RdBu_r',vmin=-1,vmax=1)
            axs[i,j].set(xticks=range(3),xticklabels=['Rx','Ry','Rz'],yticks=range(3),yticklabels=['Tx','Ty','Tz'],title=f'{split} {m}')
    fig.colorbar(im,ax=axs,label='Normalized cross-block coupling',shrink=.75)
    fig.savefig(plots/'translation_rotation_coupling.png',dpi=150)
    plt.close(fig)

    fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,m in zip(axs,('P1','P2')):
        mats=data(m).mean(0)
        values=np.array([relative_distance(g,mats[train].mean(0)) for g in mats])
        for mask,mark,lab in [(train,'o','Train'),(~train,'^','Validation')]:
            h=ax.scatter(positions[mask,0],positions[mask,2],c=values[mask],marker=mark,s=34,vmin=0,vmax=1,label=lab,cmap='viridis')
        ax.set(xlabel='World X (m)',ylabel='World Z (m)',title=m)
        ax.legend()
    fig.colorbar(h,ax=axs,label='Relative metric distance to train mean')
    fig.savefig(plots/'pose_dependence.png',dpi=150)
    plt.close(fig)

    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for ax,m in zip(axs,('P1','P2')):
        for s in SEEDS:
            spec=np.linalg.eigvalsh(G[f'{s}_{m}'][~train]).mean(0)
            ax.plot(range(1,7),spec,'o-',label=f'seed{s}')
        ax.set(xlabel='Eigenvalue index',ylabel='Trace-normalized eigenvalue',title=f'Validation {m}')
        ax.legend()
    done(fig,'cross_seed_geometry')

    fig,ax=plt.subplots(figsize=(10,4))
    val_labels=sorted(set(labels[~train]))
    for j,m in enumerate(methods):
        points=[]
        for t in val_labels:
            mask=labels==t
            points.append([relative_distance(g[train].mean(0),g[mask].mean(0)) for g in data(m)])
        x=np.arange(len(val_labels))+.22*(j-1)
        ax.errorbar(x,[np.mean(a) for a in points],yerr=[np.std(a,ddof=1) if len(a)>1 else 0 for a in points],
                    fmt='o',capsize=3,label=m,color=color[m])
    ax.set(xticks=range(len(val_labels)),xticklabels=val_labels,ylabel='Relative metric distance to train mean',xlabel='Validation trajectory')
    ax.legend()
    done(fig,'train_validation_shift')

    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for ax,split in zip(axs,('train','val')):
        xs=[]; boxes=[]; tags=[]
        for size_index,size in enumerate(('small','nominal','large')):
            for k,m in enumerate(('P1','P2')):
                xs.append(size_index*3+k)
                boxes.append([r['relative_white'] for r in orbit_stats if r['split']==split and r['method']==m
                              and r['size']==size and r['family']=='all' and not r['trajectory'].startswith('all_')])
                tags.append(m)
        bp=ax.boxplot(boxes,positions=xs,patch_artist=True)
        for patch,m in zip(bp['boxes'],tags):
            patch.set_facecolor(color[m])
        ax.set(xticks=[.5,3.5,6.5],xticklabels=['Small','Nominal','Large'],ylabel='Whitened orbit relative RMSE',xlabel='Motion range',title=split.title())
        ax.legend(bp['boxes'][:2],['P1 native left action','P2 fitted generators'],fontsize=8)
    done(fig,'orbit_error_distribution')


def finish(rows,labels,train,G,fd,j,metrics,cross,traj,orb,white,lie,ordinary,numerics,protect,pose_hashes,started,cpu):
    cseed,ctraj,contrasts,vl,floor=stability(train,labels,G,numerics)
    orbital=orbit_summary(orb)
    outcome=decide(cseed,contrasts,orbital,vl,floor,numerics)
    for name,data in [('finite_difference_check.csv',fd),('local_jacobian_statistics.csv',j),
        ('local_metric_per_pose.csv',metrics),('local_metric_per_trajectory.csv',traj),
        ('metric_spectrum_comparison.csv',[{k:r[k] for k in ('seed','method','group','split','n','mean_eigenvalues','sd_eigenvalues','metric_condition')} for r in traj]),
        ('translation_rotation_coupling.csv',cross),('cross_seed_stability.csv',cseed),
        ('cross_trajectory_stability.csv',ctraj),('paired_metric_contrasts.csv',contrasts),
        ('equivariance_probe_comparison.csv',orbital),('equivariance_per_pose_probe.csv',orb)]:
        table(name,data)
    for name,data in [('latent_whitening_audit.json',white),('lie_generator_audit.json',lie),
                      ('ordinary_latent_generator_fit.json',ordinary),('decision.json',outcome)]:
        write(name,data)
    positions=np.array([[r['x_m'],r['y_m'],r['z_m']] for r in metrics[:len(rows)]])
    figures(rows,G,labels,train,positions,orbital)
    end=protected_metadata()
    changed=sorted(k for k in protect['metadata'].keys()|end.keys() if protect['metadata'].get(k)!=end.get(k))
    changed_sha=[k for k,h in protect['sha256'].items() if not (ROOT/k).is_file() or sha256(ROOT/k)!=h]
    assert sha256(OBS)==EDGE_SHA
    # No movement or selection depends on validation. Repeat the allowed-record decoding
    # and compare against the exact matrix bytes used in this run.
    groups,_=inputs()
    split_hashes={}
    for split in ('train','val'):
        md,poses=load_poses(groups,split)
        assert thash(poses)==pose_hashes[split]
        split_hashes[split]=thash(poses)
    elapsed=time.perf_counter()-started
    result=outcome['decision']
    meaning={'A':'未发现稳定的独特几何结构','B':'存在可测差异，稳定性或轨道预测门槛未通过',
             'C':'发现稳定且可复现的独特几何结构','D':'资产、数值或判定证据不足'}[result]
    lines=[f'# Step5B-1A 结论 {result}', '',meaning+'。','',
        f"白化后 12 个配对场景组（3 个 seed × train 及 3 条 val 轨迹）中 {outcome['distinct_count']}/12 超过 {floor:.1%} 分离门槛并在两档备选正则下保持。P1 验证轨迹的最大种子间平均度量距离 {outcome['maximum_P1_cross_seed_dispersion']:.2%}。训练到验证的差异方向一致性门槛 {'通过' if outcome['train_val_contrast_stable'] else '未通过'}。",
        '', '|seed|P1 val 轨道相对误差（raw / white）|P2 val 拟合轨道（raw / white）|P2 生成元拟合 train / val|',
        '|---|---:|---:|---:|']
    for s in SEEDS:
        vals=[next(r for r in orbital if r['seed']==s and r['method']==m and r['trajectory']=='all_val' and r['family']==r['size']=='all') for m in ('P1','P2')]
        o=ordinary[f'{s}_P2']
        lines.append(f"|{s}|{vals[0]['relative_raw']:.3f} / {vals[0]['relative_white']:.3f}|{vals[1]['relative_raw']:.3f} / {vals[1]['relative_white']:.3f}|{o['train']['relative']:.3f} / {o['val']['relative']:.3f}|")
    lines.extend(['', '|方法|Train 跨位姿变化均值±种子 SD|Val 跨位姿变化均值±种子 SD|Val 平移旋转耦合 Frobenius 均值±种子 SD|',
                  '|---|---:|---:|---:|'])
    for m in ('P0','P1','P2'):
        fields=[]
        for split,k in [('train','pose_variation_mean'),('val','pose_variation_mean'),('val','cross_fro')]:
            v=np.array([r[k] for r in traj if r['method']==m and r['group']==split])
            fields.append(f'{v.mean():.4f} ± {v.std(ddof=1) if len(v)>1 else 0:.4f}')
        lines.append('|'+m+'|'+'|'.join(fields)+'|')
    passed=sum(x['passes'] for x in outcome['orbit_checks'])
    max_bracket=max(e['absolute'] for a in lie.values() for e in a['left']['brackets'])
    p2br=[max(e['relative'] for e in a['brackets']) for a in ordinary.values()]
    lines += ['',f'轨道预测在 {passed}/27 个 seed × 验证轨迹 × 运动幅度分组达到白化相对误差与对照优势门槛。白化后误差比率以每组端点真实编码变化能量为分母。小运动分母较小，绝对误差同时保留。',
        f'原群作用的左括号最大绝对误差 {max_bracket:.2e}，由构造保证的代数性质通过数值核验。P2 常系数拟合的最大相对括号误差跨种子为 {min(p2br):.3f}–{max(p2br):.3f}。它可以近似局部速度，是否构成稳定群作用还需看有限位移和复合误差。',
        '局部度量为冻结编码对物理右扰动的微分。姿态变化与平移旋转耦合均可从度量读出，但位置、朝向与轨迹共同变化，无法由这些相关性单独确定位置的因果效应。J 的满秩和度量谱的集中度分开报告。位置与旋转的度量差异不能直接归给推理时群矩阵，因为计算 J 时没有使用 M。2B B/C 的历史训练只差 C 的结构监督，轨道对照还涉及解析左作用与数据拟合右局部算子的不同。',
        '当前证据涉及有限扰动和同场景未见轨迹，不能推断新增物理观测、跨场景泛化或定位改善。',
        {'A':'建议停止直接扩大现有集成方案。若继续研究，优先说明表示约束应改变哪项可测性质。',
         'B':'建议先分析失稳的轨迹、运动分桶与白化敏感性。暂缓改模型和进入定位或 3DGS 集成。',
         'C':'建议人工审查本轮几何结果后，再考虑用相同物理图做单因素验证。',
         'D':'先补齐数值检查或可辨识性证据，保持模型和后续阶段冻结。'}[result],
        f'正式诊断、绘图与保护复核合计 {elapsed:.2f} 秒，主进程累计 CPU {time.process_time()-cpu:.2f} 秒。CPU 两线程，测试记录解析数 0，模型权重更新数 0。']
    (OUT/'diagnosis.md').write_text('\n\n'.join(lines[:4])+'\n\n'+'\n'.join(lines[4:])+'\n')
    assets=[x for x in OUT.glob('*') if x.is_file()]
    required=['preflight_report.md','implementation_audit.md','probe_manifest.json','finite_difference_check.csv',
       'local_jacobian_statistics.csv','local_metric_per_pose.csv','local_metric_per_trajectory.csv','metric_spectrum_comparison.csv',
       'translation_rotation_coupling.csv','latent_whitening_audit.json','lie_generator_audit.json','equivariance_probe_comparison.csv',
       'ordinary_latent_generator_fit.json','cross_seed_stability.csv','cross_trajectory_stability.csv','decision.json','diagnosis.md']
    assert all((OUT/k).is_file() for k in required) and len(list((OUT/'figures').glob('*.png')))==6
    write('delivery_verification.json',dict(passed=not changed and not changed_sha,required=required,
        protected_sha256_count=len(protect['sha256']),metadata_count=len(end),historical_metadata_changes=changed,
        historical_hash_changes=changed_sha,edge_sha256=EDGE_SHA,train_val_pose_sha256=split_hashes,
        test_records_parsed=0,test_images_opened=0,optimizer_updates=0,cpu_threads=torch.get_num_threads(),
        wall_seconds=elapsed,cpu_seconds=time.process_time()-cpu,
        result_hashes={p.name:sha256(p) for p in assets}))
    assert not changed and not changed_sha,(changed,changed_sha)
    print('DECISION',result,'orbit',passed,'/27, wall',elapsed,flush=True)

if __name__=='__main__':
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    command=sys.argv[1]
    if command=='prepare':
        prepare()
    elif command=='run':
        run()
    else:
        raise ValueError(command)
