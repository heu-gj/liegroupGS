"""Controlled paired rotation-center and left/right audit of frozen models."""
import csv
import gzip
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
WORK=HERE.parents[2]
SIX=WORK/'6dof'
OUT=SIX/'results'/HERE.name
RAW=SIX/'outputs/MS_SE3_DeepLie'/HERE.name
SOURCE=Path('/shares2/zhangqun/LiePoseGS')
PREV=Path('6dof/results/step6C2_local_pullback_metric_audit_v1')
# Historical Step6A helper and non-Git assets live in the protected source checkout.
sys.path.insert(0,str(SOURCE/PREV))
spec=importlib.util.spec_from_file_location('step6c2',SOURCE/PREV/'audit.py')
c2=importlib.util.module_from_spec(spec)
spec.loader.exec_module(c2)
from paired_stats import PairedBootstrap, confidence
from src.cameras.se3 import inverse, se3_exp, se3_log, so3_exp, so3_log

LABELS=c2.LABELS
AXES='xyz'
MODES='ABCD'


def git(root,*args):
    return subprocess.check_output(['git','-C',str(root),*args],text=True).strip()


def sha(path):
    return c2.sha(path)


def read(path):
    return json.loads(path.read_text())


def write(name,value):
    with (OUT/name).open('x') as f:
        json.dump(value,f,indent=2,allow_nan=False)
        f.write('\n')


def table(name,records,compressed=False):
    p=(RAW if compressed else OUT)/name
    records=iter(records)
    first=next(records)
    reader=gzip.open(p,'xt',newline='') if compressed else p.open('x',newline='')
    with reader as f:
        writer=csv.DictWriter(f,list(first),lineterminator='\n')
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(records)


def read_table(p):
    with p.open(newline='') as f:
        return list(csv.DictReader(f))


def assets(cfg):
    lock=read(SOURCE/PREV/'asset_hash_audit.json')
    receipt=read(SOURCE/PREV/'delivery_verification.json')
    refs={**lock['sha256'],**receipt['report_artifacts_sha256']}
    # Verify the full Step6C2 input set plus the actual inherited modules.
    dependencies=('audit.py','paired_stats.py','inference_data.py')
    for leaf in dependencies:
        assert sha(WORK/PREV/leaf)==refs[str(PREV/leaf)]
    for rel in ('6dof/src/cameras/se3.py','6dof/src/se3_deeplie_v1/representation.py'):
        assert sha(WORK/rel)==refs[rel]
    paths=lock['final_checkpoints']
    for model,digest in zip(LABELS,('717e16d01e86e4cb93c6721d857290012f7c750fbfe007248fa476bfd6573b79',
                                    '44851250353d4ba9f3c1de393399b85e2b9f72bd549f162b1bbd819241df79ed',
                                    '74f6ee31c44329fdc77f249ba72b5312a3731a3b0c1b6a306366bfaf7ea2b643')):
        assert refs[paths[model]]==digest
    upstream=c2.read(c2.CPU/'historical_input_manifest.json')['sha256']
    required=['6dof/scripts/step6A_relative_sequence_v1/core.py',
              '6dof/scripts/step6A_relative_sequence_v1/run.py',
              '6dof/scripts/step6A_relative_sequence_v1/report.py',
              '6dof/outputs/se3_deeplie_pretrain_v1/frozen_data.pt',
              '6dof/outputs/se3_deeplie_pretrain_v1/protocol_freeze.json',
              '6dof/outputs/se3_deeplie_pretrain_v1/data_sampling_manifest.json']
    freeze_ref='6dof/results/step6B_R2_remediation_v1/source_hashes.json'
    assert sha(SOURCE/freeze_ref)==sha(WORK/freeze_ref)
    refs[freeze_ref]=sha(WORK/freeze_ref)
    early=read(WORK/freeze_ref)
    for rel in required:
        refs[rel]=upstream[rel] if rel in upstream else early[rel]
    for rel,digest in refs.items():
        assert sha(SOURCE/rel)==digest,rel
    train,val=c2.historical.usable_data(c2.read(c2.CPU/'protocol_lock.json'))
    assert sorted(set(val['trajectory']))==cfg['trajectories'] and len(val['T'])==45
    history=read(SOURCE/PREV/'decision.json')
    protocol=read(SOURCE/PREV/'protocol_lock.json')
    assert history['outcome']=='A' and len(protocol['jacobian_epsilons'])==7
    records=[r for r in read_table(SOURCE/PREV/'perturbation_manifest.csv') if r['mode']=='coupled']
    records.sort(key=lambda r:int(r['motion_id']))
    ids=np.array([int(r['motion_id']) for r in records])
    assert np.array_equal(ids,np.arange(420))
    lookup={int(id):i for i,id in enumerate(train['id'])}
    u=np.array([lookup[int(r['frame_i'])] for r in records])
    v=np.array([lookup[int(r['frame_j'])] for r in records])
    source_tags=np.array([r['source_track'] for r in records])
    horizons=np.array([int(r['horizon']) for r in records])
    assert np.array_equal(train['trajectory'][u],source_tags) and np.array_equal(train['trajectory'][v],source_tags)
    assert np.array_equal(train['id'][v]-train['id'][u],horizons)
    g=train['T'][v]@inverse(train['T'][u])
    gt=torch.tensor([[float(r[f'g{i}{j}']) for i in range(4) for j in range(4)] for r in records],dtype=torch.float64).reshape(-1,4,4)
    assert torch.allclose(gt,g,atol=1e-13,rtol=0)
    mag=so3_log(g[:,:3,:3]).norm(dim=-1)
    assert np.allclose(mag.numpy()*180/np.pi,[float(r['rotation_deg']) for r in records],atol=1e-11,rtol=0)
    write('asset_hash_audit.json',dict(checkpoints=paths,sha256=refs,hashes_verified=len(refs),
                                     frozen_source_root=str(SOURCE),office1_evaluated=False,test_opened=False))
    return refs,paths,train,val,history,protocol,records,mag,source_tags,horizons


def max_abs(x):
    return float(x.abs().max())


def homogeneous(rot,translation):
    top=torch.cat((rot,translation[...,None]),dim=-1)
    return torch.cat((top,top.new_tensor([0,0,0,1]).expand(top.shape[:-2]+(1,4))),dim=-2)


def geometry(T,angles):
    axes=torch.eye(3,dtype=T.dtype)
    S=so3_exp(angles[None,:,None]*axes[:,None,:])
    t=T[:,:3,3]; R=T[:,:3,:3]; Ri=R.transpose(-2,-1)
    base=T[:,None,None]
    quant=S[None].expand(len(T),-1,-1,-1,-1)
    U=R[:,None,None]
    p=t[:,None,None]
    wA=axes.expand(len(T),3,3)
    wC=(R@axes).transpose(-2,-1)
    zero=torch.zeros_like((quant@p[...,None]).squeeze(-1))
    a=homogeneous(quant,zero)
    b=homogeneous(quant,p-(quant@p[...,None]).squeeze(-1))
    c=a
    d=homogeneous(U.transpose(-2,-1)@quant@U,zero)
    gC=base@c@inverse(base)
    target={'A':a@base,'B':b@base,'C':base@c,'D':base@d}
    left={'A':a,'B':b,'C':gC,'D':b}
    right={'A':inverse(base)@a@base,'B':d,'C':c,'D':d}
    w={'A':wA,'B':wA,'C':wC,'D':wA}
    xi={}
    for mode in MODES:
        omega=w[mode]
        rho=torch.zeros_like(omega) if mode=='A' else torch.linalg.cross(t[:,None].expand_as(omega),omega)
        xi[mode]=torch.cat((rho,omega),dim=-1)
    checks={}
    eye=torch.eye(3,dtype=T.dtype)
    for mode in MODES:
        target_x=target[mode]
        left_g=left[mode]
        h=right[mode]
        checks[mode]=dict(left_target=max_abs(left_g@base-target_x),right_target=max_abs(base@h-target_x),
            twist_exp_error=max_abs(se3_exp(xi[mode][:,:,None]*angles[None,None,:,None])-left_g),
            max_rotation_orthogonality=max(max_abs(x[...,:3,:3].transpose(-2,-1)@x[...,:3,:3]-eye) for x in (left_g,h,target_x)),
            max_determinant_error=max(max_abs(torch.linalg.det(x[...,:3,:3])-1) for x in (left_g,h,target_x)),
            homogeneity_error=max(max_abs(x[...,3,:]-T.new_tensor([0,0,0,1])) for x in (left_g,h,target_x)),
            angle_error=max_abs(so3_log(left_g[...,:3,:3]).norm(dim=-1)-angles.abs()))
        if mode!='A':
            checks[mode]['fixed_center']=max_abs(target_x[...,:3,3]-p)
    checks['equalities']=dict(AB_equal_orientation=max_abs(target['A'][...,:3,:3]-target['B'][...,:3,:3]),
                                BD_equal_target=max_abs(target['B']-target['D']),
                                D_right_conjugacy=max_abs(d-inverse(base)@b@base))
    return target,left,right,xi,checks


def apply(M,z):
    return (M@z[...,None]).squeeze(-1)


def physical_gate(train,T,left,right,targets,tol):
    from core import PoseRepresentation,normalizer
    m=PoseRepresentation('A',**normalizer(train)).double().eval().requires_grad_(False)
    z=m.exact_physical_reference(T)[:,None,None]
    checks={}
    for mode in MODES:
        e=m.exact_physical_reference(targets[mode])
        left_pred=apply(m.motion_matrix(left[mode]),z)
        right_matrix=m.right_motion_matrix(right[mode])
        right_pred=apply(right_matrix,z)
        checks[mode]=dict(left=max_abs(left_pred-e),left_action_api=max_abs(m.action(left[mode],z)-e),
         right=max_abs(right_pred-e),right_using_transposed_matrix=max_abs(apply(right_matrix.transpose(-2,-1),z)-e))
    assert all(max(r['left'],r['left_action_api'],r['right'])<tol for r in checks.values())
    assert all(r['right_using_transposed_matrix']>tol for r in checks.values())
    return checks


def jacobian(model,T,scale,protocol):
    left,la=c2.derivatives(model,T,scale,protocol)
    def fd(e):
        p=se3_exp(e*torch.diag(scale))
        m=se3_exp(-e*torch.diag(scale))
        return ((model(T[:,None]@p)-model(T[:,None]@m))/(2*e)).transpose(-2,-1)
    right=fd(protocol['jacobian_primary_epsilon'])
    ad=torch.stack([torch.autograd.functional.jacobian(lambda u:model(t@se3_exp(scale*u)),
               torch.zeros(6,dtype=T.dtype),vectorize=True) for t in T])
    denom=right.norm(dim=(-2,-1))
    stability=[]
    for eps in protocol['jacobian_epsilons']:
        d=fd(eps)
        stability.append(dict(epsilon=eps,max_relative_fro=float(((d-right).norm(dim=(-2,-1))/denom).max()),
                              max_abs_to_ad=max_abs(d-ad)))
    tol=protocol['jacobian_relative_stability']
    assert max(x['max_relative_fro'] for x in stability)<tol
    assert float(((right-ad).norm(dim=(-2,-1))/denom).max())<tol
    pos=T[:,:3,3]
    rot=T[:,:3,:3]
    generator=torch.diag(scale).expand(len(T),6,6)
    phi=(rot[:,None]@generator[:,:,3:,None]).squeeze(-1)
    rho=(rot[:,None]@generator[:,:,:3,None]).squeeze(-1)+torch.linalg.cross(pos[:,None].expand_as(phi),phi)
    adj_scaled=torch.cat((rho,phi),dim=-1).transpose(-2,-1)/scale[None,:,None]
    adj_error=max_abs(left@adj_scaled-right)
    assert adj_error<tol
    audits={}
    for name,J,st in (('left',left,la),('right',right,stability)):
        S=torch.linalg.svdvals(J)
        rank=(S>protocol['jacobian_relative_rank_cutoff']*S[:,:1]).sum(dim=1)
        assert int(rank.min())==6
        G=J.transpose(-2,-1)@J
        audits[name]=dict(min_rank=int(rank.min()),six_axis_column_norms=J.norm(dim=1).tolist(),
                          singular_values=S.tolist(),condition=(S[:,0]/S[:,-1]).tolist(),
                          pullback=G.tolist(),fd_grid=st)
    return left,right,dict(geometry=audits,left_to_right_adjoint_max=adj_error)


def model_responses(m,T,targets,left,right,xi,Jl,Jr,scale,cfg):
    G=Jl.transpose(-2,-1)@Jl
    right_trace=Jr.square().sum((-2,-1)).sqrt()
    left_trace=Jl.square().sum((-2,-1)).sqrt()
    z=m(T)[:,None,None]
    local=[]
    finite={}
    for mode in MODES:
        u=xi[mode]/scale
        ut=u[...,:3]; ur=u[...,3:]
        Tt=torch.einsum('bai,bij,baj->ba',ut,G[:,:3,:3],ut)
        Rr=torch.einsum('bai,bij,baj->ba',ur,G[:,3:,3:],ur)
        cross=2*torch.einsum('bai,bij,baj->ba',ut,G[:,:3,3:],ur)
        response=(Tt+Rr+cross).sqrt()
        direct=torch.einsum('bdi,bai->bad',Jl,u).norm(dim=-1)
        assert max_abs(response-direct)<1e-10
        h=right[mode]
        e=m(targets[mode])
        d=(e-z).norm(dim=-1)
        lp=m.action(left[mode],z)
        rp=apply(m.right_motion_matrix(h),z)
        residual_left=(lp-e).norm(dim=-1)
        residual_right=(rp-e).norm(dim=-1)
        native=residual_right if mode in 'CD' else residual_left
        floor=d.clamp_min(cfg['ratio_floor'])
        f=dict(actual_displacement=d,residual=native,ratio=native/floor,
               left_residual=residual_left,right_residual=residual_right,left_ratio=residual_left/floor,right_ratio=residual_right/floor,
               native_action_displacement=((rp if mode in 'CD' else lp)-z).norm(dim=-1),
               action_prediction_difference=(rp-lp).norm(dim=-1))
        finite[mode]={key:value.numpy() for key,value in f.items()}
        local.append(dict(translation=Tt.numpy(),rotation=Rr.numpy(),cross=cross.numpy(),response=response.numpy(),
           left_trace_normalized=(response/left_trace[:,None]).numpy(),right_trace_normalized=(response/right_trace[:,None]).numpy()))
    assert max_abs(torch.from_numpy(finite['B']['actual_displacement']-finite['D']['actual_displacement']))<1e-10
    return finite,dict(zip(MODES,local))


def groups(tags):
    yield 'all', np.ones(len(tags),dtype=bool)
    for t in sorted(set(tags)):
        yield t,tags==t


def summary(v):
    return float(v.mean()),float(np.median(v)),float(np.quantile(v,.95))


def statistics(responses,local,boot,tags):
    paired=[]; aggregate=[]; reps={}; locals_={}
    keys=('actual_displacement','residual','ratio','left_ratio','right_ratio','native_action_displacement')
    for tid,base in groups(tags):
        mask=np.broadcast_to(base[:,None],(len(tags),boot.motion.shape[1]))
        for j,axis in enumerate(AXES):
            for mode in MODES:
                for metric in keys:
                    histories={}
                    for label in LABELS:
                        a=responses[label][mode][metric][:,j]
                        means=boot.means(a,mask)
                        if metric in ('ratio','residual','actual_displacement'):
                            med,p95=boot.quantiles(a,mask)
                        else:
                            med=p95=None
                        point=summary(a[mask])
                        histories[label]=(point,means,med,p95)
                        aggregate.append(dict(model=label,trajectory=tid,mode=mode,axis=axis,metric=metric,
                            mean=point[0],median=point[1],p95=point[2],base_poses=int(base.sum()),n=int(mask.sum())))
                    ref=histories[LABELS[0]]
                    for label,(point,mean,med,p95) in histories.items():
                        for zz,(stat,s) in enumerate(zip(('mean','median','p95'),(mean,med,p95))):
                            if s is None:
                                continue
                            low,high=confidence(s)
                            rel=s/ref[zz+1]-1
                            lr,hr=confidence(rel,.05/3)
                            paired.append(dict(model=label,trajectory=tid,mode=mode,axis=axis,metric=metric,
                                statistic=stat,estimate=point[zz],ci_low=low,ci_high=high,
                                relative_to_c1=point[zz]/ref[0][zz]-1,relative_simultaneous_low=lr,relative_simultaneous_high=hr))
                        reps[label,tid,mode,axis,metric]=(point[0],mean)
                ref=local[LABELS[0]][mode]['left_trace_normalized'][:,j]
                for label in LABELS:
                    vals=local[label][mode]['left_trace_normalized'][:,j]
                    draw=boot.means(vals,base)/boot.means(ref,base)-1
                    lo,hi=confidence(draw,.05/6)
                    locals_[label,tid,mode,axis]=dict(point=float(vals[base].mean()/ref[base].mean()-1),low=lo,high=hi)
    contrast=[]
    for tid,_ in groups(tags):
        for axis in AXES:
            for name,a,b,test in (('A_minus_B','A','B','ratio'),('B_minus_C_left','B','C','left_ratio'),('D_minus_B','D','B','ratio')):
                def get(label):
                    av,ar=reps[label,tid,a,axis,test]
                    bv,br=reps[label,tid,b,axis,test]
                    return av-bv,ar-br
                prior,pr=get(LABELS[0])
                for label in LABELS:
                    point,draw=get(label)
                    low,high=confidence(draw,.05/3)
                    dl,dh=confidence(draw-pr,.05/3)
                    contrast.append(dict(model=label,trajectory=tid,axis=axis,contrast=name,point=point,
                      simultaneous_low=low,simultaneous_high=high,change_from_c1=point-prior,
                      change_from_c1_low=dl,change_from_c1_high=dh))
    return aggregate,paired,locals_,contrast


def decide(paired,local,contrasts):
    vals={(r['model'],r['trajectory'],r['mode'],r['axis']):r for r in paired
          if r['metric']=='ratio' and r['statistic']=='mean'}
    cx={(r['model'],r['trajectory'],r['axis'],r['contrast']):r for r in contrasts}
    def harm(mode):
        return all(local[label,'all',mode,'x']['high']<0 and
                   vals[label,'all',mode,'x']['relative_simultaneous_low']>0 for label in LABELS[1:])
    def passes_difference(name,axis,delta):
        entries=[cx[l,'all',axis,name] for l in LABELS[1:]]
        prefix='change_from_c1_' if delta else 'simultaneous_'
        return (all(r[prefix+'low']>0 for r in entries) or all(r[prefix+'high']<0 for r in entries))
    A=harm('A') and not harm('B') and all(cx[l,'all','x','A_minus_B']['change_from_c1_low']>0 for l in LABELS[1:])
    B=harm('A') and harm('B')
    C=[axis for axis in AXES if passes_difference('B_minus_C_left',axis,True)]
    D=[axis for axis in AXES if passes_difference('D_minus_B',axis,False)]
    matched=[code for code,pass_ in zip(MODES,(A,B,bool(C),bool(D))) if pass_]
    return dict(outcome=matched[0] if matched else 'E',matched_rules=matched,C_axes=C,D_axes=D,
                X_A_joint_degradation=harm('A'),X_B_joint_degradation=harm('B'),C3_X_gate=B)


def manifests(val,records,angles,targets,left,right,xi):
    T=val['T']
    def j(x): return json.dumps(x.tolist(),separators=(',',':'))
    table('base_pose_manifest.csv',[dict(base_pose_id=int(id),trajectory=tid,T_c2w=j(t),center=j(t[:3,3]),rotation=j(t[:3,:3]))
          for id,tid,t in zip(val['id'],val['trajectory'],T)])
    table('perturbation_manifest.csv',[dict(mode=mode,axis=axis,motion_id=i,source_track=r['source_track'],
       horizon=r['horizon'],train_start=r['frame_i'],train_end=r['frame_j'],
       angle_rad=abs(float(angles[i])),signed_angle_rad=float(angles[i]),sign=int(torch.sign(angles[i])),
       base_manifest='base_pose_manifest.csv',full_instances='perturbation_instances.csv.gz')
       for mode in MODES for axis in AXES for i,r in enumerate(records)])
    def full():
        for mode in MODES:
            for i,(id,tid) in enumerate(zip(val['id'],val['trajectory'])):
                for a,axis in enumerate(AXES):
                    gen=xi[mode][i,a]
                    for k,r in enumerate(records):
                        tt=targets[mode][i,a,k]
                        yield dict(mode=mode,motion_id=k,source_track=r['source_track'],horizon=r['horizon'],
                           axis=axis,sign=int(torch.sign(angles[k])),angle_rad=float(angles[k]),base_pose_id=int(id),
                           trajectory=tid,original_center=j(T[i,:3,3]),target_center=j(tt[:3,3]),
                           original_rotation=j(T[i,:3,:3]),target_rotation=j(tt[:3,:3]),g_left=j(left[mode][i,a,k]),
                           h_right=j(right[mode][i,a,k]),target_pose=j(tt),twist_left=j(gen*angles[k]),
                           world_axis=j(gen[3:]),camera_axis=j(T[i,:3,:3].T@gen[3:]))
    table('perturbation_instances.csv.gz',full(),compressed=True)
    rows=[]
    for mode,t in targets.items():
        delta=(t[..., :3,3]-T[:,None,None,:3,3]).norm(dim=-1).numpy()
        for tid,sel in groups(val['trajectory']):
            for a,axis in enumerate(AXES):
                x=delta[sel,a].reshape(-1)
                mean,median,p95=summary(x)
                rows.append(dict(mode=mode,trajectory=tid,axis=axis,n=len(x),mean_m=mean,median_m=median,p95_m=p95,maximum_m=float(x.max())))
    table('camera_center_displacement.csv',rows)


def main():
    start=time.perf_counter()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    cfg=read(OUT/'protocol_lock.json')
    assert sha(OUT/'protocol_lock.json')==(OUT/'protocol.sha256').read_text().strip()
    assert sha(SIX/'configs'/HERE.name/'protocol_lock.json')==sha(OUT/'protocol_lock.json')
    assert git(WORK,'rev-parse','HEAD')==cfg['baseline']
    old_head=git(SOURCE,'rev-parse','HEAD')
    old_status=git(SOURCE,'status','--porcelain=v1')
    before=c2.inventory_for()
    refs,paths,train,val,history,protocol,records,mag,tracks,ks=assets(cfg)
    assert torch.all(mag>0)
    rng=np.random.default_rng(60300)
    signs=rng.permutation(np.repeat([-1,1],210))
    angles=mag*torch.as_tensor(signs)
    assert (signs>0).sum()==210
    T=val['T']
    targets,left,right,xi,check=geometry(T,angles)
    tol=cfg['geometry_tolerance']
    assert all(v<tol for r in check.values() for v in r.values()),check
    with torch.no_grad():
        physical=physical_gate(train,T,left,right,targets,tol)
    write('transform_geometry_audit.json',dict(geometry=check,exact_physical_reference=physical,
        right_matrix_convention='column M_R(h) z; batched row arrays use z @ M_R(h).T',
        angle_min_deg=float(mag.min()*180/np.pi),angle_max_deg=float(mag.max()*180/np.pi),
        positive_count=210,negative_count=210,geometry_tolerance=tol))
    print('Exact physical reference and A/B/C/D geometry passed',flush=True)
    RAW.mkdir(parents=True,exist_ok=True)
    manifests(val,records,angles,targets,left,right,xi)
    scale=T.new_tensor([history['characteristic_translation_m']]*3+[history['characteristic_rotation_rad']]*3)
    response={}; local={}; audits={}; digests={}; models={}
    for label in LABELS:
        m,ck=c2.model_from(SOURCE/paths[label],train)
        assert (ck['scene'],ck['seed'],ck['step'])==('office_0',101,5000)
        m=m.double().eval().requires_grad_(False)
        models[label]=m
        digests[label]=c2.historical.historic_run.digest_state(m.state_dict())
        Jl,Jr,audits[label]=jacobian(m,T,scale,protocol)
        with torch.no_grad():
            response[label],local[label]=model_responses(m,T,targets,left,right,xi,Jl,Jr,scale,cfg)
        print(label,'left and right FD/AD verified',flush=True)
    write('jacobian_audit.json',dict(models=audits,frame_ids=val['id'].tolist(),tracks=val['trajectory'].tolist(),
        fd_epsilons=protocol['jacobian_epsilons'],train_scales=scale.tolist()))
    for mode in MODES:
        assert max_abs(torch.from_numpy(response[LABELS[0]]['B']['actual_displacement']-
                response[LABELS[0]]['D']['actual_displacement']))<1e-10
    table('local_generator_twists.csv',[dict(mode=mode,axis=a,base_pose_id=int(id),trajectory=tid,
            left_twist_per_rad=json.dumps(xi[mode][i,j].tolist()),
            camera_axis=json.dumps((T[i,:3,:3].T@xi[mode][i,j,3:]).tolist()),
            world_camera_axis_angle_deg=float(torch.acos(T[i,j,j].clamp(-1,1))*180/np.pi))
       for mode in MODES for i,(id,tid) in enumerate(zip(val['id'],val['trajectory'])) for j,a in enumerate(AXES)])
    table('directional_sensitivity.csv',[dict(model=label,mode=mode,axis=a,base_pose_id=int(id),trajectory=tid,
         **{key:float(array[i,j]) for key,array in local[label][mode].items()})
         for label in LABELS for mode in MODES for i,(id,tid) in enumerate(zip(val['id'],val['trajectory'])) for j,a in enumerate(AXES)])
    boot=PairedBootstrap(val['trajectory'],tracks,ks,protocol['bootstrap'])
    agg,paired,loc,contrasts=statistics(response,local,boot,val['trajectory'])
    table('equivariance_residuals.csv',agg)
    table('paired_bootstrap_ci.csv',paired)
    table('directional_group_comparison.csv',[dict(model=k[0],trajectory=k[1],mode=k[2],axis=k[3],**v) for k,v in loc.items()])
    table('paired_contrasts.csv',contrasts)
    with (RAW/'latent_responses.npz').open('xb') as f:
        np.savez_compressed(f,**{f'{model}__{mode}__{key}':value for model,entry in response.items()
             for mode,fields in entry.items() for key,value in fields.items()},
             frame_ids=val['id'],angles=angles.numpy())
    outcome=decide(paired,loc,contrasts)
    assert all(digests[label]==c2.historical.historic_run.digest_state(model.state_dict()) for label,model in models.items())
    assert all(sha(SOURCE/p)==h for p,h in refs.items()) and c2.inventory_for()==before
    assert git(SOURCE,'rev-parse','HEAD')==old_head and git(SOURCE,'status','--porcelain=v1')==old_status
    write('protection_verification.json',dict(unchanged=True,verified_historical_hashes=len(refs),
          protected_original_file_metadata=len(before),original_status=old_status.splitlines(),
          test_opened=False,office1_run=False,optimizer_updates=0))
    write('decision.json',dict(outcome,paired_models=list(LABELS),n_base=len(T),motion_ids=len(mag),train_source_tracks=len(set(tracks)),
         ratio_floor_hits={model:{mode:int((vals['actual_displacement']<cfg['ratio_floor']).sum()) for mode,vals in m.items()} for model,m in response.items()},
         geometry_pass=True,fd_pass=True,train_scales=scale.tolist(),seconds=time.perf_counter()-start,device='CPU',
         torch_version=torch.__version__,cpu_threads=torch.get_num_threads(),gpu_peak_mib=None,updates=0,test_opened=False,
         raw_files={p.name:sha(p) for p in sorted(RAW.iterdir()) if p.is_file()}))
    print('Completed:',outcome,flush=True)


if __name__=='__main__':
    main()
