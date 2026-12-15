"""Independent split generators; the feature function accepts observations only."""
import math,json
import torch
from ms_se3_deeplie_v1.se3_ops import se3_exp,se3_log,inverse
from .common import scales,thash,values,write,save,sha
ID_GROUPS=['small','medium','large']

def directions(n,g,diagonal=False):
    accepted=[]
    while sum(len(x) for x in accepted)<n:
        m=max(32,n)
        if diagonal:
            a=torch.randn(m,3,generator=g)
            a=a/a.norm(dim=-1,keepdim=True);a=a[a.abs().max(-1).values<=.80]
        else:
            k=torch.randint(0,3,(m,),generator=g);sgn=torch.randint(0,2,(m,),generator=g)*2-1
            a=torch.eye(3)[k]*sgn[:,None]+.12*torch.randn(m,3,generator=g)
            a=a/a.norm(dim=-1,keepdim=True);a=a[a.abs().max(-1).values>=.94]
        accepted.append(a)
    return torch.cat(accepted)[:n]

def uniforms(n,lo,hi,g):return lo+(hi-lo)*torch.rand(n,generator=g)

def one_band(n,band,g,axis_ood=False,direction_ood=False):
    deg=uniforms(n,*band[:2],g);d=uniforms(n,*band[2:],g)
    w=directions(n,g,axis_ood)*torch.deg2rad(deg)[:,None]
    v=directions(n,g,direction_ood)*d[:,None]
    return se3_exp(torch.cat((w,v),-1))

def features(obs,D):
    anchor=obs[:,0]
    rel=inverse(anchor)[:,None]@obs[:,1:]
    return torch.cat((se3_log(anchor)/D,(se3_log(rel)/D).flatten(1)),-1)

def generate(cfg,groups,n,seed,split):
    g=torch.Generator(device='cpu').manual_seed(seed);ys=[];meta=[];dc=cfg['data']
    for group in groups:
        subs=['none']*n;comm=torch.zeros(n)
        if group in ID_GROUPS:y=one_band(n,dc['bands'][group],g)
        elif group=='boundary':
            y=torch.cat((one_band(n//2,[5,9,.05,.10],g),one_band(n-n//2,[26,34,.35,.50],g)))
            subs=['lower_boundary']*(n//2)+['upper_boundary']*(n-n//2)
        elif group=='ood_amplitude':
            y=torch.cat((one_band(n//2,[.05,.3,.0002,.001],g),one_band(n-n//2,[100,165,1.6,2.5],g)))
            subs=['tiny']*(n//2)+['extrapolation']*(n-n//2)
        elif group=='ood_axes':y=one_band(n,dc['bands']['medium'],g,axis_ood=True)
        elif group=='ood_directions':y=one_band(n,dc['bands']['medium'],g,direction_ood=True)
        elif group=='ood_coupling_SL':y=one_band(n,dc['bands']['small'][:2]+dc['bands']['large'][2:],g)
        elif group=='ood_coupling_LS':y=one_band(n,dc['bands']['large'][:2]+dc['bands']['small'][2:],g)
        elif group=='ood_noncommuting':
            factors=[]
            for k in range(3):
                w=torch.eye(3)[k].expand(n,3)*torch.deg2rad(uniforms(n,12,30,g))[:,None]
                v=torch.eye(3)[(k+1)%3].expand(n,3)*uniforms(n,.15,.4,g)[:,None]
                factors.append(se3_exp(torch.cat((w,v),-1)))
            y=factors[0]@factors[1]@factors[2]
            comm=(factors[0]@factors[1]-factors[1]@factors[0]).flatten(1).norm(dim=-1)
        else:raise ValueError(group)
        x=se3_log(y)
        for i in range(n):meta.append(dict(id=f'{split}:{group}:{i}',group=group,subgroup=subs[i],
            true_rotation_deg=float(torch.rad2deg(x[i,:3].norm())),true_v_norm_m=float(x[i,3:].norm()),
            true_t_norm_m=float(y[i,:3,3].norm()),commutator_defect=float(comm[i])))
        ys.append(y)
    target=torch.cat(ys);N=len(target);noise=dc['noise'];K=dc['observations']
    angle=torch.rad2deg(se3_log(target)[:,:3].norm(dim=-1))
    sigmaR=torch.deg2rad(noise['rotation_sigma_deg_intercept']+noise['rotation_sigma_deg_slope']*angle)
    sigmaT=noise['translation_sigma_m_intercept']+noise['translation_sigma_m_slope']*target[:,:3,3].norm(dim=-1)
    sig=torch.cat((sigmaR[:,None].expand(N,3),sigmaT[:,None].expand(N,3)),-1)
    contaminated=torch.rand(N,K,generator=g)<noise['contamination_probability']
    mult=torch.where(contaminated,noise['contamination_multiplier'],1.)
    eps=torch.randn(N,K,6,generator=g)*sig[:,None,:]*mult[...,None]
    obs=target[:,None]@se3_exp(eps)
    f=features(obs,scales(cfg))
    assert f.shape==(N,24)
    return dict(features=f,observations=obs,target=target,metadata=meta,
        generation=dict(split=split,seed=seed,groups=groups,per_group=n,config_data=dc,
                        feature_tensor_sha256=thash(f),target_tensor_sha256=thash(target),observation_tensor_sha256=thash(obs)),
        noise_diagnostics=dict(contamination_fraction=float(contaminated.double().mean()),
                               rotation_sigma_deg_range=[float(torch.rad2deg(sigmaR).min()),float(torch.rad2deg(sigmaR).max())],
                               translation_sigma_m_range=[float(sigmaT.min()),float(sigmaT.max())]))

def persist(folder,name,data):
    folder.mkdir(parents=True,exist_ok=True);p=folder/(name+'.pt')
    save(p,data)
    write(folder/(name+'_manifest.json'),dict(generation=data['generation'],noise=data['noise_diagnostics'],
        metadata=data['metadata'],file_sha256=sha(p)))

def load(p):return torch.load(p,map_location='cpu',weights_only=False)

def leakage_report(datasets):
    records={};duplicates={};sets={}
    for key,d in datasets.items():
        tgt=[thash(x) for x in d['target']];obs=[thash(x) for x in d['observations']]
        records[key]=dict(n=len(tgt),target_unique=len(set(tgt)),observations_unique=len(set(obs)),
                           generation=d['generation'])
        sets[key]=(set(tgt),set(obs))
        assert len(set(tgt))==len(tgt) and len(set(obs))==len(obs)
    keys=list(sets)
    for i,a in enumerate(keys):
        for b in keys[i+1:]:
            duplicates[a+'__'+b]=[len(sets[a][0]&sets[b][0]),len(sets[a][1]&sets[b][1])]
    assert all(x==[0,0] for x in duplicates.values())
    return dict(passed=True,records=records,cross_split_target_observation_duplicates=duplicates,
                input_function_accepts_only_observations=True,
                warning='Different seeds alone are not proof; actual target/observation bytes checked as well.')
