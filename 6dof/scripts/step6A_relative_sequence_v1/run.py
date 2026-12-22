"""Run the protected Step6A smoke, then formal per-scene three-seed training."""
import argparse
from collections import Counter
import copy
import hashlib
import os
import subprocess
import time

from core import *


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()


def inventory():
    result={}
    for root in (ROOT/'3dof',SIX):
        for d,dirs,files in os.walk(root):
            dirs[:]=[p for p in dirs if p not in (NAME,'.git','__pycache__')]
            for f in files:
                if not f.endswith('.pyc'):
                    p=Path(d)/f
                    s=p.lstat()
                    result[str(p.relative_to(ROOT))]=[s.st_size,s.st_mtime_ns,s.st_mode,s.st_ino]
    return result


def historical_paths():
    previous=SIX/'results/step5b2_observation_aware_uncertainty_pilot_v2'
    paths={ROOT/k for k in read(previous/'protocol_lock.json')['source_hashes']
           if 'final_test_geometric_probes' not in k}
    paths.update(p for p in previous.rglob('*') if p.is_file())
    paths.update(p for p in (SIX/'outputs'/previous.name).rglob('*') if p.is_file())
    paths.update(SIX/p for p in ('src/cameras/se3.py','src/se3_deeplie_v1/representation.py','src/se3_deeplie_v1/losses.py',
        'configs/se3_deeplie_pretrain_v1/protocol.json','results/replica_6dof_baseline_v1.md'))
    paths.update(PRE/p for p in ('protocol_freeze.json','checkpoint_manifest.json','frozen_data.pt','data_sampling_manifest.json'))
    for s in (101,202,303):
        p=PRE/f'seed{s}'
        paths.add(p/'training_schedule.pt')
        for m in 'ABC':
            paths.update(p/m/f for f in ('best.pt','final.pt','training.jsonl','validation_curve.json','validation_metrics.json'))
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(paths)}


def preflight(cfg):
    assert git('rev-parse','HEAD')==cfg['baseline_commit']
    raw,index,metadata=load_data()
    math=matrix_check(index)
    hashes=historical_paths()
    write(OUT/'history_hashes.json',hashes)
    write(OUT/'protected_before.json',inventory())
    checks={}
    windows={}
    for s in cfg['scenes']:
        split={}
        for key in ('train','val'):
            x=index[s,key]
            windows[s,key]=window_pool(x,key)
            split[key]=dict(frame_ids=x['id'],trajectory_ids=sorted(set(x['trajectory'])),
                       counts={k:len(v[0]) for k,v in windows[s,key].items()})
        assert not set(split['train']['trajectory_ids'])&set(split['val']['trajectory_ids'])
        assert not set(split['train']['frame_ids'])&set(split['val']['frame_ids'])
        checks[s]=dict(source_asset=metadata['sources'][s],splits=split,normalization=normalizer(index[s,'train']))
    write(OUT/'probe_manifest.json',[r for (s,split),pool in windows.items()
           for r in manifest_rows(s,split,index[s,split],pool)])
    sources={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}
    audit=dict(passed=True,git_before=git('status','--short','--branch'),head=git('rev-parse','HEAD'),
       math=math,data=checks,historical_exposure=historical_audit(raw),
       source_hashes=sources,scope='only archived 2B train/val pose arrays and historical model assets',
       config_sha256=sha(OUT/'protocol.json'),device=dict(torch_version=str(torch.__version__),
           torch_cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES')))
    write(OUT/'preflight_audit.json',audit)


def digest_state(d):
    h=hashlib.sha256()
    for k,v in sorted(d.items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def clean_model(kind,n,seed):
    torch.manual_seed(seed)
    base=PoseRepresentation('B',**n)
    m=PoseRepresentation(kind,**n)
    if kind=='A':
        m.decoder.load_state_dict(base.decoder.state_dict())
    else:
        m.load_state_dict(base.state_dict(),strict=True)
    return m


def pack(pool,T):
    return {k:T[rows] for k,(rows,_) in pool.items()}


def checkpoint(path,model,opt,step,seed,scene,method,schedule_sha,rng,sources):
    assert not path.exists()
    data=dict(model=model.state_dict(),optimizer=opt.state_dict(),step=step,seed=seed,scene=scene,
        method=method,torch_cpu_rng=torch.get_rng_state(),torch_cuda_rng=torch.cuda.get_rng_state(),
        sampler_rng=rng,schedule_sha256=schedule_sha,protocol_sha256=sha(OUT/'protocol.json'),source_sha256=sources)
    torch.save(data,path)
    return sha(path)


def losses(m,method,batch,extra,settings):
    weights=settings['loss_weights']
    # Invoke the unchanged original base loss with C-only contribution disabled via its weight.
    core,parts=representation_loss(m,batch[:,0],batch[:,1],
        dict(weights,lie_equivariance_C_only=0.),settings['variance_floor'])
    eq0=parts['equivariance'].new_zeros(())
    eq1=eq0
    if method in ('C0','C1'):
        a,b=batch[:,0],batch[:,1]
        z=m(a)
        end=m(b)
        error=(m.action(relative_left(a,b),z)-end).square().mean(dim=1)
        eq0=error[:48].mean()
        if method=='C0':
            eq1=error[48:].mean()
        else:
            # All windows are observed, use identity for the unused padded transforms.
            initial=torch.cat([x[:,0] for _,x in extra.items()])
            ends=torch.cat([x[:,-1] for _,x in extra.items()])
            z=m(initial)
            g=[]
            for k,x in extra.items():
                pad=torch.eye(4,dtype=x.dtype,device=x.device).expand(len(x),5-k,4,4)
                g.append(torch.cat([left_steps(x),pad],dim=1))
            prediction=transport(m,z,torch.cat(g))
            eq1=(prediction-m(ends)).square().mean()
    loss=core+weights['lie_equivariance_C_only']*(eq0+eq1)/2
    return loss,parts,eq0,eq1


def eval_collapse(metrics,jac):
    v=metrics['latent']
    return (jac['min_rank']<6 or min(v['train_trace_covariance'],v['val_trace_covariance'])<1e-4
            or min(v['train_effective_rank'],v['val_effective_rank'])<=1.05)


def one_run(s,seed,method,steps,sched,train,val,pool,val_pool,directory,cfg,source_hashes):
    start=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    folder=directory/method
    folder.mkdir(exist_ok=False)
    n=normalizer(train)
    kind='C' if method.startswith('C') else method
    model=clean_model(kind,n,seed).cuda()
    opt=torch.optim.Adam(model.parameters(),lr=cfg['training']['learning_rate'])
    tensors=pack(pool,train['T'].float().cuda())
    positions={k:torch.as_tensor(sched[k],device='cuda') for k in sched if k.endswith('_ids')}
    schedule_sha=sha(directory/'sample_schedule.npz')
    init=digest_state(model.state_dict())
    hashes={0:checkpoint(folder/'step0000.pt',model,opt,0,seed,s,method,schedule_sha,sched['rng_after_sampling'],source_hashes)}
    curve=[]
    max_gn=0
    grad_probe={}
    buf=[]
    columns=['loss','reconstruction','metric','variance_floor','mean_variance','base_eq','extra_eq','grad_norm']
    with (folder/'training.jsonl').open('x') as log:
        for step in range(1,steps+1):
            opt.zero_grad(set_to_none=True)
            batch=tensors[1][positions['adjacent_ids'][step-1]]
            extra={k:tensors[k][positions[f'long_k{k}_ids'][step-1]] for k in (2,3,5)} if method=='C1' else {}
            loss,p,base_eq,extra_eq=losses(model,method,batch,extra,cfg['training'])
            if step==1 and method.startswith('C'):
                params=list(model.encoder.parameters())
                for name,part in [('base',base_eq),('extra',extra_eq)]:
                    g=torch.autograd.grad(part,params,retain_graph=True)
                    norm=float(torch.stack([x.square().sum() for x in g]).sum().sqrt())
                    assert np.isfinite(norm) and norm>cfg['evaluation']['smoke']['eq_gradient_min']
                    grad_probe[name]=norm
            assert torch.isfinite(loss), (s,seed,method,step)
            loss.backward()
            gnorm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['training']['clip'],error_if_nonfinite=True)
            opt.step()
            buf.append(torch.stack([loss,p['reconstruction'],p['metric'],p['variance_floor'],
                                    p['mean_variance'],base_eq,extra_eq,gnorm]).detach())
            if step%cfg['training']['validate_every']==0 or step==steps:
                values=torch.stack(buf).cpu().numpy()
                for k,row in enumerate(values,step-len(values)+1):
                    log.write(json.dumps(dict(step=k,**dict(zip(columns,map(float,row)))))+'\n')
                max_gn=max(max_gn,float(values[:,-1].max()))
                buf.clear()
                log.flush()
                metrics=evaluate(model,train,val,val_pool,full=step==steps)
                curve.append(dict(step=step,**metrics))
                hashes[step]=checkpoint(folder/f'step{step:04d}.pt',model,opt,step,seed,s,method,schedule_sha,sched['rng_after_sampling'],source_hashes)
                print(s,seed,method,step,round(float(values[-1,0]),6),flush=True)
    jac=jacobian_audit(model,val['T'])
    collapsed=eval_collapse(metrics,jac)
    if steps==cfg['training']['smoke_steps']:
        assert not collapsed and jac['fd_max']<=cfg['evaluation']['smoke']['jacobian_fd_abs'],(method,'smoke numerical gate',collapsed,jac['fd_max'])
    restored=clean_model(kind,n,seed)
    saved=torch.load(folder/f'step{steps:04d}.pt',map_location='cpu',weights_only=True)
    restored.load_state_dict(saved['model'],strict=True)
    assert digest_state(restored.state_dict())==digest_state(model.state_dict())
    assert saved['step']==steps and len(saved['optimizer']['state'])>0
    summary=dict(scene=s,seed=seed,method=method,step=steps,initial_digest=init,schedule_sha256=schedule_sha,
                 checkpoint_hashes=hashes,gradient_probe=grad_probe,max_unclipped_gradient=max_gn,
                 jacobian=jac,collapsed=collapsed,final=metrics,seconds=time.perf_counter()-start,
                 peak_MiB=torch.cuda.max_memory_allocated()/2**20,parameter_counts=model.parameter_counts())
    write(folder/'summary.json',summary)
    write(folder/'validation_curve.json',curve)
    return summary


def work(phase,assigned_scene=None,assigned_seed=None):
    cfg=protocol()
    test=phase=='smoke'
    if not test:
        assert read(OUT/'smoke_report.json')['passed']
    pre=read(OUT/'preflight_audit.json')
    for p,h in pre['source_hashes'].items():
        assert sha(Path(__file__).parent/p)==h,p
    _,idx,_=load_data()
    runs=[]
    for s in (('office_0',) if test else ([assigned_scene] if assigned_scene else cfg['scenes'])):
        train,val=[idx[s,k] for k in ('train','val')]
        pools=window_pool(train,'train')
        val_pool=window_pool(val,'val')
        for seed in ((101,) if test else ([assigned_seed] if assigned_seed else cfg['seeds'])):
            steps=cfg['training']['smoke_steps' if test else 'steps']
            directory=OUT/phase/s/f'seed{seed}'
            directory.mkdir(parents=True,exist_ok=False)
            sched=schedule(pools,seed,s,steps)
            np.savez_compressed(directory/'sample_schedule.npz',**{k:v for k,v in sched.items() if isinstance(v,np.ndarray)})
            write(directory/'sampling_summary.json',{k:dict(count=v.size,unique=len(np.unique(v)),by_slot_shape=v.shape)
                    for k,v in sched.items() if isinstance(v,np.ndarray)})
            write(directory/'sampler_rng.json',sched['rng_after_sampling'])
            results=[one_run(s,seed,m,steps,sched,train,val,pools,val_pool,directory,cfg,pre['source_hashes']) for m in cfg['methods']]
            a,b,c0,c1=results
            assert b['initial_digest']==c0['initial_digest']==c1['initial_digest']
            assert len({x['schedule_sha256'] for x in results})==1
            runs.extend(results)
    if test:
        write(OUT/'smoke_report.json',dict(passed=True,matches='B/C0/C1 starting state and common schedule',results=runs))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=('preflight','smoke','formal'))
    p.add_argument('--scene',choices=('office_0','office_1'))
    p.add_argument('--seed',type=int,choices=(101,202,303))
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    if args.phase=='preflight':
        preflight(protocol())
    else:
        try:
            work(args.phase,args.scene,args.seed)
        except Exception as exc:
            name=f'{args.phase}_stopped_{args.scene or "all"}_{args.seed or "all"}.json'
            write(OUT/name,dict(error=repr(exc),phase=args.phase))
            raise


if __name__=='__main__':
    main()
