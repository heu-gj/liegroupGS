"""Fixed 600-step A/B/C; test split unavailable to training/weight code."""
import argparse,time,copy,traceback
from .common import *
from .gradients import *
STEPS=[0,60,150,300,450,600]

def snapshot(m,agg,tr,weights,step,seed,group,prefix):
    start=time.perf_counter();J,terms,xi=per_sample(m,agg,tr)
    w=weights['weights'];labels=weights['labels'];active=w if group=='B' else torch.ones_like(w)
    met,_,_=evaluate(m,tr,agg)
    e=exposure(J,terms,xi,labels,active)
    e['balanced_weight_reference_only']=exposure(J,terms,xi,labels,w)
    e.update(seed=seed,group=group,step=step,train_metrics=met,
        weight_interpretation='actual objective weights B, ones A/C; balanced_weight_reference_only is a read-only comparison on all models')
    e['callback_seconds']=time.perf_counter()-start
    write(prefix+f'/diagnostics/step_{step:04d}.json',e)
    if step in [0,600]:save(prefix+f'/diagnostics/raw_{step:04d}.pt',dict(gradients=J,terms=terms,xi=xi,labels=labels,actual_weights=active))
    return e

def cpu_state(m):return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--group',choices=['A','B','C'],required=True);args=p.parse_args()
    device=setup(gpu=True);check=gpu_check();seed,group=args.seed,args.group;assert seed in CFG['seeds']
    assert read(OUT/'smoke_test_report.json')['passed']
    for name in ['pretraining_design_lock.json','source_lock.json']:
        lock=read(OUT/name);assert all(sha(ROOT/p)==h for p,h in lock['files'].items()),name
    prefix=f'formal/seed_{seed}/{group}';(OUT/prefix).mkdir(parents=True,exist_ok=False)
    m=init_model(seed,group,device);agg=Aggregation('control' if group=='C' else 'D',CFG).to(device);tr=tensor_data('train',device);va=tensor_data('val',device)
    wt=load(OUT/f'weights/seed_{seed}.pt');weights=wt['weights'].to(device) if group=='B' else torch.ones(len(tr['target']),device=device)
    oldname='control' if group=='C' else 'D';bs=load(HIST/f'formal/seed_{seed}/{oldname}/batch_indices.pt')
    oc=CFG['optimizer'];tc=CFG['train'];opt=torch.optim.Adam(m.parameters(),lr=oc['lr'],betas=tuple(oc['betas']),eps=oc['eps'],weight_decay=oc['weight_decay'],foreach=False)
    init=cpu_state(m);save(prefix+'/initial_state.pt',init);save(prefix+'/batch_indices.pt',bs)
    write(prefix+'/config.json',dict(history=CFG,seed=seed,group=group,weights_path=str(OUT/f'weights/seed_{seed}.pt'),weights_applied=group=='B',physical_GPU=1,foreach=False))
    write(prefix+'/launch.json',dict(seed=seed,group=group,gpu_check=check,parameters=m.count(),initial_signature={k:thash(v) for k,v in init.items()},
        batch_sha256=thash(bs),data_sha256=tr['generation'],weights_sha256=sha(OUT/f'weights/seed_{seed}.pt'),source_lock_sha256=sha(OUT/'source_lock.json')))
    initial,_,_=evaluate(m,va,agg);best=initial['geometry']['ID_macro']['joint'];beststep=0;beststate=init;bestopt=copy.deepcopy(opt.state_dict())
    vs=[dict(step=0,metrics=initial)];diagnostics=[];times=[];clipcount=0;maxgn=0.;callbacks=0.;validtime=0.;cptime=0.;train_wall=time.perf_counter()
    diagnostics.append(snapshot(m,agg,tr,wt,0,seed,group,prefix));callbacks+=diagnostics[-1]['callback_seconds']
    peakallocated=0;peakreserved=0
    with (OUT/prefix/'steps.jsonl').open('x',buffering=1) as log:
        for step in range(1,tc['steps']+1):
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
            lr=oc['final_lr']+.5*(oc['lr']-oc['final_lr'])*(1+math.cos(math.pi*(step-1)/(tc['steps']-1)))
            for pg in opt.param_groups:pg['lr']=lr
            ix=bs[step-1].to(device);opt.zero_grad(set_to_none=True)
            vals=agg(residual(tr['target'][ix],m(tr['features'][ix],tr['observations'][ix,0])))
            loss=(weights[ix]*vals).mean()
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
            loss.backward()
            if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()):raise FloatingPointError('Nonfinite gradient')
            gn=float(torch.nn.utils.clip_grad_norm_(m.parameters(),oc['clip_gradient_norm'],error_if_nonfinite=True))
            if gn>CFG['stopping']['preclip_gradient_norm_max']:raise FloatingPointError('Gradient threshold')
            opt.step();clipcount+=gn>10;maxgn=max(maxgn,gn)
            maxp=max(float(p.detach().abs().max()) for p in m.parameters())
            assert all(torch.isfinite(p).all() for p in m.parameters()) and maxp<1e4
            # Check actual frozen buffers on current device; do not call CPU-only historic guard.
            assert torch.equal(agg.W,torch.eye(6,device=device)) and len(list(agg.parameters()))==0
            torch.cuda.synchronize();dt=time.perf_counter()-start;times.append(dt)
            allocated=torch.cuda.max_memory_allocated();reserved=torch.cuda.max_memory_reserved();peakallocated=max(peakallocated,allocated);peakreserved=max(peakreserved,reserved)
            log.write(json.dumps(dict(step=step,weighted_training_loss=float(loss),natural_batch_loss=float(vals.mean()),lr=lr,
                gradient_norm_preclip=gn,clipped=gn>10,seconds_synchronized=dt,allocated_peak_bytes=allocated,reserved_peak_bytes=reserved,
                batch_weight_mean=float(weights[ix].mean()),parameter_abs_max=maxp,nonfinite=0,SPD_min=1.,SPD_max=1.))+'\n')
            if step%tc['validation_every']==0:
                start=time.perf_counter();met,_,_=evaluate(m,va,agg);vs.append(dict(step=step,metrics=met));v=met['geometry']['ID_macro']['joint']
                if v<best:best=v;beststep=step;beststate=cpu_state(m);bestopt=copy.deepcopy(opt.state_dict())
                validtime+=time.perf_counter()-start
                print('TRAIN',seed,group,step,'natural_val_joint',round(v,7),'best',beststep,flush=True)
            if step in STEPS:
                diagnostics.append(snapshot(m,agg,tr,wt,step,seed,group,prefix));callbacks+=diagnostics[-1]['callback_seconds']
            if step in set(STEPS[1:])|set(range(100,601,100)):
                start=time.perf_counter();save(prefix+f'/checkpoint_{step:04d}.pt',dict(model=cpu_state(m),optimizer=opt.state_dict(),step=step,seed=seed,group=group,
                    config=CFG,weights_sha256=sha(OUT/f'weights/seed_{seed}.pt'),batch_sha256=thash(bs),current_best_step=beststep));cptime+=time.perf_counter()-start
    total=time.perf_counter()-train_wall
    save(prefix+'/selected.pt',dict(model=beststate,optimizer=bestopt,step=beststep,seed=seed,group=group,config=CFG,selection='natural validation geometry ID macro joint'))
    write(prefix+'/validation.json',dict(rows=vs,selected_step=beststep,natural_unweighted=True))
    write(prefix+'/summary.json',dict(seed=seed,group=group,completed_steps=tc['steps'],parameters=m.count(),selected_step=beststep,
        best_validation_joint=best,synchronized_optimizer_seconds=sum(times),mean_step_seconds=sum(times)/len(times),
        training_wall_seconds=total,diagnostics_callback_seconds=callbacks,validation_seconds=validtime,checkpoint_seconds=cptime,
        historical_comparable_seconds=total-callbacks,maximum_gradient_norm=maxgn,clipped_steps=clipcount,
        peak_training_allocated_bytes=peakallocated,peak_training_reserved_bytes=peakreserved,process_peak_RSS_MB=peak_mb(),
        nonfinite_count=0,physical_GPU=1,initial_signature={k:thash(v) for k,v in init.items()},batch_sha256=thash(bs),loss_parameters=0,
        diagnostic_steps=[r['step'] for r in diagnostics],selected_checkpoint_sha256=sha(OUT/prefix/'selected.pt')))
    print('COMPLETE',seed,group,flush=True)
if __name__=='__main__':
    try:main()
    except Exception as e:
        import traceback
        args=' '.join(__import__('sys').argv[1:]).replace(' ','_').replace('/','_')
        write('failures/train_'+args+'.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
