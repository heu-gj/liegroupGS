"""Training smoke runs are isolated; formal re-loads historical initial states."""
import inspect,time
from .common import *
from .gradients import *

def main():
    device=setup(gpu=True);check=gpu_check();write('gpu_preflight.json',check)
    group_errors=[]
    for x in [torch.zeros(6),torch.ones(6)*1e-9,torch.tensor([math.pi-1e-4,0.,0.,.4,-.2,.1]),torch.tensor([.3,-.2,.4,.5,-.1,.2])]:
        x=x.to(device);T=se3_exp(x)
        from ms_se3_deeplie_v1.se3_ops import hat6
        err=max(float((T-torch.matrix_exp(hat6(x))).abs().max()),float((se3_exp(se3_log(T))-T).abs().max()),float((T@inverse(T)-torch.eye(4,device=device)).abs().max()))
        assert err<1e-9;group_errors.append(err)
    assert read(OUT/'balancing_weight_audit.json')['passed']
    lock=read(OUT/'pretraining_design_lock.json');assert all(sha(ROOT/p)==s for p,s in lock['files'].items())
    tr=tensor_data('train',device);va=tensor_data('val',device);rows=[];batchcheck=[];fd=[]
    # Evaluation accepts no sample-weight argument, including OOD paths.
    assert 'weight' not in str(inspect.signature(evaluate))
    for seed in CFG['seeds']:
        weights=load(OUT/f'weights/seed_{seed}.pt');w=weights['weights'].to(device);lab=weights['labels']
        mA=init_model(seed,'A',device);mB=init_model(seed,'B',device)
        assert all(torch.equal(v,mB.state_dict()[k]) for k,v in mA.state_dict().items())
        bs=load(HIST/f'formal/seed_{seed}/D/batch_indices.pt');cbs=load(HIST/f'formal/seed_{seed}/control/batch_indices.pt');assert torch.equal(bs,cbs)
        ix=torch.tensor([int(torch.where(lab==k)[0][0]) for k in range(3)],device=device)
        with torch.no_grad():assert torch.equal(mA(tr['features'][ix],tr['observations'][ix,0]),mB(tr['features'][ix],tr['observations'][ix,0]))
        cpu=init_model(seed,'A');a=Aggregation('D',CFG).to(device);cpua=Aggregation('D',CFG)
        pcpu=cpu(tr['features'][ix].cpu(),tr['observations'][ix,0].cpu());pgpu=mA(tr['features'][ix],tr['observations'][ix,0])
        assert torch.allclose(pcpu,pgpu.cpu(),atol=1e-12,rtol=1e-12)
        raw=mA.net(tr['features'][ix]).detach().requires_grad_(True)
        def f(c):return (w[ix]*a(residual(tr['target'][ix],tr['observations'][ix,0]@se3_exp(c*mA.D)))).mean()
        j=torch.autograd.functional.jacobian(f,raw);eps=1e-5;err=0.
        for i in range(3):
            for k in range(6):
                e=torch.zeros_like(raw);e[i,k]=eps;num=(f(raw+e)-f(raw-e))/(2*eps);error=abs(float(num-j[i,k]));err=max(err,error)
                assert error<2e-6+2e-4*abs(float(j[i,k]))
        fd.append(dict(seed=seed,FD_max_abs_error=err,nonuniform_weights=val(w[ix]),full_shared_grad_check_max_error=check_exact(mA,a,tr)))
        natural,_,_=evaluate(mB,va,a);manual=float(a(residual(va['target'],predict(mB,va))).mean());assert abs(natural['unweighted_loss_mean']-manual)<1e-12
        for group in ['A','B','C']:
            m=init_model(seed,group,device);agg=Aggregation('control' if group=='C' else 'D',CFG).to(device)
            opt=torch.optim.Adam(m.parameters(),lr=CFG['optimizer']['lr'],betas=tuple(CFG['optimizer']['betas']),eps=CFG['optimizer']['eps'],foreach=False)
            sw=w if group=='B' else torch.ones(len(w),device=device);losses=[]
            for step in range(3):
                oc=CFG['optimizer'];lr=oc['final_lr']+.5*(oc['lr']-oc['final_lr'])*(1+math.cos(math.pi*step/599))
                for pg in opt.param_groups:pg['lr']=lr
                indices=bs[step].to(device);opt.zero_grad(set_to_none=True)
                loss=(agg(residual(tr['target'][indices],m(tr['features'][indices],tr['observations'][indices,0])))*sw[indices]).mean()
                assert torch.isfinite(loss);loss.backward()
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
                gn=torch.nn.utils.clip_grad_norm_(m.parameters(),10.,error_if_nonfinite=True);opt.step();losses.append(float(loss))
            prefix=f'smoke/seed_{seed}/{group}';save(prefix+'/after3.pt',dict(model={k:v.cpu() for k,v in m.state_dict().items()},optimizer=opt.state_dict(),step=3))
            recovered,obj=init_model(seed,group,device),load(OUT/(prefix+'/after3.pt'));recovered.load_state_dict(obj['model'])
            assert all(torch.equal(v,recovered.state_dict()[k]) for k,v in m.state_dict().items())
            assert m.count()==2054 and len(list(agg.parameters()))==0
            rows.append(dict(seed=seed,group=group,steps=3,losses=losses,finite=True,checkpoint_roundtrip_exact=True,parameters=2054,last_grad_norm=float(gn)))
        batchcheck.append(dict(seed=seed,initial_tensors_exact=True,initial_forward_exact=True,batch_indices_equal=True,batch_sha256=thash(bs),natural_validation_unweighted=True))
    write('smoke_test_report.json',dict(passed=True,rows=rows,paired_checks=batchcheck,weighted_loss_FD=fd,
        total_optimizer_steps=27,GPU_SE3_group_max_error=max(group_errors),OOD_evaluation_unweighted_by_interface=True,OOD_data_not_loaded=True,no_test_or_OOD_labels_used_for_weights=True,
        formal_will_reload_history_initial_checkpoint=True,dtype='float64',device=str(device),physical_device=1))
    print('SMOKE_PASS 27 isolated updates',flush=True)
if __name__=='__main__':main()
