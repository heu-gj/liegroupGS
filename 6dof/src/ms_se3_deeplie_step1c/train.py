"""Fixed-budget paired training; no test set access in this module."""
import argparse,json,math,time,traceback,os,copy
from pathlib import Path
import torch
from .common import setup,config,OUT,CODE,ROOT,write,save,sha,thash,check_lock,peak_mb,stamp
from .model import Predictor
from .losses import Aggregation
from .data import generate,ID_GROUPS,load,persist,leakage_report
from .metrics import residual,evaluate

def batches(seed,n,steps,batch):return torch.randint(0,n,(steps,batch),generator=torch.Generator().manual_seed(seed+100000))

def train_one(cfg,name,seed,train,val,folder,steps,batchsize,tiny=False):
    folder.mkdir(parents=True,exist_ok=False);model=Predictor(cfg,seed);lossfn=Aggregation(name,cfg)
    oc=cfg['optimizer'];opt=torch.optim.Adam(model.parameters(),lr=oc['lr'],betas=tuple(oc['betas']),eps=oc['eps'],weight_decay=oc['weight_decay'])
    bs=batches(seed,len(train['target']),steps,batchsize);save(folder/'batch_indices.pt',bs)
    init=model.signature();save(folder/'initial_state.pt',model.state_dict())
    write(folder/'launch.json',dict(model=name,seed=seed,steps=steps,batch=batchsize,initial_signature=init,
        batch_sha256=thash(bs),parameters=model.count(),linear_MACs=model.linear_MACs(),
        train_feature_sha256=train['generation']['feature_tensor_sha256'],val_feature_sha256=val['generation']['feature_tensor_sha256'],
        config_sha256=sha(CODE/'config_v1.json'),start=stamp(),torch=torch.__version__,device='cpu',dtype='float64'))
    initial,_,_=evaluate(model,val);best=initial['ID_macro']['joint'];best_step=0;best_state=copy.deepcopy(model.state_dict());best_metric=initial
    valrows=[dict(step=0,metrics=initial)];times=[];nonfinite=0;maxgrad=0.;clips=0;start=time.perf_counter()
    with (folder/'steps.jsonl').open('x',buffering=1) as log:
        for step in range(1,steps+1):
            st=time.perf_counter();lr=oc['final_lr']+.5*(oc['lr']-oc['final_lr'])*(1+math.cos(math.pi*(step-1)/max(steps-1,1)))
            for pg in opt.param_groups:pg['lr']=lr
            ix=bs[step-1];opt.zero_grad(set_to_none=True)
            pred=model(train['features'][ix],train['observations'][ix,0]);xi=residual(train['target'][ix],pred)
            loss=lossfn(xi).mean()
            if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
            loss.backward()
            if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()):raise FloatingPointError('nonfinite gradient')
            gn=float(torch.nn.utils.clip_grad_norm_(model.parameters(),oc['clip_gradient_norm'],error_if_nonfinite=True))
            maxgrad=max(maxgrad,gn);clips+=gn>oc['clip_gradient_norm']
            if gn>cfg['stopping']['preclip_gradient_norm_max']:raise FloatingPointError('preclip gradient threshold')
            opt.step();spd=lossfn.check_spd()
            maxp=max(float(p.detach().abs().max()) for p in model.parameters())
            if not all(torch.isfinite(p).all() for p in model.parameters()) or maxp>cfg['stopping']['parameter_abs_max']:raise FloatingPointError('parameter invalid')
            dt=time.perf_counter()-st;times.append(dt)
            row=dict(step=step,loss=float(loss.detach()),lr=lr,preclip_gradient_norm=gn,clipped=gn>oc['clip_gradient_norm'],
                     seconds=dt,peak_RSS_MB=peak_mb(),max_parameter_abs=maxp,SPD_eigen_min=1.,SPD_eigen_max=1.,SPD_condition=1.,nonfinite=0)
            log.write(json.dumps(row,allow_nan=False)+'\n')
            every=cfg['train']['validation_every'] if not tiny else 30
            if step%every==0 or step==steps:
                met,_,_=evaluate(model,val);v=met['ID_macro']['joint'];valrows.append(dict(step=step,metrics=met))
                if v<best:best=v;best_step=step;best_state=copy.deepcopy(model.state_dict());best_metric=met
                print('TRAIN',name,seed,step,'val_joint',round(v,6),'best_step',best_step,flush=True)
            if step%cfg['train']['checkpoint_every']==0 or step==steps:
                save(folder/f'checkpoint_{step:04d}.pt',dict(model=model.state_dict(),optimizer=opt.state_dict(),step=step,
                   model_name=name,seed=seed,lr=lr,config=cfg,batch_sha256=thash(bs),train_generation=train['generation'],
                   validation_best_step=best_step,validation_best_joint=best))
    total=time.perf_counter()-start
    save(folder/'selected.pt',dict(model=best_state,step=best_step,model_name=name,seed=seed,criterion='validation macro mean joint',config=cfg))
    write(folder/'validation.json',dict(rows=valrows,selection_step=best_step,criterion='validation ID macro mean joint; earliest tie'))
    summary=dict(model=name,seed=seed,completed_steps=steps,parameters=model.count(),linear_MACs=model.linear_MACs(),
       initial_validation=initial,selected_validation=best_metric,selected_step=best_step,total_training_wall_seconds=total,
       optimizer_step_seconds_mean=sum(times)/len(times),optimizer_step_seconds_median=float(torch.tensor(times).median()),
       peak_RSS_MB=peak_mb(),maximum_gradient_norm=maxgrad,clipped_steps=clips,nonfinite=nonfinite,SPD=spd,
       initial_signature=init,batch_sha256=thash(bs),selected_checkpoint_sha256=sha(folder/'selected.pt'))
    write(folder/'summary.json',summary);return summary

def tiny(cfg):
    assert json.loads((OUT/'phase1_unit_tests.json').read_text())['passed']
    tc=cfg['learnability'];folder=OUT/'learnability_v1';folder.mkdir(exist_ok=False)
    tr=generate(cfg,ID_GROUPS,tc['train_per_group'],cfg['data']['tiny_train_seed'],'tiny_train')
    va=generate(cfg,ID_GROUPS,tc['val_per_group'],cfg['data']['tiny_val_seed'],'tiny_val')
    persist(folder/'datasets','train',tr);persist(folder/'datasets','val',va);write(folder/'leakage.json',leakage_report(dict(train=tr,val=va)))
    rows=[]
    for name in cfg['models']:
        row=train_one(cfg,name,tc['seed'],tr,va,folder/name,tc['steps'],tc['batch_size'],tiny=True)
        initial=row['initial_validation']['ID_macro'];after=row['selected_validation']['ID_macro']
        gain=1-after['joint']/initial['joint'];components={k:after[k]/initial[k]-1 for k in ['rotation_deg','translation_m']}
        rows.append(dict(model=name,joint_reduction=gain,component_regression=components,
            passed=gain>=tc['minimum_joint_reduction'] and max(components.values())<=tc['maximum_component_regression']))
    result=dict(passed=all(r['passed'] for r in rows),rows=rows,no_winner_selected=True,protocol_changed=False)
    write(folder/'result.json',result);print('LEARNABILITY',json.dumps(result),flush=True)
    if not result['passed']:raise RuntimeError('Learnability failed; no formal comparison')

def main():
    a=argparse.ArgumentParser();a.add_argument('phase',choices=['tiny','formal']);a.add_argument('--model',choices=['D','control']);a.add_argument('--seed',type=int);args=a.parse_args()
    setup(args.seed or 0);check_lock();cfg=config()
    try:
        if args.phase=='tiny':tiny(cfg)
        else:
            assert json.loads((OUT/'learnability_v1/result.json').read_text())['passed']
            assert args.model in cfg['models'] and args.seed in cfg['seeds']
            assert (OUT/'pretraining_source_lock.json').exists()
            lock=json.loads((OUT/'pretraining_source_lock.json').read_text())
            assert all(sha(ROOT/p)==s for p,s in lock['files'].items()),'Training source changed after freeze'
            tr=load(OUT/'datasets/train.pt');va=load(OUT/'datasets/val.pt');tc=cfg['train']
            train_one(cfg,args.model,args.seed,tr,va,OUT/'formal'/f'seed_{args.seed}'/args.model,tc['steps'],tc['batch_size'])
    except Exception as e:
        p=OUT/('failure_'+args.phase+'_'+str(args.model)+'_'+str(args.seed)+'.json')
        write(p,dict(error=repr(e),traceback=traceback.format_exc(),**stamp()));raise
if __name__=='__main__':main()
