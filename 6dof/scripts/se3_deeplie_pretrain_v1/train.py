import argparse,json,time,copy,hashlib
import torch,numpy as np
from src.se3_deeplie_pretrain_v1.common import *
from src.se3_deeplie_pretrain_v1.model import *
from src.se3_deeplie_pretrain_v1.metrics import *

def schedule(data,seed,cfg):
 pools=[];offset=0;T=[]
 for scene,x in data['train'].items():
  T.append(x['pair_T'])
  for scale in range(3):
   for typ in range(4):pools.append(torch.where((x['scale']==scale)&(x['type']==typ))[0].numpy()+offset)
  offset+=len(x['pair_T'])
 rng=np.random.default_rng(seed+cfg['sampling']['seed']);arr=np.stack([np.concatenate([rng.choice(p,4,replace=True) for p in pools])[rng.permutation(96)] for _ in range(cfg['steps'])]);return torch.cat(T).float(),arr

def main():
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);a=p.parse_args();cfg=config();assert a.seed in cfg['seeds'];assert torch.cuda.is_available();torch.set_num_threads(4);torch.manual_seed(a.seed);data=torch.load(OUT/'frozen_data.pt',weights_only=False);freeze=json.loads((OUT/'protocol_freeze.json').read_text());assert sha(ROOT/'configs/se3_deeplie_pretrain_v1/protocol.json')==freeze['config_sha256'];assert sha(OUT/'frozen_data.pt')==freeze['data_sha256'];assert json.loads((OUT/'preflight_checks.json').read_text())['passed'];out=OUT/f'seed{a.seed}';out.mkdir(exist_ok=False)
 allpairs,ids=schedule(data,a.seed,cfg);torch.save({'sample_indices':torch.tensor(ids),'training_pool_sha256':td(allpairs)},out/'training_schedule.pt');schedulehash=hashlib.sha256(ids.tobytes()).hexdigest();allpairs=allpairs.cuda();normal=data['normalization'];base=PoseRepresentation('B',**normal,width=cfg['model']['width'],latent_dim=cfg['model']['latent_dim']);initial=copy.deepcopy(base.state_dict());init_digest=state_digest(base);sourcehash={str(p.relative_to(ROOT)):sha(p) for folder in [ROOT/'src/se3_deeplie_pretrain_v1',ROOT/'scripts/se3_deeplie_pretrain_v1'] for p in folder.rglob('*.py')};write_json(out/'source_sha256.json',sourcehash);write_json(out/'config.json',{**cfg,'seed':a.seed,'schedule_sha256':schedulehash,'B_C_initial_digest':init_digest,'normalization':{'center':normal['center'].tolist(),'scale':float(normal['scale'])}})
 summaries={}
 for kind in ['A','B','C']:
  d=out/kind;d.mkdir(exist_ok=False);torch.manual_seed(a.seed);model=PoseRepresentation(kind,**normal,width=cfg['model']['width'],latent_dim=16)
  if kind=='A':model.decoder.load_state_dict(base.decoder.state_dict())
  else:model.load_state_dict(initial)
  model=model.cuda();opt=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate']);best=float('inf');beststep=0;logs=[];valcurve=[];start=time.monotonic();torch.cuda.reset_peak_memory_stats();maxgn=0;clipcount=0
  def save(path,step,score):
   torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'kind':kind,'seed':a.seed,'step':step,'validation_selection_loss':score,'config':cfg,'normalization':normal,'data_sha256':freeze['data_sha256'],'schedule_sha256':schedulehash,'initialization_digest':init_digest if kind!='A' else 'analytic encoder with B/C-matched decoder'},path)
  with (d/'training.jsonl').open('x') as log:
   for step in range(1,cfg['steps']+1):
    batch=allpairs[torch.as_tensor(ids[step-1],device='cuda')];opt.zero_grad(set_to_none=True);loss,parts=representation_loss(model,batch[:,0],batch[:,1],cfg['loss_weights'],cfg['variance_floor']);assert torch.isfinite(loss),f'{kind} {step} loss';loss.backward();grads=[p.grad for p in model.parameters() if p.grad is not None];assert all(torch.isfinite(g).all() for g in grads),f'{kind} {step} grads';gn=float(torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip_norm']));maxgn=max(gn,maxgn);clipcount+=gn>cfg['gradient_clip_norm'];opt.step()
    if step==1 or step%cfg['log_every']==0:
     row={'step':step,'total_loss':float(loss),'gradient_norm':gn,'seconds':time.monotonic()-start,**{k:float(v) for k,v in parts.items()}};logs.append(row);log.write(json.dumps(row)+'\n');log.flush()
    if step%cfg['validation_every']==0:
     score,scene_scores=selection_loss(model,data['val'],'cuda');valcurve.append({'step':step,'selection_loss':score,'per_scene':scene_scores});write_json(d/'validation_curve.json',valcurve)
     if score<best:best=score;beststep=step;save(d/'best.pt',step,score)
     print(json.dumps({'seed':a.seed,'kind':kind,'step':step,'train_loss':float(loss),'validation':score,'beststep':beststep}),flush=True)
  save(d/'final.pt',cfg['steps'],valcurve[-1]['selection_loss']);trainseconds=time.monotonic()-start;trainpeak=torch.cuda.max_memory_allocated()/2**20;payload=torch.load(d/'best.pt',map_location='cuda',weights_only=False);model.load_state_dict(payload['model']);cal=fit_train_calibrators(model,data,'cuda');torch.save(cal,d/'train_only_calibrators.pt');val={scene:evaluate_scene(model,x,cal,'cuda') for scene,x in data['val'].items()};write_json(d/'validation_metrics.json',val);grad={scene:gradient_audit(model,x,'cuda') for scene,x in data['val'].items()};write_json(d/'gradient_audit.json',grad)
  # Check exact checkpoint reload and current inference with the same random query poses.
  query=torch.cat([x['poses'][:4] for x in data['val'].values()]).float().cuda();restored=PoseRepresentation(kind,**normal,width=cfg['model']['width'],latent_dim=16).cuda();restored.load_state_dict(payload['model'])
  with torch.no_grad():reloaderr=float((model(query)-restored(query)).abs().max())
  collapse={scene:bool(v['latent_total_variance']<1e-4 or v['latent_effective_rank']<2 or grad[scene]['median_local_rank']<6) for scene,v in val.items()};curve=np.array([r['selection_loss'] for r in valcurve]);late_relative=float((curve[-5:].mean()-curve[-10:-5].mean())/max(curve[-10:-5].mean(),1e-12));summary={'seed':a.seed,'kind':kind,'steps':cfg['steps'],'selected_step':beststep,'best_validation_selection_loss':best,'final_validation_selection_loss':float(curve[-1]),'validation_last1250_vs_previous1250_relative_change':late_relative,'stationary_below_1pct_late_change':abs(late_relative)<.01,'train_seconds_including_selection':trainseconds,'training_peak_allocated_MiB':trainpeak,'parameter_counts':model.parameter_counts(),'gradient_clip_steps':int(clipcount),'max_gradient_norm':maxgn,'nonfinite_loss_or_gradient':False,'collapse_per_scene':collapse,'all_gradient_checks_pass':all(x['passed'] for x in grad.values()),'checkpoint_reload_max_abs':reloaderr,'checkpoint_sha256':sha(d/'best.pt'),'schedule_sha256':schedulehash,'initial_digest':init_digest if kind!='A' else 'analytic encoder; matched decoder initialization','test_evaluated':False,'extra_C_supervision':'equivariance only; no extra samples/steps','convergence_note':'Late validation trend, not a claim of optimizer stationarity; selected and final both retained'};write_json(d/'summary.json',summary);summaries[kind]=summary;del model,opt,restored
 write_json(out/'training_summary.json',summaries);print('SEED_COMPLETE',a.seed,flush=True)
if __name__=='__main__':main()
