#!/usr/bin/env python3
"""Matched single-scene E0/E1/E2, right-local six-DOF camera updates.
RGB-D initialization is explicitly shared and uses noisy train cameras only.
Test cameras/images are accessed only after every method freezes selection.
"""
import argparse,copy,json,math,sys,time,os,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from PIL import Image
from common import ROOT,read_config,write_json,sha,code_hashes
from src.cameras.se3 import se3_exp,se3_log,inverse,update_pose,pose_errors
from src.data.replica_dataset import ReplicaDataset
from src.gs.gaussian_model import GaussianModel
from src.gs.renderer_6dof import render_gaussians
from src.gs.losses import render_loss,psnr,ssim
from src.gs.perceptual import make_lpips

def state_digest(state):
 h=hashlib.sha256()
 for key,tensor in sorted(state.items()):h.update(key.encode());h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()

def atomic_save(path,payload):
 temp=path.with_suffix('.tmp');torch.save(payload,temp);os.replace(temp,path)

def noisy_cameras(gt,cfg):
 generator=torch.Generator(device='cpu').manual_seed(cfg['seed']+1701)
 xi=torch.randn(len(gt),6,generator=generator,dtype=torch.float64)
 xi[:,3:]*=math.radians(cfg['rotation_noise_rms_deg'])/xi[:,3:].square().sum(-1).mean().sqrt()
 # Scale rho to achieve exact empirical physical translation RMS after V(phi) coupling.
 xi[:,:3]*=cfg['translation_noise_rms_m']/xi[:,:3].square().sum(-1).mean().sqrt()
 perturb=se3_exp(xi)
 xi[:,:3]*=cfg['translation_noise_rms_m']/perturb[:,:3,3].square().sum(-1).mean().sqrt()
 return (gt.double().cpu()@se3_exp(xi)).float().to(gt.device),xi

def initialize(dataset,poses,cfg):
 rng=np.random.default_rng(cfg['seed']);xyz=[];colors=[];scales=[];k=dataset.K
 for idx in range(len(dataset)):
  image=dataset.image(idx);depth=dataset.depth(idx);yy,xx=np.meshgrid(np.arange(2,dataset.height,5),np.arange(2,dataset.width,5),indexing='ij');d=depth[yy,xx]
  valid=np.isfinite(d)&(d>.2)&(d<8);xx=xx[valid];yy=yy[valid];d=d[valid]
  pixels=np.stack((xx+.5,yy+.5,np.ones_like(xx)),1);local=(pixels@np.linalg.inv(k).T)*d[:,None]
  t=poses[idx].detach().cpu().numpy();xyz.append(local@t[:3,:3].T+t[:3,3]);colors.append(image[yy,xx]);scales.append(np.repeat((d/k[0,0]*1.3)[:,None],3,axis=1))
 xyz=np.concatenate(xyz);colors=np.concatenate(colors);scales=np.concatenate(scales)
 ids=rng.choice(len(xyz),cfg['gaussian_count'],replace=len(xyz)<cfg['gaussian_count'])
 return GaussianModel(torch.tensor(xyz[ids],device=poses.device,dtype=torch.float32),torch.tensor(colors[ids],device=poses.device),torch.tensor(scales[ids],device=poses.device,dtype=torch.float32))

@torch.no_grad()
def evaluate(model,images,cameras,k,cfg,metric=None,ids=None,example_dir=None):
 rows=[]
 for i in range(len(images)):
  pred=render_gaussians(model.values(),cameras[i],k,cfg['width'],cfg['height'])[0].clamp(0,1);target=images[i:i+1]
  loss,_=render_loss(pred,target,cfg['loss_dssim_weight'])
  row={'frame_id':int(ids[i]) if ids is not None else i,'PSNR':float(psnr(pred,target)),'SSIM':float(ssim(pred,target)),'render_loss':float(loss)}
  if metric is not None:row['LPIPS']=float(metric(pred.permute(0,3,1,2)*2-1,target.permute(0,3,1,2)*2-1).mean())
  rows.append(row)
  if example_dir and i in [0,len(images)//2,len(images)-1]:
   example_dir.mkdir(exist_ok=True);joined=torch.cat((target[0],pred[0]),1).cpu().numpy();Image.fromarray((joined*255).astype(np.uint8)).save(example_dir/f'{i:03d}_target_render.png')
 keys=[x for x in rows[0] if x!='frame_id'];return {'mean':{key:float(np.mean([r[key] for r in rows])) for key in keys},'per_view':rows,'camera_mode':'oracle_camera'}

def checkpoint_payload(model,pose,opt,poseopt,step,cfg,initial_digest,best):
 return {'gaussians':model.state_dict(),'camera_c2w':pose.detach().cpu(),'optimizer_gaussian':opt.state_dict(),
         'optimizer_pose':poseopt.state_dict() if poseopt else None,'step':step,'config':cfg,'initial_gaussian_digest':initial_digest,
         'rng_cpu':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state_all(),'best_val_render_loss':best,
         'camera_update':'right-local Tcurrent@Exp(xi); optimizer moments persist while tangent increments are reset after retraction'}

def retract_pose(pose,initial,delta,cfg):
 with torch.no_grad():
  delta[:,:3]*=cfg['pose_translation_lr'];delta[:,3:]*=cfg['pose_rotation_lr']
  candidate=update_pose(pose,delta);total=se3_log(inverse(initial)@candidate)
  for sl,limit in [(slice(0,3),cfg['pose_max_translation_correction_m']),(slice(3,6),math.radians(cfg['pose_max_rotation_correction_deg']))]:
   norm=total[:,sl].norm(dim=-1,keepdim=True);total[:,sl]*=(limit/norm.clamp_min(limit)).clamp_max(1.)
  pose.copy_(initial@se3_exp(total));delta.zero_()

def run_method(method,initial_state,noisy,gt,images,valimages,valposes,k,cfg,out,smoke=False,pose_constraints=None,resumable=False):
 d=out/method;d.mkdir(exist_ok=resumable)
 model=GaussianModel(initial_state['xyz'],initial_state['color'].sigmoid(),initial_state['log_scale'].exp());model.load_state_dict(initial_state)
 opt=torch.optim.Adam(model.groups(cfg));pose=(gt if method=='E0' else noisy).clone().detach();initial=pose.clone();delta=torch.nn.Parameter(torch.zeros(len(images),6,device=images.device));po=None
 if method=='E2' or pose_constraints is not None:po=torch.optim.Adam([delta],lr=1.)
 best=None if cfg.get('fixed_final') else float('inf');best_step=0;logs=[];start=time.monotonic();digest=state_digest(initial_state);steps=cfg['iterations'];warmup=cfg['warmup'];schedule=np.random.default_rng(cfg.get('photometric_schedule_seed',cfg['seed']+91)).integers(0,len(images),size=steps)
 protocol={'initial_gaussian_digest':digest,'initial_cameras_sha256':state_digest({'camera':initial}),
     'train_schedule_sha256':hashlib.sha256(schedule.tobytes()).hexdigest(),'train_counts':len(images),'val_counts':len(valimages),
     'GT_training_pose_use':'E0 render cameras only; E1/E2 controlled noise generation and final metrics only',
     **({'E2_objective':'configured photometric L1+DSSIM, no GT pose term'}
        if pose_constraints is None else {'objective':pose_constraints.description()}),
     'depth_use':'training RGB-D Gaussian initialization only, shared across methods and mapped by same noisy training cameras',
     'selection':('fixed final step' if cfg.get('fixed_final') else 'minimum frozen GT-camera validation render loss, all test cameras and RGB excluded'),
     'pose_constraints':'norm clipping of accumulated right-local correction relative to noisy initialization; no GT prior',
     'steps':steps,'warmup':warmup,'same_scene_gauge':'un-aligned world-frame pose errors; common scene/pose gauge drift may remain'}
 locked_config={**cfg,'method':method}; latest=d/'resume.pt'; log_path=d/'train.jsonl'
 pose_grad_nonzero=False; first_step=1; prior_seconds=0.
 if resumable and latest.exists():
  if json.loads((d/'config.json').read_text())!=locked_config or json.loads((d/'protocol.json').read_text())!=protocol:
   raise ValueError(f'Resume configuration differs for {d}')
  progress=torch.load(latest,map_location=images.device,weights_only=True)
  model.load_state_dict(progress['gaussians']);opt.load_state_dict(progress['optimizer_gaussian'])
  pose.copy_(progress['camera_c2w'])
  if po:po.load_state_dict(progress['optimizer_pose'])
  torch.set_rng_state(progress['rng_cpu'].cpu());torch.cuda.set_rng_state_all([s.cpu() for s in progress['rng_cuda']])
  best=progress['best_val_render_loss'];best_step=progress['best_step'];first_step=progress['step']+1
  pose_grad_nonzero=progress['pose_gradient_nonzero'];prior_seconds=progress['seconds'];logs=progress['logs']
  log_path.write_text(''.join(json.dumps(row)+'\n' for row in logs))
 else:
  write_json(d/'config.json',locked_config);write_json(d/'protocol.json',protocol)
 with log_path.open('a' if first_step>1 else 'w' if resumable else 'x') as log:
  for step in range(first_step,steps+1):
   idx=int(schedule[step-1]);opt.zero_grad(set_to_none=True)
   if po:po.zero_grad(set_to_none=True)
   cam=update_pose(pose[idx],delta[idx]) if po and step>warmup else pose[idx]
   pred=render_gaussians(model.values(),cam,k,cfg['width'],cfg['height'])[0];loss,parts=render_loss(pred,images[idx:idx+1],cfg['loss_dssim_weight'])
   photo=loss
   if pose_constraints is not None and step>warmup:
    loss,aux=pose_constraints.loss(loss,pose,delta)
   else:aux={}
   if not torch.isfinite(loss):raise RuntimeError(f'Nonfinite loss {method} {step}')
   component_grads={}
   log_step=step==1 or step%cfg.get('log_every',50)==0 or step==steps
   if log_step and po and step>warmup and cfg.get('record_component_pose_gradients'):
    for key,component in {'photo':photo,**aux}.items():
     (g,)=torch.autograd.grad(component,delta,retain_graph=True)
     if not torch.isfinite(g).all():raise ValueError(f'Nonfinite {key} pose gradient')
     component_grads.update({f'{key}_pose_grad_l2':float(g.norm()),f'{key}_pose_grad_t_l2':float(g[:,:3].norm()),
                             f'{key}_pose_grad_r_l2':float(g[:,3:].norm())})
   loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),10.,error_if_nonfinite=cfg.get('check_finite_gradients',False))
   pose_grad_norm=None
   if po and step>warmup:
    assert delta.grad is not None and torch.isfinite(delta.grad).all()
    # Adam normalizes gradients, therefore separate unit-scaled lr is applied after its step.
    pose_grad_nonzero=pose_grad_nonzero or float(delta.grad.abs().sum())>0
    if cfg.get('record_pose_grad_norm'):pose_grad_norm=float(delta.grad.norm())
    po.step()
    retract_pose(pose,initial,delta,cfg)
   opt.step()
   if log_step:
    row={'step':step,'loss':float(loss),'L1':float(parts['l1']),'DSSIM':float(parts['dssim']),'seconds':prior_seconds+time.monotonic()-start,'pose_enabled':bool(po and step>warmup)}
    if cfg.get('record_pose_grad_norm'):row['pose_grad_l2']=pose_grad_norm
    row.update(component_grads)
    if pose_constraints is not None:
     row.update({'photometric_loss':float((1-cfg['loss_dssim_weight'])*parts['l1']+cfg['loss_dssim_weight']*parts['dssim']),
                 **{key:float(value) for key,value in aux.items()},
                 **pose_errors(pose,gt)})
    log.write(json.dumps(row)+'\n');log.flush();logs.append(row)
   if step%cfg['validation_every']==0 or step==steps:
    if cfg.get('fixed_final'):
     score=None
     if step==steps:
      best_step=step;atomic_save(d/f'checkpoint_{step:06d}.pt',checkpoint_payload(model,pose,opt,po,step,cfg,digest,None))
    else:
     val=evaluate(model,valimages,valposes,k,cfg);score=val['mean']['render_loss']
     if score<best:
      best=score;best_step=step;atomic_save(d/f'checkpoint_{step:06d}.pt',checkpoint_payload(model,pose,opt,po,step,cfg,digest,best));write_json(d/f'validation_{step:06d}.json',val)
    if resumable:
     progress=checkpoint_payload(model,pose,opt,po,step,cfg,digest,best)
     atomic_save(latest,{**progress,'best_step':best_step,'pose_gradient_nonzero':pose_grad_nonzero,
                         'seconds':prior_seconds+time.monotonic()-start,'logs':logs})
    print(json.dumps({'method':method,'step':step,'train_loss':float(loss),'val_loss':score,'best_step':best_step}),flush=True)
 atomic_save(d/'final.pt',checkpoint_payload(model,pose,opt,po,steps,cfg,digest,best))
 payload=torch.load(d/f'checkpoint_{best_step:06d}.pt',map_location=images.device,weights_only=False);model.load_state_dict(payload['gaussians']);selected=payload['camera_c2w'].to(images.device)
 initial_err=pose_errors(initial,gt);selected_err=pose_errors(selected,gt);final_err=pose_errors(pose,gt)
 result={'method':method,'selected_step':best_step,'iterations':steps,'best_validation_render_loss':best,'initial_pose_errors':initial_err,'selected_pose_errors':selected_err,'final_pose_errors':final_err,'seconds':prior_seconds+time.monotonic()-start,'pose_gradient_nonzero':pose_grad_nonzero,'nan_or_inf':False,'checkpoint':str((d/f'checkpoint_{best_step:06d}.pt').relative_to(ROOT)),'checkpoint_sha256':sha(d/f'checkpoint_{best_step:06d}.pt'),'initial_gaussian_digest':digest,'test_used_for_selection':False,'smoke':smoke}
 write_json(d/'training_summary.json',result)
 return model,result

def main():
 p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');args=p.parse_args();cfg=read_config();assert torch.cuda.is_available();torch.set_num_threads(4);torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed']);device='cuda'
 out=ROOT/cfg['output_dir']/('smoke_v1' if args.smoke else 'pilot_seed0_v1');out.mkdir(exist_ok=False)
 for name in ['se3','renderer','dataset_audit','camera_clearance']:
  audit=json.loads((ROOT/cfg['output_dir']/f'validation/{name}.json').read_text());assert audit['passed'],name
 if not args.smoke:assert json.loads((ROOT/cfg['output_dir']/'smoke_v1/summary.json').read_text())['passed']
 if args.smoke:cfg={**cfg,'iterations':60,'warmup':15,'validation_every':30,'gaussian_count':3000}
 write_json(out/'frozen_config.json',cfg);write_json(out/'code_sha256_before.json',code_hashes())
 dataset=ReplicaDataset(ROOT/cfg['dataset_dir'],'train');val=ReplicaDataset(ROOT/cfg['dataset_dir'],'val');images,gt=dataset.tensors(device);valimages,valposes=val.tensors(device);k=torch.tensor(dataset.K,device=device)
 if args.smoke:images=images[:8];gt=gt[:8];valimages=valimages[:3];valposes=valposes[:3]
 noisy,xi=noisy_cameras(gt,cfg);noise_metrics=pose_errors(noisy,gt);write_json(out/'noise.json',{'distribution':'independent isotropic Gaussian rho and phi in se3; per-block empirical RMS rescaling; physical translation post-V rescaled to target RMS; rotation exp-map, not Euler noise','xi_rho_phi':xi.tolist(),'metrics':noise_metrics,'seed':cfg['seed']+1701,'right_local':True})
 noisy_cpu=noisy.detach().cpu();atomic_save(out/'noisy_train_cameras.pt',{'T_c2w':noisy_cpu,'train_frame_ids':[f['frame_id'] for f in dataset.frames[:len(images)]]})
 # Shared initializer receives the exact same train subset and E1 noisy poses in every method.
 init_dataset=dataset
 if args.smoke:
  init_dataset=copy.copy(dataset);init_dataset.frames=dataset.frames[:len(images)]
 initializer=initialize(init_dataset,noisy,cfg);initial_state={n:v.detach().clone() for n,v in initializer.state_dict().items()};atomic_save(out/'initial_gaussians.pt',initial_state)
 metric,metric_provenance=make_lpips(device);write_json(out/'lpips_provenance.json',metric_provenance)
 models={};results={}
 for method in ['E0','E1','E2']:
  model,result=run_method(method,initial_state,noisy,gt,images,valimages,valposes,k,cfg,out,args.smoke);models[method]=model;results[method]=result
 # Only here instantiate/read test data for final oracle_camera reporting.
 test=ReplicaDataset(ROOT/cfg['dataset_dir'],'test');testimages,testposes=test.tensors(device)
 if args.smoke:testimages=testimages[:3];testposes=testposes[:3]
 for method in ['E0','E1','E2']:
  evaluation=evaluate(models[method],testimages,testposes,k,cfg,metric,[f['frame_id'] for f in test.frames],out/method/'examples')
  write_json(out/method/'oracle_camera_test.json',evaluation);results[method]['oracle_camera']=evaluation['mean'];write_json(out/method/'summary.json',results[method])
 # No quality gain is required for a successful execution smoke; pilot quality is reported honestly.
 passed=all(not r['nan_or_inf'] for r in results.values()) and results['E2']['pose_gradient_nonzero']
 report={'passed':passed,'kind':'smoke' if args.smoke else 'formal_single_scene_single_seed_pilot','scene':cfg['scene'],'seed':cfg['seed'],'train_val_test_counts':[len(images),len(valimages),len(testimages)],'methods':results,'noise_metrics':noise_metrics,'GPU':torch.cuda.get_device_name(0),'torch':torch.__version__,'gsplat':'1.4.0','test_camera_mode':'oracle_camera','estimated_camera_evaluation':False,'test_used_for_training_or_selection':False,'identical_initial_gaussians':len({r['initial_gaussian_digest'] for r in results.values()})==1,'code_changed_during_run':code_hashes()!=json.loads((out/'code_sha256_before.json').read_text()),'scope':'controlled-noisy-initialization six-DOF pose correction with shared RGB-D scene initialization, no Deep Lie or Pose Encoder'}
 write_json(out/'summary.json',report);print(json.dumps(report,indent=2));assert passed
if __name__=='__main__':main()
