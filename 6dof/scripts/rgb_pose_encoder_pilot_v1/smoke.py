"""Engineering and eight-image TRAIN overfit gate before formal pilot."""
import json,math,time,copy
import torch,numpy as np
from src.cameras.se3 import rotation_geodesic,so3_exp
from src.rgb_pose_encoder_pilot_v1.common import *
from src.rgb_pose_encoder_pilot_v1.data import *
from src.rgb_pose_encoder_pilot_v1.model import *
from src.rgb_pose_encoder_pilot_v1.evaluation import *

def main():
 assert torch.cuda.is_available();torch.set_num_threads(4);cfg=config();stats=torch.load(OUT/'train_only_statistics.pt',weights_only=False);images,_=load_rgb('train','cuda');gt=load_poses('train','cuda');ids=torch.linspace(0,209,8).long().cuda();images=images[ids];gt=gt[ids];results={};eng={};start=time.monotonic();initial_net=None
 checks={};ident=torch.eye(3,device='cuda');angle=rotation_geodesic(ident,so3_exp(torch.tensor([0,0,math.pi/2],device='cuda')));checks['SO3_geodesic_known90deg']=abs(float(angle)-math.pi/2)<1e-5
 for kind in ['A','B','C']:
  torch.manual_seed(cfg['smoke']['seed']);m=make_model(kind,stats).cuda();out=OUT/'smoke'/kind;out.mkdir(parents=True,exist_ok=False);opt=torch.optim.Adam(m.net.parameters(),lr=cfg['learning_rate']);teacher_before=None if m.teacher is None else digest(m.teacher);target=None if m.teacher is None else m.latent_targets(gt);m.eval()
  with torch.no_grad():p,z=m(images);single=torch.cat([m(v[None])[0] for v in images]);initial=metrics(p,gt);batchdiff=float((p-single).abs().max())
  audit={'dimension':z.shape[1],'initial_valid_SE3':initial['valid_SE3'],'single_batch_max_abs':batchdiff,'teacher_all_requires_grad_false':True if m.teacher is None else all(not p.requires_grad for p in m.teacher.parameters())}
  # Real RGB input gradient to each physical translation component and full geodesic supervision.
  q=images[:1].detach().clone().requires_grad_();p,_=m(q);axis=[]
  for a in range(3):
   g,=torch.autograd.grad(p[:,a,3].sum(),q,retain_graph=True);axis.append(float(g.abs().sum()))
  rot=rotation_geodesic(p[:,:3,:3],gt[:1,:3,:3]).square().mean();gr,=torch.autograd.grad(rot,q);audit.update({'xyz_input_gradient_abs_sum':axis,'rotation_loss_input_gradient_abs_sum':float(gr.abs().sum()),'gradients_finite':bool(torch.isfinite(gr).all())});eng[kind]=audit
  logs=[];torch.cuda.reset_peak_memory_stats();timer=time.monotonic();m.train()
  with (out/'training.jsonl').open('x') as f:
   for step in range(1,cfg['smoke']['steps']+1):
    opt.zero_grad(set_to_none=True);pred,y=m(images);loss,parts=losses(m,pred,gt,y,target);assert torch.isfinite(loss);loss.backward();assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.net.parameters());torch.nn.utils.clip_grad_norm_(m.net.parameters(),cfg['gradient_clip']);opt.step()
    if step==1 or step%100==0:
     with torch.no_grad():pred,_=m(images);met=metrics(pred,gt)
     row={'step':step,'loss':float(loss),'translation_rmse_m':met['translation_rmse_m'],'rotation_rmse_deg':met['rotation_geodesic_rmse_deg'],**{k:float(v) for k,v in parts.items()}};logs.append(row);f.write(json.dumps(row)+'\n');f.flush();print(json.dumps({'kind':kind,**row}),flush=True)
  final=met;teacher_after=None if m.teacher is None else digest(m.teacher);assert teacher_before==teacher_after;assert m.teacher is None or all(p.grad is None for p in m.teacher.parameters());gate=bool(final['translation_rmse_m']<.1 and final['rotation_geodesic_rmse_deg']<8 and final['translation_rmse_m']<.2*initial['translation_rmse_m'] and final['rotation_geodesic_rmse_deg']<.2*initial['rotation_geodesic_rmse_deg']);save_checkpoint(out/'final.pt',m,opt,cfg['smoke']['steps'],stats,{'smoke':True});restore,_=load_checkpoint(out/'final.pt','cuda')
  with torch.no_grad():reloaderr=float((restore(images)[0]-m(images)[0]).abs().max())
  results[kind]={'initial':initial,'final':final,'gate_passed':gate,'teacher_digest_before':teacher_before,'teacher_digest_after':teacher_after,'teacher_gradients_none':True,'checkpoint_reload_max_abs':reloaderr,'training_seconds':time.monotonic()-timer,'peak_allocated_MiB':torch.cuda.max_memory_allocated()/2**20,'indices_train':ids.cpu().tolist(),'gradient_and_dimension_checks':audit,'logs':logs};checks[kind+'_all_engineering']=bool(audit['dimension']==(9 if kind=='A' else 16) and audit['initial_valid_SE3'] and batchdiff<1e-4 and audit['teacher_all_requires_grad_false'] and min(axis)>1e-10 and float(gr.abs().sum())>1e-10 and audit['gradients_finite'] and reloaderr<1e-6 and final['valid_SE3']);del m,opt,restore
 checks['all_eight_image_overfit_gates']=all(x['gate_passed'] for x in results.values());report={'passed':all(checks.values()),'checks':checks,'methods':results,'test_or_validation_used':False,'GPU':torch.cuda.get_device_name(0),'physical_gpu':0,'seconds':time.monotonic()-start,'common_budget':1000};write_json(OUT/'smoke_test_summary.json',report);print('SMOKE_COMPLETE',report['passed'],flush=True)
 if not report['passed']:raise RuntimeError('Smoke failed: diagnose before any formal run')
 cfg['formal_steps']=4000;cfg['budget_justification']='All A/B/C passed identical1000-step eight-TRAIN-image overfit gate; 4000 balanced steps is4x smoke budget and ~305 expected full train passes at batch16; no validation/test budget tuning';write_json(ROOT/'configs/rgb_pose_encoder_pilot_v1/protocol.json',cfg);write_json(OUT/'formal_protocol_freeze.json',{'protocol_sha256':sha(ROOT/'configs/rgb_pose_encoder_pilot_v1/protocol.json'),'statistics_sha256':sha(OUT/'train_only_statistics.pt'),'smoke_summary_sha256':sha(OUT/'smoke_test_summary.json'),'teacher_pairing_sha256':sha(OUT/'teacher_pairing_audit.json'),'all_methods_steps':4000,'test_used':False});print('FORMAL_PROTOCOL_FROZEN',flush=True)
if __name__=='__main__':main()
