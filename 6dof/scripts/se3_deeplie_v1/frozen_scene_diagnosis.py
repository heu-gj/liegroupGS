"""GT-camera-trained frozen scene: train-only mechanism probe, not a fair baseline."""
import sys,json,time,math,hashlib
from pathlib import Path
import torch,numpy as np
from common import ROOT,write_json,sha,read_config
from run_po3dgs_6dof import state_digest
from src.data.replica_dataset import ReplicaDataset
from src.cameras.se3 import se3_log,se3_exp,inverse,update_pose
from src.gs.gaussian_model import GaussianModel
from src.gs.renderer_6dof import render_gaussians
from src.gs.losses import render_loss
sys.path.append(str(ROOT/'outputs/replica_6dof_baseline_v1b/scripts'))
from diagnostics import Observer,axis_metrics
OUT=ROOT/'outputs/se3_deeplie_v1';SOURCE=ROOT/'outputs/replica_6dof_baseline_v1/pilot_seed0_v1'

@torch.no_grad()
def full_loss(model,pose,images,k,cfg):
 return float(np.mean([float(render_loss(render_gaussians(model.values(),pose[i],k,cfg['width'],cfg['height'])[0],images[i:i+1],cfg['loss_dssim_weight'])[0]) for i in range(len(images))]))

def model_from(state):
 m=GaussianModel(state['xyz'],state['color'].sigmoid(),state['log_scale'].exp());m.load_state_dict(state);m.requires_grad_(False);return m

def main():
 assert torch.cuda.is_available();torch.set_num_threads(4);torch.manual_seed(0);cfg=read_config();protocol=json.loads((ROOT/'configs/se3_deeplie_v1/protocol.json').read_text());formal=json.loads((SOURCE/'summary.json').read_text());checkpoint=ROOT/formal['methods']['E0']['checkpoint'];assert sha(checkpoint)==formal['methods']['E0']['checkpoint_sha256'];payload=torch.load(checkpoint,map_location='cuda',weights_only=False);model=model_from(payload['gaussians']);before=state_digest(model.state_dict());d=OUT/'frozen_scene';d.mkdir(exist_ok=False)
 dataset=ReplicaDataset(ROOT/cfg['dataset_dir'],'train');images,gt=dataset.tensors('cuda');assert len(images)==210;k=torch.tensor(dataset.K,device='cuda');noise=torch.load(SOURCE/'noisy_train_cameras.pt',map_location='cuda',weights_only=False);assert noise['train_frame_ids']==[f['frame_id'] for f in dataset.frames];initial=noise['T_c2w'];pose=initial.clone();delta=torch.nn.Parameter(torch.zeros(len(images),6,device='cuda'));opt=torch.optim.Adam([delta],lr=1.);schedule=np.random.default_rng(91).integers(0,len(images),size=3000)[600:];observer=Observer(d,initial,gt,model.state_dict(),model,cfg,'frozen_E0_camera_only');curve=[];torch.cuda.reset_peak_memory_stats();start=time.monotonic()
 def snap(active):
  observer.snapshot(active,pose);row={'active_pose_steps':active,'original_iteration_equivalent':active+600,'train_photometric_loss':full_loss(model,pose,images,k,cfg),**axis_metrics(pose,gt)};curve.append(row);print(json.dumps({'active_steps':active,'train_loss':row['train_photometric_loss'],'translation_rmse_m':row['translation_rmse_m'],'rotation_rmse_deg':row['rotation_geodesic_rmse_deg']}),flush=True)
 snap(0)
 for active,idx in enumerate(schedule,1):
  idx=int(idx);opt.zero_grad(set_to_none=True);cam=update_pose(pose[idx],delta[idx]);pred=render_gaussians(model.values(),cam,k,cfg['width'],cfg['height'])[0];loss,_=render_loss(pred,images[idx:idx+1],cfg['loss_dssim_weight']);assert torch.isfinite(loss);loss.backward();assert delta.grad is not None and torch.isfinite(delta.grad).all();observer.before(pose,delta.grad,idx,active);opt.step()
  with torch.no_grad():
   delta[:,:3]*=cfg['pose_translation_lr'];delta[:,3:]*=cfg['pose_rotation_lr'];observer.proposed(delta);candidate=update_pose(pose,delta);total=se3_log(inverse(initial)@candidate);observer.constraints(total)
   for sl,limit in [(slice(0,3),.2),(slice(3,6),math.radians(20))]:
    norm=total[:,sl].norm(dim=-1,keepdim=True);total[:,sl]*=(limit/norm.clamp_min(limit)).clamp_max(1.)
   pose.copy_(initial@se3_exp(total));observer.after(pose);delta.zero_()
  assert all(p.grad is None for p in model.parameters())
  if active%100==0:snap(active)
 observer.finish(pose);after=state_digest(model.state_dict());assert after==before
 write_json(d/'pose_and_loss_curve.json',curve);torch.save({'camera_c2w':pose.cpu(),'initial_c2w':initial.cpu(),'optimizer_pose':opt.state_dict(),'active_steps':2400,'frozen_scene_checkpoint':str(checkpoint.relative_to(ROOT))},d/'final_cameras.pt')
 comparison=[]
 for path in sorted((SOURCE/'E2').glob('checkpoint_*.pt')):
  cp=torch.load(path,map_location='cuda',weights_only=False);jm=model_from(cp['gaussians']);jp=cp['camera_c2w'];comparison.append({'original_step':cp['step'],'active_pose_steps':max(0,cp['step']-600),'train_photometric_loss':full_loss(jm,jp,images,k,cfg),**axis_metrics(jp,gt)});del jm
 err0=axis_metrics(initial,gt);err1=axis_metrics(pose,gt);worse=[{'from_active_steps':a['active_pose_steps'],'to_active_steps':b['active_pose_steps'],'loss_change':b['train_photometric_loss']-a['train_photometric_loss'],'translation_rmse_change_m':b['translation_rmse_m']-a['translation_rmse_m']} for a,b in zip(curve[:-1],curve[1:]) if b['train_photometric_loss']<a['train_photometric_loss'] and b['translation_rmse_m']>a['translation_rmse_m']]
 report={'kind':'train-only frozen GT-Pose E0 scene mechanism probe','fair_no_GT_pose_baseline':False,'warning':'E0 scene was trained with GT TRAIN cameras; this changes scene accuracy and loss landscape as well as freezing. It does not isolate freezing alone or establish a fair E2 quality upper bound.','seed':0,'physical_gpu':0,'GPU':torch.cuda.get_device_name(0),'source_checkpoint':str(checkpoint.relative_to(ROOT)),'source_checkpoint_sha256':sha(checkpoint),'E0_retrained':False,'Gaussian_digest_before':before,'Gaussian_digest_after':after,'all_Gaussians_unchanged':before==after,'active_steps':2400,'original_schedule_tail_sha256':hashlib.sha256(schedule.tobytes()).hexdigest(),'optimizer_and_lrs':'original dense Adam + persistent moments, lr translations/rotations 1.5e-4 after Adam normalization; unchanged trust bounds','selection':'fixed final step; no GT loss, no test, no validation selection','initial':err0,'final':err1,'joint_E2_selected':formal['methods']['E2']['selected_pose_errors'],'joint_E2_readonly_checkpoint_curve':comparison,'curve':curve,'render_loss_down_translation_error_up_intervals':worse,'gradient_update_summary':json.loads((d/'gradient_update_diagnosis.json').read_text()),'train_camera_translation_worse_count':int(((pose[:,:3,3]-gt[:,:3,3]).norm(dim=-1)>(initial[:,:3,3]-gt[:,:3,3]).norm(dim=-1)).sum()),'peak_allocated_MiB':torch.cuda.max_memory_allocated()/2**20,'seconds_including_diagnostics':time.monotonic()-start,'test_accessed':False,'serious_math_renderer_error':False}
 write_json(OUT/'baseline_translation_diagnosis.json',report);print('FROZEN_SCENE_DIAGNOSIS_COMPLETE',flush=True)
if __name__=='__main__':main()
