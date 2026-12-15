#!/usr/bin/env python3
"""Independent selected-checkpoint readback, camera/fairness/data verification."""
import sys,json,math,csv,hashlib,os,io
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,numpy as np
from common import ROOT,read_config,write_json,sha
from src.data.replica_dataset import ReplicaDataset
from src.cameras.se3 import inverse,se3_exp,se3_log,rotation_geodesic
from src.gs.gaussian_model import GaussianModel
from src.gs.renderer_6dof import render_gaussians
from src.gs.losses import psnr,ssim

def main():
 cfg=read_config();base=ROOT/cfg['output_dir'];out=base/'pilot_seed0_v1';summary=json.loads((out/'summary.json').read_text());checks={};device='cuda';torch.set_num_threads(4)
 train=ReplicaDataset(ROOT/cfg['dataset_dir'],'train');test=ReplicaDataset(ROOT/cfg['dataset_dir'],'test');gt=torch.tensor(np.stack([train.camera(i) for i in range(len(train))]),device=device)
 noisy=torch.load(out/'noisy_train_cameras.pt',map_location=device,weights_only=False)['T_c2w'];xi=torch.tensor(json.loads((out/'noise.json').read_text())['xi_rho_phi'],device=device,dtype=torch.float64)
 checks['saved_noise_exp_reproduces_initial_cameras']=float((noisy-(gt.double()@se3_exp(xi)).float()).abs().max())<1e-6
 checks['identical_initial_gaussians']=len({r['initial_gaussian_digest'] for r in summary['methods'].values()})==1
 protocols={m:json.loads((out/m/'protocol.json').read_text()) for m in ['E0','E1','E2']}
 checks['E1_E2_initial_cameras_identical']=protocols['E1']['initial_cameras_sha256']==protocols['E2']['initial_cameras_sha256']
 checks['same_training_schedule']=len({p['train_schedule_sha256'] for p in protocols.values()})==1
 configs=[json.loads((out/m/'config.json').read_text()) for m in ['E0','E1','E2']]
 configs=[{k:v for k,v in c.items() if k!='method'} for c in configs];checks['all_other_config_fields_match']=configs[0]==configs[1]==configs[2]
 checks['same_3000_iterations']=all(r['iterations']==3000 for r in summary['methods'].values())
 checks['formal_not_smoke']=summary['kind']=='formal_single_scene_single_seed_pilot' and all(not r['smoke'] for r in summary['methods'].values())
 testimages,testposes=test.tensors(device);k=torch.tensor(test.K,device=device);metrics={};per_camera=[]
 for method,row in summary['methods'].items():
  path=ROOT/row['checkpoint'];checks[f'{method}_checkpoint_hash_match']=sha(path)==row['checkpoint_sha256']
  data=torch.load(path,map_location=device,weights_only=False);s=data['gaussians'];model=GaussianModel(s['xyz'],s['color'].sigmoid(),s['log_scale'].exp());model.load_state_dict(s);camera=data['camera_c2w'].to(device)
  checks[f'{method}_finite_parameters']=all(bool(torch.isfinite(v).all()) for v in model.state_dict().values()) and bool(torch.isfinite(camera).all())
  if method=='E0':checks['E0_cameras_frozen_GT']=torch.equal(camera,gt)
  if method=='E1':checks['E1_cameras_frozen_noisy']=torch.equal(camera,noisy)
  rr=camera[:,:3,:3];ortho=float((rr.transpose(-1,-2)@rr-torch.eye(3,device=device)).abs().max());det=float((torch.linalg.det(rr)-1).abs().max())
  checks[f'{method}_SO3_valid']=ortho<1e-5 and det<1e-5
  vals=[]
  with torch.no_grad():
   for i in range(len(testimages)):
    pred=render_gaussians(model.values(),testposes[i],k,cfg['width'],cfg['height'])[0].clamp(0,1)
    vals.append([float(psnr(pred,testimages[i:i+1])),float(ssim(pred,testimages[i:i+1]))])
  value=np.mean(vals,axis=0);metrics[method]={'PSNR':float(value[0]),'SSIM':float(value[1]),'rotation_orthogonality_max':ortho,'rotation_det_error_max':det}
  checks[f'{method}_independent_test_render_matches']=abs(value[0]-row['oracle_camera']['PSNR'])<1e-5 and abs(value[1]-row['oracle_camera']['SSIM'])<1e-6
  selected=out/method/f'validation_{row["selected_step"]:06d}.json';checks[f'{method}_selected_validation_record_exists']=selected.exists()
  records=[json.loads(p.read_text())['mean']['render_loss'] for p in (out/method).glob('validation_*.json')]
  checks[f'{method}_selected_is_best_saved_validation']=abs(min(records)-row['best_validation_render_loss'])<1e-9
  if method=='E2':
   corr=se3_log(inverse(noisy)@camera);checks['E2_correction_bound_respected']=float(corr[:,:3].norm(dim=-1).max())<=cfg['pose_max_translation_correction_m']+1e-6 and float(corr[:,3:].norm(dim=-1).max())<=math.radians(cfg['pose_max_rotation_correction_deg'])+1e-6
   for i,frame in enumerate(train.frames):
    trans_before=float((noisy[i,:3,3]-gt[i,:3,3]).norm());trans_after=float((camera[i,:3,3]-gt[i,:3,3]).norm())
    rot_before=float(rotation_geodesic(gt[i,:3,:3],noisy[i,:3,:3])*180/math.pi);rot_after=float(rotation_geodesic(gt[i,:3,:3],camera[i,:3,:3])*180/math.pi)
    per_camera.append({'frame_id':frame['frame_id'],'trajectory_id':frame['trajectory_id'],'translation_before_m':trans_before,'translation_after_m':trans_after,'rotation_before_deg':rot_before,'rotation_after_deg':rot_after})
 buffer=io.StringIO(newline='');w=csv.DictWriter(buffer,fieldnames=list(per_camera[0]));w.writeheader();w.writerows(per_camera)
 csvpath=out/'per_train_camera_correction.csv'
 if csvpath.exists():
  with csvpath.open(newline='') as f:assert f.read()==buffer.getvalue()
 else:
  with csvpath.open('x',newline='') as f:f.write(buffer.getvalue())
 # Compare every regular 3DOF file and file set against preflight snapshot; never modify it.
 before=json.loads((base/'preflight/3dof_sha256_before.json').read_text());after={};old=ROOT.parent/'3dof'
 for b,ds,fs in os.walk(old,followlinks=False):
  for name in fs:
   p=Path(b)/name
   if not p.is_symlink():after[str(p.relative_to(old))]=sha(p)
 changes=[p for p,v in before.items() if after.get(p)!=v];new=sorted(set(after)-set(before))
 checks['3dof_regular_file_set_unchanged']=set(before)==set(after);checks['3dof_all_SHA256_unchanged']=not changes
 write_json(base/'preflight/3dof_sha256_after.json',after)
 checks={k:bool(v) for k,v in checks.items()}
 result={'passed':all(checks.values()),'checks':checks,'independent_metrics':metrics,'3dof_regular_files_before':len(before),'3dof_regular_files_after':len(after),'3dof_changed_files':changes,'3dof_new_files':new,'test_evaluation_scope':'selected checkpoints, fixed GT test oracle cameras, no updates','frozen_source_hashes_at_training':str((out/'code_sha256_before.json').relative_to(ROOT))}
 write_json(base/'validation/independent_pilot_verification.json',result);print(json.dumps(result,indent=2));assert result['passed']
if __name__=='__main__':main()
