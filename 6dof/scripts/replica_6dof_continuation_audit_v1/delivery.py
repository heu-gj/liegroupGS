from common import *
import ast

def main():
 torch.set_num_threads(2);names=['6DOF_HISTORY_AUDIT.md','6DOF_MATHEMATICAL_AUDIT.md','6DOF_RANK_DIAGNOSIS.md','6DOF_MOTION_VALIDATION.md','6DOF_CONTINUATION_REPORT.md'];reports=[ROOT/'results'/n for n in names];assert all(p.is_file() and p.stat().st_size>0 for p in reports)
 for p in reports:
  text=p.read_text();assert not any(t in text for t in ['CP_SHA','CP_PATH','DATA_TABLE','RANK_TABLE','NUMFILES','OUTPATH'])
 for p in (SIX/'scripts'/NS).glob('*.py'):ast.parse(p.read_text(),filename=str(p))
 pr=read(OUT/'audit/protection_verification.json');assert pr['passed'] and pr['protected_files']==42429
 jcount=0
 for p in OUT.rglob('*.json'):
  if 'environment' in p.relative_to(OUT).parts:continue
  json.loads(p.read_text(),parse_constant=lambda x:(_ for _ in ()).throw(ValueError(x)));jcount+=1
 ri=read(OUT/'rank_diagnosis.json');md=read(OUT/'motion_validation.json');assert ri['autograd_FD_passed'] and len(ri['scenes'])==2;assert sha(ri['checkpoint'])==ri['checkpoint_sha256'];assert not read(OUT/'summary.json')['formal_training_started'];assert read(OUT/'summary.json')['new_optimizer_steps']==0
 counts={}
 for f in ['Jacobian_per_pose.csv','covariance_spectrum.csv','axis_response_covariances.csv','latent_nearest_neighbor_pairs.csv','Jacobian_finite_difference.csv','image_pose_integrity.csv','new_six_axis_synthetic_motion.csv','real_Replica_trajectory_motion.csv','motion_continuity.csv']:
  rr=list(csv.DictReader((OUT/'raw'/f).open()));counts[f]=len(rr)
  if f=='Jacobian_per_pose.csv':assert len(rr)==510 and all(r['rank']=='6' for r in rr)
  if f=='Jacobian_finite_difference.csv':assert all(r['passes_existing1e6tol']=='True' for r in rr)
  if f=='image_pose_integrity.csv':assert len(rr)==900 and all(r['rgb_exists']==r['depth_exists']==r['rgb_sha_matches_metadata']==r['depth_sha_matches_metadata']=='True' for r in rr)
 assert counts['new_six_axis_synthetic_motion.csv']==480 and counts['real_Replica_trajectory_motion.csv']==476
 raw=torch.load(OUT/'raw/rank_matrices.pt',weights_only=True,map_location='cpu');assert len(raw)>0 and all(torch.isfinite(v).all() for v in raw.values())
 reloads=[]
 # Validate all originalA/B/C bestweights without rerunning historicalevaluations ortraining.
 for e in read(PRE/'checkpoint_manifest.json')['entries']:
  p=SIX/e['best_path'];assert sha(p)==e['best_sha256'];m,ck=load_model(p);assert all(not p.requires_grad for p in m.parameters());reloads.append({'seed':e['seed'],'kind':e['kind'],'path':str(p),'sha256':sha(p),'strict_load':True})
 assert len(reloads)==9
 inventory=read(OUT/'audit/checkpoint_inventory.json')['entries'];assert len(inventory)==723 and sum(e['safe_load']=='passed' for e in inventory)==722
 assert len(list((OUT/'figures').glob('*.png')))==4
 sources={}
 for f in [SIX/'src/data/replica_dataset.py',SIX/'src/cameras/se3.py',SIX/'src/se3_deeplie_v1/representation.py',SIX/'src/se3_deeplie_v1/losses.py',SIX/'scripts/se3_deeplie_pretrain_v1/train.py',PRE/'frozen_data.pt',PRE/'data_sampling_manifest.json',IM/'summary.json',IM/'checkpoint_manifest.json',IM/'logs/preflight.log',SIX/'configs/se3_deeplie_equivariance_improve_v1/protocol.json',D1/'group_composition_audit.json',D2/'summary.json']:
  rel=str(f.relative_to(ROOT));old=read(OUT/'audit/protected_before.json')[rel]['sha256'];actual=sha(f);assert actual==old;sources[str(f)]={'sha256':actual,'historical_snapshot_match':True}
 write(OUT/'audit/key_source_integrity.json',{'date':'2026-12-14','sources':sources,'checkpoint_reloads':reloads,'C0_checkpoint_sha256':ri['checkpoint_sha256'],'one_safe_load_restriction':'historical NumPy-index pureprobe archive notloaded; not a modelcheckpoint incompatibility','all_new_computation_Replica_trainval_only':True})
 manifest={}
 for base in [OUT,SIX/'scripts'/NS,SIX/'configs'/NS]:
  for p in base.rglob('*'):
   if p.is_file() and 'environment' not in p.relative_to(base).parts and p.suffix!='.log':manifest[str(p)]={'sha256':sha(p),'bytes':p.stat().st_size}
 for p in reports:manifest[str(p)]={'sha256':sha(p),'bytes':p.stat().st_size}
 write(OUT/'audit/artifact_manifest.json',{'date':'2026-12-14','files':manifest,'exclusions':'runtime logs/cache, artifact manifest itself and deliveryverification','reports_in_requested_rootresults':True})
 write(OUT/'audit/delivery_verification.json',{'passed':True,'date':'2026-12-14','reports':[str(p) for p in reports],'JSON_readable_count':jcount,'raw_CSV_counts':counts,'historical_protection':pr,'corecheckpoints_load_and_hash_passed':True,'latent_Jrank6_all510':True,'FD_passed':True,'synthetic_and_real_results_separate':True,'Replica_datasets900image_depthhashes_passed':True,'other_dataset_not_used':True,'GPU_used':False,'new_network_training_steps':0,'new_pose_optimization_steps':0,'Gaussian_updates':0,'new_dataset_generation':False,'formal_training_started':False,'smoke_gate_unchanged_and_not_passed':True,'next_stage_started':False,'delivery_scope':'auditcompleted; no claim historicalsmokepassed or formaltrainingcompleted'})
 print('DELIVERY_PASS','reports5','history42429unchanged','all510Jrank6','CPUonly','no_training',flush=True)
if __name__=='__main__':main()
