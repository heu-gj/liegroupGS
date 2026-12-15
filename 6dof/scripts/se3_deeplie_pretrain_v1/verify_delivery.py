import json,ast,math
import torch
from src.se3_deeplie_pretrain_v1.common import *
from src.se3_deeplie_pretrain_v1.inference import load_representation,encode_T_c2w

def finite(x):
 if isinstance(x,float):return math.isfinite(x)
 if isinstance(x,dict):return all(finite(v) for v in x.values())
 if isinstance(x,list):return all(finite(v) for v in x)
 return True

def main():
 checks={};names=['protocol_audit.json','data_sampling_manifest.json','motion_distribution.json','training_summary.json','representation_comparison.csv','per_scale_comparison.csv','seed_statistics.json','gradient_audit.json','checkpoint_manifest.json','diagnosis.md'];checks['required_files_present']=all((OUT/n).is_file() and (OUT/n).stat().st_size>0 for n in names);checks['required_JSON_finite']=all(finite(json.loads((OUT/n).read_text())) for n in names if n.endswith('.json'));checks['all_prior_3dof_6dof_files_unchanged']=json.loads((OUT/'protection_verification.json').read_text())['passed'];s=json.loads((OUT/'training_summary.json').read_text());checks['nine_runs_all5000']=s['all_full_5000_runs'];checks['no_collapse_or_nonfinite']=not s['any_collapse'] and not s['any_nonfinite'];checks['all_gradients_and_reload_checks']=s['all_gradient_audits_pass'] and s['all_checkpoints_reload_exact'];checks['no_RGB_Gaussian_joint_or_confidence_training']=not s['Pose_Encoder_trained'] and not s['Gaussian_updated'] and not s['3DGS_joint_optimization'] and not s['confidence_training'];checks['completed_stopped_before_next_stage']=s['status']=='complete_stopped_before_6DOF3'
 lock=json.loads((OUT/'selection_lock.json').read_text());checks['selection_manifest_unchanged_after_test']=sha(OUT/'checkpoint_manifest.json')==lock['checkpoint_manifest_sha256'];checks['protocol_and_sources_unchanged_after_test']=sha(ROOT/'configs/se3_deeplie_pretrain_v1/protocol.json')==lock['config_sha256'] and all(sha(ROOT/p)==h for p,h in lock['evaluation_source_hashes'].items());checks['single_final_test_after_lock']=json.loads((OUT/'final_test_summary.json').read_text())['selection_lock_sha256']==sha(OUT/'selection_lock.json');manifest=json.loads((OUT/'checkpoint_manifest.json').read_text());checks['all_checkpoint_hashes']=all(sha(ROOT/e['best_path'])==e['best_sha256'] and sha(ROOT/e['final_path'])==e['final_sha256'] and sha(ROOT/e['calibrators_path'])==e['calibrators_sha256'] for e in manifest['entries']);checks['matched_BC_capacity_init_schedule']=True
 for seed in config()['seeds']:
  r=json.loads((OUT/f'seed{seed}/training_summary.json').read_text());checks['matched_BC_capacity_init_schedule'] &= r['B']['parameter_counts']==r['C']['parameter_counts'] and r['B']['initial_digest']==r['C']['initial_digest'] and len({v['schedule_sha256'] for v in r.values()})==1
 # CPU loader is intentionally tested for downstream deployment without CUDA dependency.
 checks['all_best_CPU_inference_finite']=True
 for e in manifest['entries']:
  m,p=load_representation(ROOT/e['best_path'],'cpu',e['best_sha256']);y=encode_T_c2w(m,torch.eye(4).repeat(2,1,1));checks['all_best_CPU_inference_finite'] &= y.shape==(2,16) and bool(torch.isfinite(y).all())
 for folder in [ROOT/'src/se3_deeplie_pretrain_v1',ROOT/'scripts/se3_deeplie_pretrain_v1']:
  for p in folder.rglob('*.py'):ast.parse(p.read_text())
 report={'passed':all(checks.values()),'checks':checks,'stop_boundary':'6DOF-2B completed; no RGB encoder or 3DGS integration'};write_json(OUT/'delivery_verification.json',report);assert report['passed'],report;s['protection_verification']=json.loads((OUT/'protection_verification.json').read_text());s['delivery_verified']=True;write_json(OUT/'training_summary.json',s)
 paths=[p for folder in [ROOT/'src/se3_deeplie_pretrain_v1',ROOT/'scripts/se3_deeplie_pretrain_v1',ROOT/'configs/se3_deeplie_pretrain_v1',OUT] for p in folder.rglob('*') if p.is_file() and 'environment' not in p.relative_to(ROOT).parts and p.name!='delivery_sha256.json'];write_json(OUT/'delivery_sha256.json',{'scope':'all new source/config/checkpoint/report files, except runtime caches and this manifest','files':{str(p.relative_to(ROOT)):sha(p) for p in paths}});print(json.dumps(report,indent=2))
if __name__=='__main__':main()
