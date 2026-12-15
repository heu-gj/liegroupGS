import json,csv,math
import numpy as np
from src.se3_deeplie_pretrain_v1.common import *

def csv_write(p,rows):
 fields=list(dict.fromkeys(k for r in rows for k in r))
 with p.open('w') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def ss(x):return {'values':[float(v) for v in x],'mean':float(np.mean(x)),'sample_std_ddof1':float(np.std(x,ddof=1)),'n_seeds':len(x)}
def main():
 cfg=config();raw=[];scale=[];training={};grad={};fail={};checkpoint=json.loads((OUT/'checkpoint_manifest.json').read_text())
 for seed in cfg['seeds']:
  training[str(seed)]={};grad[str(seed)]={}
  for kind in ['A','B','C']:
   folder=OUT/f'seed{seed}'/kind;s=json.loads((folder/'summary.json').read_text());training[str(seed)][kind]=s;grad[str(seed)][kind]=json.loads((folder/'gradient_audit.json').read_text());fail.setdefault(str(seed),{})[kind]={}
   for split in ['validation','test']:
    mets=json.loads((folder/f'{split}_metrics.json').read_text());fail[str(seed)][kind][split]={scene:v['worst_observed_pose_readout'] for scene,v in mets.items()}
    for scene,v in mets.items():
     r={'seed':seed,'kind':kind,'split':split,'scene':scene,'selected_step':s['selected_step'],'decoder_translation_rmse_m':v['decoder']['translation_rmse_m'],'decoder_translation_mae_m':v['decoder']['translation_mae_m'],'decoder_rotation_rmse_deg':v['decoder']['rotation_geodesic_rmse_deg'],'decoder_rotation_mae_deg':v['decoder']['rotation_geodesic_mae_deg'],'ridge_translation_rmse_m':v['train_only_ridge_readout']['translation_rmse_m'],'ridge_rotation_rmse_deg':v['train_only_ridge_readout']['rotation_geodesic_rmse_deg'],'total_variance':v['latent_total_variance'],'effective_rank':v['latent_effective_rank'],'physical_distance_spearman':v['physical_distance_spearman'],'nearest_in_physical_top5_fraction':v['nearest_in_physical_top5_fraction'],'train_seconds':s['train_seconds_including_selection'],'peak_allocated_MiB':s['training_peak_allocated_MiB'],'parameter_total':s['parameter_counts']['total']}
     for a in 'xyz':r['decoder_'+a+'_rmse_m']=v['decoder']['world_axis_rmse_m'][a]
     raw.append(r)
     for sc in v['scale_and_type']:scale.append({'seed':seed,'kind':kind,'split':split,'scene':scene,**sc})
 csv_write(OUT/'representation_comparison.csv',raw);csv_write(OUT/'per_scale_comparison.csv',scale);metrics=['decoder_translation_rmse_m','decoder_rotation_rmse_deg','ridge_translation_rmse_m','ridge_rotation_rmse_deg','effective_rank','physical_distance_spearman'];summary={};paired={};per_scale={}
 for split in ['validation','test']:
  summary[split]={};paired[split]={};per_scale[split]={}
  for scene in ['office_0','office_1','scene_macro']:
   summary[split][scene]={};paired[split][scene]={}
   for kind in ['A','B','C']:
    byseed=[]
    for seed in cfg['seeds']:
     rr=[r for r in raw if r['seed']==seed and r['kind']==kind and r['split']==split and (scene=='scene_macro' or r['scene']==scene)];byseed.append({k:float(np.mean([r[k] for r in rr])) for k in metrics})
    summary[split][scene][kind]={k:ss([r[k] for r in byseed]) for k in metrics}
   for metric in metrics:
    b=summary[split][scene]['B'][metric]['values'];c=summary[split][scene]['C'][metric]['values'];delta=np.array(c)-np.array(b);paired[split][scene][metric]={'C_minus_B':ss(delta),'C_better_seed_count':int((delta<0).sum()) if metric not in ['effective_rank','physical_distance_spearman'] else int((delta>0).sum()),'interpretation':'lower is better except effective_rank/distance_spearman; seeds repeated training, scenes not independent unseen-scene trials'}
  for source in ['real','synthetic_translation','synthetic_rotation','synthetic_coupled']:
   per_scale[split][source]={}
   for siz in ['small','medium','large']:
    per_scale[split][source][siz]={}
    for kind in ['A','B','C']:
     fields=['calibrated_relative_motion_error','raw_relative_motion_error','calibrated_physical_normalized_motion_error','endpoint_decoder_translation_rmse_m','endpoint_decoder_rotation_rmse_deg'];vals=[]
     for seed in cfg['seeds']:
      rr=[r for r in scale if r['seed']==seed and r['kind']==kind and r['split']==split and r['source']==source and r['scale']==siz and r['count']];vals.append({f:float(np.mean([r[f] for r in rr])) for f in fields})
     per_scale[split][source][siz][kind]={f:ss([r[f] for r in vals]) for f in fields}
    b=per_scale[split][source][siz]['B']['calibrated_relative_motion_error']['values'];c=per_scale[split][source][siz]['C']['calibrated_relative_motion_error']['values'];per_scale[split][source][siz]['paired_C_minus_B']=ss(np.array(c)-np.array(b))
 write_json(OUT/'seed_statistics.json',{'sample_std':'ddof=1; scene_macro is equal scene mean within seed, then across 3 seeds','metrics':summary,'paired_B_C':paired,'per_scale':per_scale,'no_best_seed_only_reporting':True});write_json(OUT/'gradient_audit.json',{'passed':all(v['passed'] for seed in grad.values() for kind in seed.values() for v in kind.values()),'selected_checkpoints_validation_diagnostics':grad,'test_gradients_not_used_for_selection':True,'preflight':json.loads((OUT/'preflight_checks.json').read_text()),'scaled_column_convention':'0.05m and radians(5deg), matching the 2A six-axis sensitivity audit','scope':'Finite differences, rank, near-pi and per-scale CUDA gradients at selected checkpoints; finite sampling is not proof of global injectivity'});write_json(OUT/'failure_samples.json',fail)
 result={'completed':True,'stage':'6DOF-2B','seeds':cfg['seeds'],'steps':cfg['steps'],'methods':training,'statistics':'seed_statistics.json','physical_gpu':0,'same_scenes_unseen_trajectory_evaluation':True,'unseen_scene_generalization_demonstrated':False,'test_evaluated_once_after_selection':True,'any_collapse':any(v for seed in training.values() for m in seed.values() for v in m['collapse_per_scene'].values()),'any_nonfinite':any(m['nonfinite_loss_or_gradient'] for seed in training.values() for m in seed.values()),'all_gradient_audits_pass':all(v['passed'] for seed in grad.values() for kind in seed.values() for v in kind.values()),'all_checkpoints_reload_exact':all(m['checkpoint_reload_max_abs']==0 for seed in training.values() for m in seed.values()),'all_full_5000_runs':all(m['steps']==5000 for seed in training.values() for m in seed.values()),'any_unresolved_validation_downtrend':any(not m['stationary_below_1pct_late_change'] and m['validation_last1250_vs_previous1250_relative_change']<-.01 for seed in training.values() for m in seed.values()),'recommended_C_by_validation_only':checkpoint['recommended_C_by_validation_only'],'Pose_Encoder_trained':False,'Gaussian_updated':False,'3DGS_joint_optimization':False,'confidence_training':False,'final_decision_pending':True};write_json(OUT/'training_summary.json',result);print(json.dumps({'macro_test':summary['test']['scene_macro'],'paired':paired['test']['scene_macro']},indent=2))
if __name__=='__main__':main()
