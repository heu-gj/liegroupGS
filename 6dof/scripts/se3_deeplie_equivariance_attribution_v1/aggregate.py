from common import *
from collections import defaultdict

def main():
 cfg=read(CFG/'protocol.json');syn=list(csv.DictReader((OUT/'synthetic_equivariance_metrics.csv').open()));comp=list(csv.DictReader((OUT/'group_composition_metrics.csv').open()));grad=list(csv.DictReader((OUT/'per_axis_gradient_audit.csv').open()));edges=list(csv.DictReader((OUT/'graph_edge_diagnostic.csv').open()));buckets=[];paired=[]
 for seed in cfg['seeds']:
  for kind in ['A','B','C']:
   for group in list(dict.fromkeys(r['group'] for r in syn)):
    rr=[r for r in syn if int(r['seed'])==seed and r['kind']==kind and r['group']==group]
    out={'seed':seed,'kind':kind,'group':group,'samples':len(rr)}
    for f in ['translation_m','rotation_deg','feature_RMS','normalized_over_latent_displacement','decoder_transport_vs_exactlatent_translation_m','decoder_transport_vs_exactlatent_rotation_deg','teacher_decoder_translation_m','teacher_decoder_rotation_deg']:
     a=np.array([float(r[f]) for r in rr]);out[f+'_mean']=float(a.mean());out[f+'_p90']=float(np.quantile(a,.9));out[f+'_RMS']=float(np.sqrt((a*a).mean()))
    gg=[r for r in grad if int(r['seed'])==seed and r['kind']==kind and r['group']==group];out['loss_mean']=float(gg[0]['loss_mean']);out['endpoint_j_gradient_rho_norm_mean']=float(next(r['translation_gradient_norm_mean'] for r in gg if r['endpoint']=='j'));out['endpoint_j_gradient_phi_norm_mean']=float(next(r['rotation_gradient_norm_mean'] for r in gg if r['endpoint']=='j'));buckets.append(out)
 for group in list(dict.fromkeys(r['group'] for r in syn)):
  for seed in cfg['seeds']:
   B=next(r for r in buckets if r['seed']==seed and r['kind']=='B' and r['group']==group);C=next(r for r in buckets if r['seed']==seed and r['kind']=='C' and r['group']==group)
   paired.append({'seed':seed,'group':group,'B_feature_RMS_mean':B['feature_RMS_mean'],'C_feature_RMS_mean':C['feature_RMS_mean'],'C_minus_B_feature_RMS':C['feature_RMS_mean']-B['feature_RMS_mean'],'C_over_B_feature_RMS':C['feature_RMS_mean']/max(B['feature_RMS_mean'],1e-15),'C_normalized_equivariance_mean':C['normalized_over_latent_displacement_mean'],'B_equivariance_supervised':False,'C_equivariance_supervised':True,'interpretation':'Common existing left action probe; C has additional equivariance supervision, not a matched-supervision or optimization superiority claim'})
 csvwrite(OUT/'motion_bucket_metrics.csv',buckets);csvwrite(OUT/'seed_paired_comparison.csv',paired)
 # Graph group decomposition includes interaction; no error-driven subset.
 graphGroups={'all':lambda r:True}
 for field in ['pair_type','quality','cycle','recorded_high_cycle_incident']:
  for val in dict.fromkeys(r[field] for r in edges):graphGroups[field+':'+val]=lambda r,f=field,v=val:r[f]==v
 grow=[]
 for seed in cfg['seeds']:
  for kind in ['A','B','C']:
   rr=[r for r in edges if int(r['seed'])==seed and r['kind']==kind]
   for name,fun in graphGroups.items():
    subset=[r for r in rr if fun(r)];row={'seed':seed,'kind':kind,'group':name,'edges':len(subset)}
    for f in ['network_equivariance_L2','observation_reencode_L2','total_action_residual_L2','network_exactGTmotion_L2_POSTHOC','posthoc_observation_GT_translation_error_m','posthoc_observation_GT_rotation_error_deg']:
     v=np.array([float(r[f]) for r in subset]);row[f+'_mean']=float(v.mean());row[f+'_RMS']=float(np.sqrt((v*v).mean()))
    for f in ['network_squared','observation_squared','signed_interaction_2dot','total_squared']:row[f+'_mean']=float(np.mean([float(r[f]) for r in subset]))
    grow.append(row)
 csvwrite(OUT/'raw/graph_group_decomposition.csv',grow)
 fd=list(csv.DictReader((OUT/'raw/gradient_finite_differences.csv').open()));maxabs=max(float(r['absolute_max_error']) for r in fd);maxrel=max(float(r['relative_error']) for r in fd if r['kind']!='A')
 algebra={f:max(float(r[f]) for r in comp if r[f]) for f in ['SE3_Exp_Log_roundtrip_max','latent_identity_matrix_max','latent_group_composition_max','latent_inverse_matrix_max','sequential_transport_vs_direct_max']}
 summary={'stage':'6DOF-4C-2','date':'2026-11-17','status':'numeric_audits_complete_no_training','device':'CPU only; CUDA_VISIBLE_DEVICES empty','checkpoint_count':9,'seeds':[101,202,303],'synthetic_samples':len(syn),'group_composition_rows':len(comp),'graph_edge_seed_kind_rows':len(edges),'gradient_FD_rows':len(fd),'FD_all_passed':all(r['passed_absolute_plus_relative']=='True' for r in fd),'FD_max_absolute_error':maxabs,'FD_max_relative_nonzero_BC':maxrel,'algebra_max_errors':algebra,'category_seed_statistics':{},'graph_category_seed_statistics':{},'H1':{'status':'supported_for_existing_learned_encoders_not_proof_architecture_capacity_insufficient','evidence':'Exact synthetic motion, frozen parameters, finite-difference verified pose gradients leave nonzero C encoder/action mismatch even in same-training-pair and well-exposed sets. Group matrices pass.','causal_limit':'Cannot separate architecture, finite objective optimization, objective weighting and best-checkpoint selection without new controlled training. No counterfactual training performed.'},'H2':{'status':'uneven_coverage_and_rotation_axis_gaps_confirmed; causal_share_unidentified','evidence':'Saved schedules reconstructed exactly; available pool differs greatly from actual exposures. Large rotations are present but mostly real samples around y axis; isotropic synthetic support has lower rotation amplitudes.','not_claimed':'Not all large or coupled motions are unseen; C already has errors at small motions and exposed pairs. Relative normalization can hide absolute error growth.'},'H3':{'status':'independent_observation_tail_confirmed_not_sufficient_to_explain_intrinsic_error','evidence':'Frozen graph observations and cycle flags reused with no changes; exact vector decomposition separates network, observation and signed interaction. Exact synthetic and exact train-relative motion retain network bias.','causal_limit':'No pruning/optimization counterfactual, cannot assign a causal percentage to graph errors or say graph irrelevant.'},'no_test_usage':True,'no_training':True,'no_new_network_or_loss':True,'no_graph_or_weight_changes':True,'recommendation':'Preserve SE3 math and action direction; prioritize clearly defined representation/constraint consistency and train exposure audit before retraining. Independent RGBD tail robustness study later. Do not launch4C3 or3DGS.'}
 for group in cfg['main_groups']+cfg['controls']+['two_step_small']:
  relevant=[r for r in buckets if r['group']==group]
  if not relevant:continue
  entry={}
  for kind in ['A','B','C']:
   rr=[r for r in relevant if r['kind']==kind];entry[kind]={}
   for f in ['feature_RMS_mean','normalized_over_latent_displacement_mean','loss_mean','endpoint_j_gradient_rho_norm_mean','endpoint_j_gradient_phi_norm_mean']:
    a=np.array([r[f] for r in rr]);entry[kind][f]={'mean':float(a.mean()),'sample_std':float(a.std(ddof=1)),'seed_values':dict(zip(map(str,cfg['seeds']),a.tolist()))}
  summary['category_seed_statistics'][group]=entry
 for name in graphGroups:
  entry={}
  for kind in ['A','B','C']:
   rr=[r for r in grow if r['group']==name and r['kind']==kind];entry[kind]={'edges':rr[0]['edges']}
   for f in ['network_equivariance_L2_mean','observation_reencode_L2_mean','total_action_residual_L2_mean','network_exactGTmotion_L2_POSTHOC_mean','network_squared_mean','observation_squared_mean','signed_interaction_2dot_mean','total_squared_mean']:
    a=np.array([r[f] for r in rr]);entry[kind][f]={'mean':float(a.mean()),'sample_std':float(a.std(ddof=1))}
  summary['graph_category_seed_statistics'][name]=entry
 write(OUT/'summary.json',summary);print('AGGREGATION_DONE',len(buckets),len(paired),algebra,flush=True)
if __name__=='__main__':main()
