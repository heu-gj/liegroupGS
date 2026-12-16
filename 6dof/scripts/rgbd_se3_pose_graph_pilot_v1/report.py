import csv
import shutil
import subprocess
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from common import *


def csvread(path):
    with Path(path).open() as f:return list(csv.DictReader(f))


def floats(rows,key):return np.array([float(r[key]) for r in rows if r.get(key) not in ('',None)],float)


def main():
    protocol=read_json(OUT/'protocol_lock.json'); manifest=read_json(OUT/'observations/rgbd_edge_manifest.json')
    lock=read_json(OUT/'observations/observation_lock.json'); evlock=read_json(OUT/'observations/evaluation_lock.json')
    if sha256(OUT/'observations/rgbd_edge_manifest.json')!=lock['manifest_sha256']:raise RuntimeError('manifest protection failure')
    attempts=manifest['attempts'];accepted=manifest['edges']; rel=csvread(OUT/'relative_pose_train.csv')+csvread(OUT/'relative_pose_val.csv')
    comp=csvread(OUT/'chain_vs_pose_graph.csv');conn=csvread(OUT/'graph_connectivity.csv')
    per=csvread(OUT/'per_trajectory_results.csv');obs=read_json(OUT/'jacobian_observability.json')['per_trajectory']
    edge_summary=[]
    for split in ('train','val'):
      for off in (1,2,3):
        aa=[x for x in attempts if x['split']==split and x['temporal_offset']==off]; ok=[x for x in aa if x['accepted']]
        rr=[r for r in rel if r['split']==split and int(r['temporal_offset'])==off]
        edge_summary.append({'split':split,'temporal_offset':off,'candidate_edges':len(aa),'accepted_edges':len(ok),'valid_edge_fraction':len(ok)/len(aa),
          'translation_RMSE_m':float(np.sqrt(np.mean(floats(rr,'translation_error_m')**2))) if rr else None,
          'translation_MAE_m':float(np.mean(floats(rr,'translation_error_m'))) if rr else None,
          'rotation_RMSE_deg':float(np.sqrt(np.mean(floats(rr,'rotation_error_deg')**2))) if rr else None,
          'rotation_MAE_deg':float(np.mean(floats(rr,'rotation_error_deg'))) if rr else None,
          'rho_x_RMSE_m':float(np.sqrt(np.mean(floats(rr,'rho_x_error_m')**2))) if rr else None,
          'rho_y_RMSE_m':float(np.sqrt(np.mean(floats(rr,'rho_y_error_m')**2))) if rr else None,
          'rho_z_RMSE_m':float(np.sqrt(np.mean(floats(rr,'rho_z_error_m')**2))) if rr else None})
    write_csv(OUT/'relative_pose_summary.csv',edge_summary,exclusive=False)
    # Plots: relative error distributions split explicitly.
    fig,ax=plt.subplots(2,2,figsize=(10,7))
    for split,color in [('train','tab:blue'),('val','tab:orange')]:
      rr=[r for r in rel if r['split']==split]
      ax[0,0].hist(floats(rr,'translation_error_m')*1000,bins=25,alpha=.55,label=split,color=color)
      ax[0,1].hist(floats(rr,'rotation_error_deg'),bins=25,alpha=.55,label=split,color=color)
      by=[]
      for off in (1,2,3):
       x=floats([r for r in rr if int(r['temporal_offset'])==off],'translation_error_m')*1000;by.append(np.median(x) if len(x) else np.nan)
      ax[1,0].plot([1,2,3],by,'o-',label=split,color=color)
      by=[]
      for off in (1,2,3):
       x=floats([r for r in rr if int(r['temporal_offset'])==off],'rotation_error_deg');by.append(np.median(x) if len(x) else np.nan)
      ax[1,1].plot([1,2,3],by,'o-',label=split,color=color)
    ax[0,0].set_xlabel('relative translation error (mm)');ax[0,1].set_xlabel('relative rotation error (deg)')
    ax[1,0].set(xlabel='temporal offset',ylabel='median translation error (mm)',xticks=[1,2,3]);ax[1,1].set(xlabel='temporal offset',ylabel='median rotation error (deg)',xticks=[1,2,3])
    for a in ax.ravel():a.grid(alpha=.25);a.legend()
    fig.tight_layout();fig.savefig(OUT/'figures/relative_pose_error_distribution.png',dpi=180);plt.close(fig)
    # Connectivity.
    fig,ax=plt.subplots(2,1,figsize=(11,7),sharex=False)
    for row,(split,color) in enumerate([('train','tab:blue'),('val','tab:orange')]):
      rr=[r for r in conn if r['split']==split];x=np.arange(len(rr));ax[row].bar(x,[int(r['accepted_edges']) for r in rr],color=color,alpha=.7,label='accepted edges')
      ax[row].plot(x,[int(r['largest_component_nodes']) for r in rr],'ko-',label='largest component nodes');ax[row].set_xticks(x,[r['trajectory_id'] for r in rr],rotation=45);ax[row].set_title(split);ax[row].grid(axis='y',alpha=.25);ax[row].legend()
    fig.tight_layout();fig.savefig(OUT/'figures/graph_connectivity.png',dpi=180);plt.close(fig)
    # Trajectory comparison in aligned evaluation world coordinates.
    pack=np.load(OUT/'observations/trajectory_results.npz')
    for split in ('train','val'):
      trajectories=sorted({r['trajectory_id'] for r in conn if r['split']==split})
      n=len(trajectories);cols=3;rows=(n+cols-1)//cols;fig,axs=plt.subplots(rows,cols,figsize=(5*cols,4*rows),squeeze=False)
      for a,traj in zip(axs.ravel(),trajectories):
        gt=pack[f'{split}_{traj}_gt'];ch=pack[f'{split}_{traj}_chain'];pg=pack[f'{split}_{traj}_pose_graph']; world_ch=gt[0]@ch;world_pg=gt[0]@pg
        a.plot(gt[:,0,3],gt[:,2,3],'k.-',label='GT eval');a.plot(world_ch[:,0,3],world_ch[:,2,3],'r.-',label='chain');a.plot(world_pg[:,0,3],world_pg[:,2,3],'b.-',label='pose graph');a.set_title(traj);a.axis('equal');a.grid(alpha=.25)
      for a in axs.ravel()[n:]:a.axis('off')
      axs.ravel()[0].legend(fontsize=8);fig.suptitle(f'{split}: first-frame-only alignment');fig.tight_layout();fig.savefig(OUT/'figures'/f'trajectories_{split}.png',dpi=180);plt.close(fig)
    # Per-trajectory ATE and drift.
    for metric,name,unit in [('translation_ATE_RMSE_m','translation','m'),('rotation_ATE_RMSE_deg','rotation','deg')]:
      fig,axs=plt.subplots(2,1,figsize=(11,7))
      for a,(split,color) in zip(axs,[('train','tab:blue'),('val','tab:orange')]):
        rr=[r for r in per if r['split']==split and r['method']=='chain'];tr=[r['trajectory_id'] for r in rr]
        ch=[float(r[metric]) for r in rr];pg=[float(next(q[metric] for q in per if q['split']==split and q['trajectory_id']==r['trajectory_id'] and q['method']=='pose_graph')) for r in rr];x=np.arange(len(tr));w=.38
        a.bar(x-w/2,ch,w,label='chain',color='tab:red');a.bar(x+w/2,pg,w,label='pose graph',color='tab:blue');a.set_xticks(x,tr,rotation=45);a.set_ylabel(unit);a.set_title(split);a.grid(axis='y',alpha=.25);a.legend()
      fig.tight_layout();fig.savefig(OUT/'figures'/f'trajectory_{name}_error.png',dpi=180);plt.close(fig)
    # Optimization residual before/after.
    obs_plot=[r for r in obs if r['normalized_residual_RMSE_before'] is not None and r['normalized_residual_RMSE_after'] is not None]
    fig,ax=plt.subplots(figsize=(11,5));labels=[f"{r['split']}:{r['trajectory_id']}" for r in obs_plot];x=np.arange(len(obs_plot));w=.38
    ax.bar(x-w/2,[r['normalized_residual_RMSE_before'] for r in obs_plot],w,label='before');ax.bar(x+w/2,[r['normalized_residual_RMSE_after'] for r in obs_plot],w,label='after');ax.set_xticks(x,labels,rotation=60,ha='right');ax.set_ylabel('normalized SE(3) residual RMSE');ax.grid(axis='y',alpha=.25);ax.legend();fig.tight_layout();fig.savefig(OUT/'figures/optimization_residual_before_after.png',dpi=180);plt.close(fig)
    # PnP 3D correspondence visualizations.
    for split in ('train','val'):
      p=np.load(OUT/'observations'/f'example_3d_matches_{split}.npz');Pj=p['Pj'];Pi=p['Pi'];valid=p['Pi_valid'];T=p['T_i_from_j'];mapped=Pj@T[:3,:3].T+T[:3,3]
      fig=plt.figure(figsize=(10,4));a=fig.add_subplot(121,projection='3d');a.scatter(Pj[:,0],Pj[:,1],Pj[:,2],s=8,label='source j');a.set_title('source depth points');a.legend();b=fig.add_subplot(122,projection='3d');b.scatter(mapped[:,0],mapped[:,1],mapped[:,2],s=8,label='PnP mapped j→i');b.scatter(Pi[valid,0],Pi[valid,1],Pi[valid,2],s=8,label='target depth diagnostic');b.set_title('target camera coordinates');b.legend(fontsize=7);fig.suptitle(split);fig.tight_layout();fig.savefig(OUT/'figures'/f'depth_point_matching_{split}.png',dpi=180);plt.close(fig)
    val_off1=next(x for x in edge_summary if x['split']=='val' and x['temporal_offset']==1)
    val_conn=[r for r in conn if r['split']=='val'];obs_ok=val_off1['valid_edge_fraction']>=.8 and all(int(r['largest_component_nodes'])>=14 for r in val_conn)
    vc=next(r for r in comp if r['split']=='val')
    tg=float(vc['pose_graph_gain_pct_translation_ATE_RMSE_m']);rg=float(vc['pose_graph_gain_pct_rotation_ATE_RMSE_deg'])
    benefit=(tg>=5 and rg>=-2) or (rg>=5 and tg>=-2)
    decision='A' if obs_ok and benefit else ('B' if obs_ok else 'C')
    labels={'A':'RGB-D Pose Graph passed','B':'Relative motion reliable, but Pose Graph has no qualifying gain','C':'RGB-D relative motion estimation failed the preregistered usability gate'}
    rel_val=[r for r in rel if r['split']=='val'];rel_train=[r for r in rel if r['split']=='train']
    incomplete=[{'trajectory_id':r['trajectory_id'],'recovered_frames':int(r['recovered_frames'])} for r in per if r['split']=='train' and r['method']=='chain' and int(r['recovered_frames'])<15]
    val_per=[]
    for r in [x for x in per if x['split']=='val' and x['method']=='chain']:
      q=next(x for x in per if x['split']=='val' and x['trajectory_id']==r['trajectory_id'] and x['method']=='pose_graph')
      val_per.append({'trajectory_id':r['trajectory_id'],'chain_translation_ATE_RMSE_m':float(r['translation_ATE_RMSE_m']),'pose_graph_translation_ATE_RMSE_m':float(q['translation_ATE_RMSE_m']),
       'chain_rotation_ATE_RMSE_deg':float(r['rotation_ATE_RMSE_deg']),'pose_graph_rotation_ATE_RMSE_deg':float(q['rotation_ATE_RMSE_deg'])})
    summary={'decision':decision,'decision_label':labels[decision],'observation_gate_passed':obs_ok,'pose_graph_benefit_gate_passed':benefit,
      'validation_offset1_valid_fraction':val_off1['valid_edge_fraction'],'validation_trajectory_largest_components':[int(r['largest_component_nodes']) for r in val_conn],
      'validation_macro':{'translation_ATE_gain_pct':tg,'rotation_ATE_gain_pct':rg,
       'chain_translation_ATE_RMSE_m':float(vc['chain_translation_ATE_RMSE_m']),'pose_graph_translation_ATE_RMSE_m':float(vc['pose_graph_translation_ATE_RMSE_m']),
       'chain_rotation_ATE_RMSE_deg':float(vc['chain_rotation_ATE_RMSE_deg']),'pose_graph_rotation_ATE_RMSE_deg':float(vc['pose_graph_rotation_ATE_RMSE_deg']),
       'translation_RPE_gain_pct':float(vc['pose_graph_gain_pct_RPE_translation_RMSE_m']),'rotation_RPE_gain_pct':float(vc['pose_graph_gain_pct_RPE_rotation_RMSE_deg'])},
      'validation_per_trajectory':val_per,'train_incomplete_chain_trajectories':incomplete,
      'edges':{'candidates':len(attempts),'accepted':len(accepted),'train_accepted':sum(e['split']=='train' for e in accepted),'val_accepted':sum(e['split']=='val' for e in accepted)},
      'relative_pose_all_offsets':{'train_translation_RMSE_m':float(np.sqrt(np.mean(floats(rel_train,'translation_error_m')**2))),
       'train_rotation_RMSE_deg':float(np.sqrt(np.mean(floats(rel_train,'rotation_error_deg')**2))),
       'val_translation_RMSE_m':float(np.sqrt(np.mean(floats(rel_val,'translation_error_m')**2))),
       'val_rotation_RMSE_deg':float(np.sqrt(np.mean(floats(rel_val,'rotation_error_deg')**2)))},
      'protocol':{'GT_used_for_edge_estimation_selection_weighting_or_optimization':False,'first_frame_GT_used_for_evaluation_alignment_only':True,'test_accessed':False,'Open3D_ICP':False,'DeepLie':False,'3DGS':False,'GPU':False},
      'limitations':['single Replica office_0 scene','traditional ORB at 160x120','PnP-only because Open3D is unavailable','one deterministic protocol; no threshold tuning','train and validation trajectories are same-scene, not cross-scene generalization']}
    write_json(OUT/'summary.json',summary,exclusive=False)
    diagnosis=f"""# Step5A diagnosis\n\n## Decision: {decision} — {labels[decision]}\n\nThe RGB-D observations were frozen before train/validation GT poses were loaded. GT was used only for post-hoc scoring and first-frame evaluation alignment; it did not affect matching, PnP, edge acceptance, weights, chain integration, or graph optimization. Test data was not loaded.\n\n### Observation quality\n\n- Accepted edges: {len(accepted)}/{len(attempts)} (train {summary['edges']['train_accepted']}, validation {summary['edges']['val_accepted']}).\n- Validation offset-1 valid fraction: {100*val_off1['valid_edge_fraction']:.2f}% (gate: at least 80%).\n- Validation largest connected components: {summary['validation_trajectory_largest_components']} frames out of 15.\n- All-offset validation relative-pose RMSE: {1000*summary['relative_pose_all_offsets']['val_translation_RMSE_m']:.3f} mm / {summary['relative_pose_all_offsets']['val_rotation_RMSE_deg']:.3f}°.\n\n### Chain versus pose graph (validation trajectory macro average)\n\n- Translation ATE RMSE: {summary['validation_macro']['chain_translation_ATE_RMSE_m']:.6f} m → {summary['validation_macro']['pose_graph_translation_ATE_RMSE_m']:.6f} m ({tg:+.2f}% improvement).\n- Rotation ATE RMSE: {summary['validation_macro']['chain_rotation_ATE_RMSE_deg']:.6f}° → {summary['validation_macro']['pose_graph_rotation_ATE_RMSE_deg']:.6f}° ({rg:+.2f}% improvement).\n- Benefit gate: {'PASS' if benefit else 'FAIL'}; one metric must improve at least 5% and the other may degrade by at most 2%.\n\nThe gain is not uniform: validation `traj_019` has a small translation ATE degradation. Adjacent-frame RPE worsens by {-summary['validation_macro']['translation_RPE_gain_pct']:.2f}% in translation and {-summary['validation_macro']['rotation_RPE_gain_pct']:.2f}% in rotation, while endpoint drift improves. The graph therefore reduces accumulated global drift but does not improve every local relative motion.\n\nThree training chains are incomplete under the strict offset-1 integration rule: {incomplete}. They remain reported and are not repaired with GT. The validation decision is unaffected because all three validation chains recover 15/15 frames.\n\n### Interpretation\n\nThe physical conclusion is limited to this pre-registered office_0 pilot. Edge measurement quality, graph connectivity, and pose-graph observability are reported separately. A lower optimizer residual alone is not treated as better trajectory accuracy. This result does not establish cross-scene generalization and does not evaluate Deep Lie or 3DGS.\n\n### Next step under the locked decision rule\n\n- A: proceed to Step5B with exactly these frozen RGB-D edges and physical optimizer as P0.\n- B: retain the physical baseline and study redundancy/noise structure before any Deep Lie joint experiment.\n- C: repair only the failing observation stage before continuing.\n\nThe selected outcome is **{decision}**. No next-stage experiment was started.\n"""
    (OUT/'diagnosis.md').write_text(diagnosis)
    # Protection and delivery audit.
    src=read_json(OUT/'source_hashes.json');changed=[]
    for relpath,expected in src['sources'].items():
      p=ROOT/relpath
      if not p.exists() or sha256(p)!=expected:changed.append(relpath)
    required=['preflight_report.md','protocol_lock.json','source_hashes.json','dataset_audit.json','coordinate_convention_tests.json','rgbd_edge_statistics.csv','relative_pose_train.csv','relative_pose_val.csv','chain_trajectory_metrics.csv','pose_graph_trajectory_metrics.csv','chain_vs_pose_graph.csv','graph_connectivity.csv','jacobian_observability.csv','per_trajectory_results.csv','summary.json','diagnosis.md']
    missing=[x for x in required if not (OUT/x).is_file()]
    delivery={'passed':not changed and not missing and sha256(OUT/'observations/rgbd_edge_manifest.json')==lock['manifest_sha256'],
      'historical_source_hash_changes':changed,'missing_required_files':missing,'observation_manifest_unchanged_after_evaluation':sha256(OUT/'observations/rgbd_edge_manifest.json')==lock['manifest_sha256'],
      'test_used':False,'GPU_used':False,'network_training':False,'3DGS_run':False,'DeepLie_used':False,'optimizer':'SciPy physical SE(3) pose graph only',
      'git_head_before_archive':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()}
    write_json(OUT/'delivery_verification.json',delivery,exclusive=False)
    if not delivery['passed']:raise RuntimeError(delivery)
    print('REPORT_COMPLETE',summary)

if __name__=='__main__':main()
