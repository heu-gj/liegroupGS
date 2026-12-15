"""Read-only audit of existing 4A/4B/4C artifacts and actual executable definitions."""
from common import *
BASE=ROOT/'6dof/outputs'
STAGES=['se3_deeplie_gs_local_v1','se3_deeplie_constraint_audit_v1','se3_deeplie_crossview_loop_v1','se3_deeplie_diagnosis_v1','se3_deeplie_equivariance_attribution_v1']

def main():
    setup();paths=[];extract={}
    for stage in STAGES:
        base=BASE/stage
        paths+=list(base.glob('*.md'))+list(base.glob('*.json'))
        paths+=list((base/'config').glob('*.json'))+list((base/'scripts').glob('*.py'))
        # Relevant diagnostic summaries, locks and mechanism definitions, not old hash snapshots.
        paths += [p for p in (base/'audit').glob('*') if p.suffix in ['.md','.json'] and not any(x in p.name for x in ['protected_before','artifact_manifest','environment'])]
        extract[stage]=read(base/'summary.json')
    paths+=list((ROOT/'6dof/scripts/se3_deeplie_equivariance_attribution_v1').glob('*.py'))
    paths += [PREV/n for n in ['step1D0_report.md','candidate_A_mathematics.md','se3_legality_audit.json','jacobian_complementarity_audit.json','effective_rank_audit.json','step1D1_proposal.md','structural_equivalence_audit.json'] if (PREV/n).exists()]
    paths += [OLD_CODE/'candidates.py',OLD_CODE/'interface.py',ROOT/'6dof/src/ms_se3_deeplie_v1/se3_ops.py',ROOT/'6dof/src/ms_se3_deeplie_step1c/losses.py',ROOT/'6dof/src/se3_deeplie_v1/representation.py',ROOT/'6dof/src/cameras/se3.py']
    files=[]
    for p in sorted(set(paths)):
        s=p.read_text();files.append(dict(path=str(p),sha256=sha(p),size=p.stat().st_size,read_complete=True,lines=len(s.splitlines()),role='source' if p.suffix=='.py' else 'historical_result_or_design'))
    c=extract[STAGES[2]];b=extract[STAGES[1]];d=extract[STAGES[3]];att=extract[STAGES[4]]
    evidence=dict(
      fact_4A=dict(source=str(BASE/STAGES[0]/'loss_mechanism_audit.md'),objective='r=E(T)-E(T0), noisy reference; no independent observation; orthogonal gauge cancels Euclidean proximity'),
      fact_4B=dict(observation=b['RGBD_observation'],graph={k:v for k,v in b['graph'].items() if k not in ['components']},source=str(BASE/STAGES[1]/'summary.json')),
      fact_4C=dict(edge_counts=c['observation_edge_counts'],graph_before={k:c['graph_before'][k] for k in ['nodes','edges','component_count','component_sizes','cycle_rank','physical_relative_gauge_dimension']},graph_after={k:c['graph_after'][k] for k in ['nodes','edges','component_count','component_sizes','isolated_ids','cycle_rank','physical_relative_gauge_dimension']},cycle_stats=c['cycle_stats'],tail=c['geometry_tail_warning'],posthoc_cross_quality=c['cross_edge_quality_posthoc'],posthoc_all_quality=c['all_edge_quality_posthoc'],primary=c['primary_same4noisyanchor_comparison'],closure=c['C_model_closure_RMS_relative_to1sigma'],research_gate=c['research_gate'],source=str(BASE/STAGES[2]/'summary.json')),
      fact_diagnosis=dict(max_group_algebra_abs_error=d['max_group_algebra_abs_error'],main_finding=d['main_finding'],jacobian=d['jacobian'],spurious_gradient_ratios=d['C_satisfied_edge_false_force_over_own_noisy_initial_gradient_mean'],source=str(BASE/STAGES[3]/'summary.json')),
      fact_attribution=dict(algebra_max_errors=att['algebra_max_errors'],FD_all_passed=att['FD_all_passed'],H1=att['H1'],H2=att['H2'],H3=att['H3'],source=str(BASE/STAGES[4]/'summary.json')),
      source_disambiguation=dict(C_executable='optimize_pose_graph.py constructs LeftConstraint for C, despite base class RelativeConstraint retaining rejected right-action implementation',O_estimation='build_cross_edges.py -> rigid(Pj,Pi): estimates Oij directly from matched RGB-D; no absolute Tobs_i/Tobs_j stored or required',GT_scope='source optimize_pose_graph.py reads GT for metrics only; new audit does not execute that code',statistical_limits='single historical scene/short budget; P better translation than B, not uniformly better rotation; no causal superiority claim'))
    write('historical_evidence_extract.json',evidence)
    write('artifact_inventory.json',dict(date='2026-11-27',read_files=files,complete_read_count=len(files),new_code=str(CODE),new_outputs=str(OUT),history_read_only=True,no_historical_code_executed=True,
       payload_policy='saved synthetic val/test target matrices only after mathematical decision lock; saved RGB-D match arrays and fixed noisy cameras for read-only graph spectrum; no neural weights or Gaussian payloads loaded',
       no_GT_for_new_observations_or_weights=True,no_model_training=True))
    print('HISTORY SOURCE AUDIT',len(files),'complete files',flush=True)
if __name__=='__main__':main()
