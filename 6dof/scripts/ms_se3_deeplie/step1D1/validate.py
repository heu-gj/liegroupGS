"""Independent verification of saved mathematical evidence, no training or optimization."""
from common import *
import ast
REQUIRED=['artifact_inventory.json','A_vs_P_equivalence.csv','jacobian_equivalence.csv','hessian_curvature_comparison.csv','multi_scale_stop_decision.md','historical_6dof_evidence_audit.md','observation_driven_geometry_design.md','se3_residual_derivation.md','graph_quality_requirements.md','deeplie_role_reassessment.md','next_pilot_protocol.md','protection_verification.json','step1D1_report.md']
def rows(name):
    with (OUT/name).open() as f:return list(csv.DictReader(f))
def main():
    setup();checks={}
    for p in CODE.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    checks['new_python_syntax']=True
    eq=read(OUT/'structural_equivalence_audit.json');lock=read(OUT/'multiscale_decision_lock.json');proto=read(OUT/'equivalence_protocol.json')
    assert len(lock['gates'])==10 and not lock['passed_all'] and lock['decision']=='close_current_multiscale_structure_route'
    assert lock['locked_before_ID_OOD_payload_reads'] and not lock['test_or_OOD_labels_used']
    for p,h in lock['source_sha256'].items():assert sha(p)==h,(p,'source lock mismatch')
    for s in ['val','test']:assert read(OUT/f'{s}_descriptive_source.json')['payload_read_after_decision_sha256']==sha(OUT/'multiscale_decision_lock.json')
    checks['selection_locked_before_ID_OOD_descriptions']=True
    assert eq['global_variable_SPD_identity_max_error']<1e-9 and eq['constant_body_pullback_G_max_error']<1e-9
    assert eq['fixed_G_score_difference_max']>1 and eq['P_historical_formula_reproduction_error']<1e-9
    checks['exact_variable_SPD_but_not_global_fixed_G_equivalence']=True
    vals=rows('A_vs_P_equivalence.csv');jj=rows('jacobian_equivalence.csv');hh=rows('hessian_curvature_comparison.csv')
    assert len(vals)==3*(483+384+1920) and len(jj)==len(hh)==3*535
    for split,scope,n in [('val','ID',384),('test','ID',576),('test','OOD',1344)]:
        assert sum(r['split']==split and r['scope']==scope and r['object_a']=='A' and r['reference_b']=='P' for r in vals)==n
    checks['function_and_derivative_CSV_coverage']=dict(values=len(vals),Jacobian_pairs=len(jj),Hessian_pairs=len(hh),task_accuracy=False)
    raw=torch.load(OUT/'raw_derivatives.pt',map_location='cpu',weights_only=False);assert len(raw['records'])==535
    U=raw['U'];G=raw['GA'];J0=raw['J0'];assert float((U.T@U-torch.eye(6)).abs().max())<1e-10 and float((J0.T@J0-G).abs().max())<1e-10
    for rr in raw['records']:
        assert spectral(rr['J']['A'])['numeric_rank']==6
        assert float((rr['J']['A'].T@rr['J']['A']-G).abs().max())<1e-9
        for n in ['P','A','Aeq']:assert torch.isfinite(rr['J'][n]).all() and torch.isfinite(rr['Hessians'][n]).all()
    cv=read(OUT/'curvature_validation.json');assert cv['all_passed'] and len(cv['checks'])==60 and max(cv['origin_identities'].values())<1e-10
    fd=read(OUT/'finite_difference_validation.json');assert fd['all_smooth_passed'] and len(fd['cut_cases_explicit'])>0
    checks['original_and_common_output_geometry_and_FD']=True
    assert all(r['A_cost']>1e-3 and r['A_scalar_gradient_norm']<1e-10 for r in lock['A_critical_points'])
    assert any(not r['passed'] for r in lock['gates'] if r['id']==4)
    checks['negative_results_and_pi_counterexamples_retained']=True
    for k,v in eq['A_actions'].items():assert v<1e-9
    r=read(OUT/'se3_residual_numeric_audit.json');assert r['all_passed'] and len(r['records'])==14
    checks['SE3_action_and_residual_derivation']=True
    g=read(OUT/'graph_information_audit.json');assert g['existing_edges']==1347 and g['nodes']==210 and g['information_rank_counts']=={'6':1347}
    assert g['gauge_dimension_topological_lower_bound']==24 and g['gauge_HV_relative_residual']<1e-10
    sp=g['spectra'];assert sp['unanchored_geometry']['nullity']==24 and sp['one_anchor_geometry']['nullity']==18 and sp['one_anchor_per_component_geometry']['nullity']==0
    assert sp['one_anchor_per_component_geometry']['rank']==1236
    gt=torch.load(OUT/'graph_information_tensors.pt',map_location='cpu',weights_only=False)
    H=gt['H'];assert float((H-H.T).abs().max())<1e-7 and float(torch.linalg.eigvalsh(H).min())>-1e-6
    checks['full_6N_information_spectrum_and_gauge']=True
    ad=read(OUT/'noisy_pose_precision_adapter.json');assert ad['translation_change']==0 and ad['rotation_entry_max_correction']<1e-6 and not ad['history_state_modified']
    assert (OUT/'development/graph_attempt02_precision_evidence/graph_numerical_precision_diagnostic.json').exists()
    checks['precision_adapter_and_failed_original_evidence_preserved']=True
    evidence=read(OUT/'historical_evidence_extract.json');assert evidence['fact_4C']['graph_before']['component_count']==18 and evidence['fact_4C']['graph_after']['component_count']==4
    assert len(evidence['fact_4C']['primary'])==4
    checks['history_facts_distinct_from_new_optimization']=True
    for p in REQUIRED:
        if p!='protection_verification.json':assert (OUT/p).is_file(),p
    assert all((OUT/p).stat().st_size>0 for p in REQUIRED if (OUT/p).exists())
    checks['required_delivery_files_except_pending_protection']=True
    assert not torch.cuda.is_initialized()
    checks['execution_scope']=dict(optimizer_steps=0,network_updates=0,pose_graph_solves=0,Gaussian_updates=0,teacher_forward_calls=0,GPU_initialized=False,next_pilot='not_run')
    if (OUT/'protection_verification.json').exists():assert read(OUT/'protection_verification.json')['passed']
    if '--check-only' not in sys.argv:write('diagnostic_validation.json',dict(passed=True,checks=checks,final_protection='see protection_verification.json'))
    print('STEP1D1 VALIDATION PASS',len(checks),'categories',flush=True)
if __name__=='__main__':main()
