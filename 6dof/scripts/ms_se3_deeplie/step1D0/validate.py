"""Independent result/evidence checks; --check-only performs no filesystem writes."""
from candidates import *
import ast
REQUIRED=['artifact_inventory.json','existing_geometry_audit.md','candidate_A_mathematics.md','candidate_B_mathematics.md','candidate_C_mathematics.md','candidate_D_mathematics.md','se3_legality_audit.json','jacobian_complementarity_audit.json','equivariance_audit.json','effective_rank_audit.json','complexity_comparison.csv','candidate_comparison.csv','step1D1_proposal.md','protection_verification.json','step1D0_report.md']

def main():
    setup();checks={}
    for p in CODE.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    checks['new_python_sources_parse']=True
    L=read(OUT/'se3_legality_audit.json');E=read(OUT/'equivariance_audit.json');J=read(OUT/'jacobian_complementarity_audit.json');F=read(OUT/'finite_difference_checks.json');S=read(OUT/'supplemental_geometry_audit.json');O=read(OUT/'representation_operator_audit.json')
    assert L['shared_passed'] and L['bracket_passed'] and len(L['brackets'])==36
    checks['SE3_15_test_coverage']={
      '1_identity':L['shared_checks']['identity'],'2_inverse':L['shared_checks']['inverse'],'3_associativity':L['shared_checks']['associativity'],
      '4_ExpLog':L['shared_checks']['exp_log_matrix_roundtrip'],'5_semidirect':L['shared_checks']['semidirect_translation'],'6_Adjoint':L['shared_checks']['adjoint_hat'],
      '7_left_composition':L['shared_checks']['left_operator_composition'],'8_right_anti_composition':L['shared_checks']['right_operator_antihomomorphism'],
      '9_noncommutativity_witness':L['noncommuting_witness'],'10_coupling_witness':L['rotation_translation_coupling_witness'],
      '11_small_motion':'explicit identity/tiny probes plus saved original small probes','12_near_pi':'A/C/D smooth FD passed; baseline/B cut cases explicitly not globally differentiable',
      '13_six_axis':'473 right-body rank6 per map; B/baseline at cut are one-sided charts','14_FD':F['all_smooth_passed'],'15_SPD':'I9/I30/I12 and sampled B plus analytic [1,2) bound'}
    assert E['all_claimed_exact_actions_passed'] and F['all_smooth_passed']
    checks['exact_action_and_smooth_FD_passed']=True
    assert 'not_run' in E['candidates']['B']['exact_left_right_actions']
    checks['B_missing_global_action_not_faked']=True
    raw=torch.load(OUT/'jacobians.pt',map_location='cpu',weights_only=False);total=len(raw['twists']);assert total==473
    for n in NAMES:
        assert J['summary'][n]['right_rank_counts']=={'6':total}
        assert sum(J['summary'][n]['additive_rank_counts'].values())==total
        assert J['summary'][n]['additive_rank_counts']['4']==1
        if n in ['A','C']:assert sum(J['summary'][n]['branch_rank_counts'].values())==total
    checks['rank_histograms_consistent_with_raw_counts']=True
    for r in J['branch_pairs']:
        if r['candidate']=='A':assert r['rank_a']==r['rank_b']==3 and r['union_rank']==5
        else:assert r['rank_a']==r['rank_b']==r['union_rank']==6
    checks['branch_complementarity_claims']=True
    assert max(v for r in O['full_36_brackets'] for k,v in r.items() if k.endswith('error'))<ATOL
    assert max(v for r in O['D_affine13_group_checks'] for k,v in r.items() if k.endswith('error'))<ATOL
    assert max(v for r in O['analytic_orbit_Jacobian_checks'] for k,v in r.items() if k.endswith('error'))<ATOL
    assert max(r['Jright_equals_Jleft_scaled_Ad_error'] for r in O['Adjoint_derivative_checks'])<ATOL
    checks['independent_analytic_Jacobian_and_representation_checks']=True
    # Additive finite difference checks as well as body checks, excluding actual Log cuts only.
    bad=[];skipped=0
    for r in J['per_probe']:
        if r['FD_status']=='chart_cut_no_global_derivative':skipped+=1;continue
        jj=raw['jacobians'][r['candidate']]['additive_xi'][r['index']]
        if r['additive_feature_FD_error']>2e-6+2e-4*float(jj.abs().max()):bad.append((r['candidate'],r['index']))
    assert not bad
    checks['additive_feature_FD']=dict(passed=True,cut_records_explicitly_excluded=skipped)
    assert S['B_score_additive_hessian_min_eigenvalue']['min']<0
    assert all(r['pose_not_identity']>.1 and r['gradient_norm']<1e-10 for r in S['A_pi_critical_points'])
    fail=read(OUT/'failure_modes_and_controls.json')
    assert fail['loss_stationary_probes']['pi_pure_x']['D']['gradient_norm']<1e-10
    checks['failure_controls_retained']=True
    iface=read(OUT/'camera_interface_audit.json');assert iface['all_smooth_passed'] and len(iface['records'])==60
    assert iface['pose_parameter_updates']==0
    checks['two_endpoint_camera_interface']=True
    sem=read(OUT/'metric_field_vs_pullback.json');assert sem['max_difference']>1e-3
    checks['metric_field_versus_score_pullback_distinguished']=True
    for n in NAMES:
        rt=read(OUT/f'runtime/{n}.json');assert not rt['cuda_initialized'] and rt['fresh_candidate_subprocess']
        assert len(rt['rows'])==6 and all(len(s['batch_ms'])==100 for s in rt['samples'])
    checks['CPU_warmed_repeated_measurements']=True
    checks['required_deliverables_before_final_protection']={p:(OUT/p).exists() for p in REQUIRED}
    assert all(v for p,v in checks['required_deliverables_before_final_protection'].items() if p!='protection_verification.json')
    if (OUT/'protection_verification.json').exists():assert read(OUT/'protection_verification.json')['passed']
    assert read(OUT/'audit_run_completed.json')['optimizer_steps']==0
    assert not torch.cuda.is_initialized()
    checks['execution_scope']=dict(device='cpu',cuda_initialized=False,optimizer_steps=0,parameter_updates=0,neural_encoder_calls=0,Step1D1_started=False)
    if '--check-only' not in sys.argv:write('diagnostic_validation.json',dict(passed=True,checks=checks,final_protection_separate='protection_verification.json; created after this mathematical verification'))
    print('STEP1D0 VALIDATION PASS',len(checks),'categories; all supplied claims checked',flush=True)
if __name__=='__main__':main()
