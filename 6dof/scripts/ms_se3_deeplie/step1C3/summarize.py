"""Evidence-level conclusions; no forced equivalence of scalar responses and pose information."""
from common import *
import collections

def floats(rows,key):return [float(r[key]) for r in rows if r.get(key) not in ['',None,'unavailable']]

def main():
    setup();ranks=cr('jacobian_rank_condition.csv');angles=cr('jacobian_principal_angles.csv');sim=cr('response_similarity.csv');spectra=cr('response_spectrum.csv');spd=read(OUT/'spd_geometry_details.json');abl=read(OUT/'scale_ablation_details.json');jac=read(OUT/'jacobian_geometry_summary.json');runtime=cr('runtime_comparison.csv');allab=cr('scale_ablation_results.csv')
    angular=[]
    for dataset in sorted({r['dataset'] for r in angles}):
        for definition in ['scalar_input_row_space','diagnostic_modal_input_row_space','add_third_scalar_row']:
            for pair in sorted({r['pair'] for r in angles if r['definition']==definition}):
                rr=[r for r in angles if r['dataset']==dataset and r['definition']==definition and r['pair']==pair]
                values=[v for r in rr for v in json.loads(r['angles_deg'])]
                angular.append(dict(dataset=dataset,definition=definition,pair=pair,n_records=len(rr),angle_statistics=stats(values),
                    added_rank_counts=dict(collections.Counter(r['new_directions_from_b'] or 'undefined' for r in rr)),
                    shared_projection_statistics=stats(floats(rr,'shared_projection_fraction'))))
    ranksummary=[]
    for dataset in sorted({r['dataset'] for r in ranks}):
        for definition in sorted({r['definition'] for r in ranks if r['dataset']==dataset}):
            for subset in sorted({r['subset'] for r in ranks if r['dataset']==dataset and r['definition']==definition}):
                rr=[r for r in ranks if r['dataset']==dataset and r['definition']==definition and r['subset']==subset]
                ranksummary.append(dict(dataset=dataset,definition=definition,subset=subset,n=len(rr),ranks=dict(collections.Counter(r['numeric_rank'] for r in rr)),
                    entropy_rank=stats(floats(rr,'singular_entropy_rank')),nonzero_condition=stats(floats(rr,'nonzero_spectrum_condition'))))
    full=next(r for r in allab if r['scope']=='all_fixed467' and r['subset']=='S+M+L');withoutM=next(r for r in allab if r['scope']=='all_fixed467' and r['subset']=='S+L');withoutL=next(r for r in allab if r['scope']=='all_fixed467' and r['subset']=='S+M')
    validation_rows=[r for r in allab if r['scope'].startswith('val:')];assert all(float(r['joint_change_from_original'])==0 for r in validation_rows)
    # Loss scalar maps vanish along all angular directions: express analytic theorem separately from empirical SVD.
    findings=dict(actual_scalar_J_rank_at_most1=True,stacked_SML_J_rank_at_most2=True,shared_analytic_pose_J_rank6=True,
        modal_diagnostic_subspaces_identical_within_numerics=True,new_azimuthal_or_spatial_axes=False,
        scalar_gradients_can_differ_within_common_two_radial_energy_plane=True,
        nonlinear_response_not_just_constant_rescaling=True,
        removing_one_scalar_can_change_local_energy_response_but_not_frozen_prediction=True,
        independent_single_scale_training_performance='unavailable: no matched S-only/M-only/L-only trained checkpoints',
        independent_B_C_task_comparison_source='Frozen prior A/B/C results; C is single radial control, not the best of trained S/M/L variants')
    decision=dict(primary='B_limited_local_response_complementarity_without_verified_task_benefit',
        explanation='Actual scalar row directions and curve shapes differ; subsets can resolve two radial modal energies locally. No new spatial-axis information, and original scalar losses alone do not encode all6 DOF. Fully trained best-single-scale comparison is absent; do not claim it has been disproved or validated.',
        A='Not established: matched single-scale training benefit evidence unavailable.',
        B='Supported for limited local scalar/energy response differences; task benefit remains unverified.',
        C='Shared latent/metric and angular information are redundant, but blanket claim all normalized scalar responses/J row lines identical is contradicted. Do not force an unqualified C label.',
        D='No structural seed instability found; same xi has exactly same frozen responses. Different residual distributions produce expected variation.')
    write('diagnostic_summary.json',dict(date='2026-11-27',status='analysis_complete_pending_final_protection_and_report',CPU=True,optimizer_steps=0,parameter_updates=0,
        findings=findings,classification=decision,rank_summaries=ranksummary,principal_angle_summaries=angular,
        full_fixed_ablation=full,remove_M_fixed_ablation=withoutM,remove_L_fixed_ablation=withoutL,
        validation_ablation_geometry_changes_exactly_zero=True,no_test_scale_ablation=True,
        max_autograd_J_error=jac['max_autograd_error'],max_FD_J_error=jac['max_FD_error'],
        original_geometry=read(OUT/'artifact_inventory.json')['original_task_means'],
        recommendation='Current single nonlinear SPD remains main baseline; D is a nonlinear-response research control. Next causal question requires separately authorized matched-budget single-band retraining, not extra read-only masking.',
        evidence_gap=['independent single-band predictors under equal training/compute budget','native CPU tensor peak for isolated functions','causal attribution of similar aggregate task scores'],
        no_automatic_training_or_next_stage=True))
    # Strict numerical, not training: all fixed source probes plus zero/nearzero are finite.
    X,_=fixed();agg=Aggregation('D',CFG);checks=[]
    for tag,x in [('original467',X),('old_origin',torch.zeros(1,6)),('old_nearzero',torch.ones(1,6)*1e-9)]:
        T=se3_exp(x);back=se3_exp(se3_log(T));j=exact_jacobian(x)
        assert torch.isfinite(T).all() and torch.isfinite(back).all() and torch.isfinite(agg.terms(x)).all() and torch.isfinite(j).all()
        checks.append(dict(scope=tag,n=len(x),finite=True,matrix_roundtrip_error=float((T-back).abs().max())))
    malformed=[]
    for value,label in [(float('nan'),'NaN'),(float('inf'),'Inf')]:
        x=torch.zeros(1,6);x[0,0]=value
        try:
            y=agg.terms(x);malformed.append(dict(input=label,raises=False,finite_output=bool(torch.isfinite(y).all()),status='invalid input propagates nonfinite; not an accepted pose or success'))
        except Exception as e:malformed.append(dict(input=label,raises=True,error=repr(e),status='invalid input rejected'))
    write('numerical_stability.json',dict(existing_finite_probe_checks=checks,invalid_input_propagation_diagnostics=malformed,
        invalid_tests_not_in_statistics=True,near_pi_no_crosscut_derivative_claim=True,
        no_unexpected_failure_on_valid_probes=True,zero_loss_derivative_rank0_expected=True))
    print('SUMMARY_COMPLETE',decision['primary'],flush=True)
if __name__=='__main__':main()
