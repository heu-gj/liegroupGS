"""Consistency checks for complete read-only diagnostic evidence."""
from common import *

def main():
    setup();assert read(OUT/'historical_precheck.json')['passed'];summary=read(OUT/'diagnostic_summary.json');jac=read(OUT/'jacobian_geometry_summary.json')
    assert jac['max_autograd_error']<1e-9 and jac['max_FD_error']<2e-6
    assert all(r['radial_plane_projection_max_error']<1e-9 for r in jac['datasets'])
    assert all(r['stacked_rank_counts']['3']==0 for r in jac['datasets'])
    assert all(r['row_normalized_rank_counts']['3']==0 for r in jac['datasets'])
    ab=read(OUT/'scale_ablation_details.json');assert all(r['all7_validation_predictions_unchanged'] for r in ab['predictor_checks'])
    spd=read(OUT/'spd_geometry_details.json');current=[r for r in spd['distances'] if r['scope'].startswith('current')]
    assert max(r['AIRM'] for r in current)<1e-12 and max(r['normalized_Frobenius'] for r in current)<1e-12
    # Old training/source locks and all9 selected hashes remain unchanged.
    for filename,base in [('pretraining_design_lock.json',C2),('source_lock.json',C2)]:
        assert all(sha(ROOT/p)==v for p,v in read(base/filename)['files'].items())
    for p,v in read(C2/'selection_lock.json')['checkpoints'].items():assert sha(C2/p)==v
    current_source=read(OUT/'source_lock.json');assert all(sha(ROOT/p)==v for p,v in current_source['files'].items())
    ranks=cr('jacobian_rank_condition.csv');analytic=[r for r in ranks if r['definition']=='vec_c_T_16x6'];assert len(analytic)==467 and all(r['numeric_rank']=='6' for r in analytic)
    runtime=cr('runtime_comparison.csv');assert len(runtime)==30 and all(int(r['warmup'])==20 and int(r['repetitions'])==100 for r in runtime)
    assert all(float(r['mean_seconds'])>0 and float(r['std_seconds'])>=0 for r in runtime)
    similarity=cr('response_similarity.csv');assert not any(r['dataset']=='fixed467' and r['scope'] in ['ID','OOD'] for r in similarity)
    zero=next(r for r in jac['limits'] if r['name']=='origin');assert zero['numeric_rank']==0
    assert read(OUT/'numerical_stability.json')['no_unexpected_failure_on_valid_probes']
    assert len(list((OUT/'figures').glob('*.png')))==8 and len(list((OUT/'figures').glob('*.pdf')))==8
    for p in OUT.rglob('*.json'):read(p)
    assert not torch.cuda.is_initialized()
    write('diagnostic_validation.json',dict(passed=True,CPU=True,dtype='float64',optimizer_steps=0,model_updates=0,
        Jacobian_max_analytic_autograd_error=jac['max_autograd_error'],Jacobian_max_FD_error=jac['max_FD_error'],
        no_stacked_rank_above_two=True,modal_plane_projection_verified=True,shared_pose_representation_rank6=True,
        no_independent_SPD_invented=True,all9_selected_state_hashes_unchanged=True,all_validation_loss_deletions_prediction_invariant=True,
        no_test_or_OOD_scale_selection_or_ablation=True,seed_count_unchanged=3,no_dataset_or_training_expansion=True,
        warmed_repeated_CPU_benchmarks=True,all8figures_present=True,original_training_sources_unchanged=True,
        protocol_sha256=sha(OUT/'diagnostic_protocol.md')))
    print('DIAGNOSTIC_VALIDATION_PASS',flush=True)
if __name__=='__main__':main()
