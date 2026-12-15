from common import *
import ast,importlib.util
REQUIRED=['replica_data_audit.json','pose_distribution.json','coordinate_convention.md','split_proposal.json','noise_protocol.json','reusable_modules.md','risk_register.md','step00_report.md']

def main():
    setup();checks={}
    for f in CODE.glob('*.py'):ast.parse(f.read_text(),filename=str(f))
    checks['new_sources_parse']=True
    a=read(OUT/'replica_data_audit.json');v=a['captures'][1];p=read(OUT/'pose_distribution.json');s=read(OUT/'split_proposal.json');n=read(OUT/'noise_protocol.json');hist=read(OUT/'historical_experiment_audit.json')
    assert v['pose_entries']==v['image_files']==v['depth_files']==300 and len(v['trajectory_counts'])==20
    assert not v['hash_mismatch_ids'] and not v['exact_RGB_duplicates'] and not v['exact_depth_duplicates'] and v['image_pose_ID_unique']
    assert v['intrinsic_shape_consistent'] and v['K_principal_point_matches_half_resolution'] and abs(v['hfov_deg']-80)<1e-10
    assert v['c2w_w2c_inverse_max_error']<1e-12 and v['rotation_orthogonality_max']<1e-12 and v['GL_CV_conversion_max_error']<1e-12
    checks['actual_RGBD_ID_K_c2w_w2c_checks']=True
    assert p['adjacent_twist_normalized_spectrum']['numerical_rank']==6 and p['adjacent_twist_normalized_spectrum']['energy_entropy_rank']<4
    assert len(p['adjacent_steps'])==280 and len(p['trajectory_stats'])==20 and p['closed_endpoint_trajectory_count']==0
    assert not p['duplicate_pose_pairs'] and not p['anomalous_pose_ids'] and p['capture_angle_recovery_max_error_deg']<1e-4
    checks['nonuniform_six_axis_support_not_overclaimed']=True
    al=read(OUT/'depth_alignment_audit.json');rgb=read(OUT/'RGB_depth_association_audit.json');assert al['pairs']==560 and rgb['pairs']==280 and rgb['correct_better_pairs']==280
    assert rgb['correct_RGB_reprojection_MAE']['mean']<rgb['wrong_RGB_negative_control_MAE']['mean']
    checks['actual_multiview_depth_and_RGB_negative_control']=True
    fs=read(DATA/'transforms.json')['frames'];proposed=s['recommended']['frame_ids'];quarantine=s['recommended']['quarantine_frame_ids'];ids=set()
    for label,group in proposed.items():assert not ids.intersection(group);ids.update(group)
    assert ids|set(quarantine)==set(f['frame_id'] for f in fs) and not ids.intersection(quarantine) and s['recommended']['counts']==dict(train=210,val=44,test=44)
    labels={i:label for label,group in proposed.items() for i in group}
    for tr in set(f['trajectory_id'] for f in fs):assert len({labels[f['frame_id']] for f in fs if f['trajectory_id']==tr and f['frame_id'] in labels})==1
    dist=np.load(OUT/'pose_pairwise_distances.npz');td,rd=dist['translation_m'],dist['rotation_deg']
    assert not any(td[i,j]<=.1 and rd[i,j]<=10 for i,j in itertools.combinations(sorted(ids),2) if labels[i]!=labels[j])
    checks['split_ids_disjoint_trajectory_blocked_and_guard_clear']=True
    samples=np.load(OUT/'noise_audit_samples.npz')
    for r in n['records']:
        assert abs(r['physical_translation_m']['rms']-r['translation_target_RMS_m'])<1e-12 and abs(r['rotation_geodesic_deg']['rms']-r['rotation_target_RMS_deg'])<1e-9
        key=f'seed{r["seed"]}_{int(r["translation_target_RMS_m"]*1000)}mm_{r["rotation_target_RMS_deg"]}deg';x=torch.tensor(samples[key+'_xi_omega_v']);dt=torch.tensor(samples[key+'_delta_T'])
        assert float((se3_exp(x)-dt).abs().max())<1e-12 and float((se3_exp(se3_log(dt))-dt).abs().max())<1e-12
    checks['generated_legal_right_SE3_noise_statistics']=True
    # Independently compare both actual legacy/MS twist conventions from source functions.
    spec=importlib.util.spec_from_file_location('readonly_legacy_se3',ROOT/'6dof/src/cameras/se3.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    twists=torch.tensor([[0.]*6,[1e-10,-2e-10,3e-10,.1,-.1,.2],[.2,-.3,.4,.1,.2,-.1],[math.pi-1e-7,0.,0.,.1,-.2,.3]])
    new=se3_exp(twists);old=module.se3_exp(torch.cat((twists[:,3:],twists[:,:3]),-1));compat=float((new-old).abs().max());assert compat<1e-10
    checks['legacy_rho_phi_and_new_omega_v_adapter_max_error']=compat
    assert len(hist['stages'])==14 and len(hist['checkpoints'])==19 and all(r['hash_matches'] and not r['loaded'] for r in hist['checkpoints'])
    stage={r['stage']:r for r in hist['stages']};assert stage['6DOF-2A']['uses_Replica_pixels']
    assert all(not stage[label]['uses_Replica_pixels'] for label in ['MS Step1B','MS Step1C','MS Step1D.0'])
    checks['source_experiment_and_checkpoint_scope_verified']=True
    extra=read(OUT/'additional_Replica_capture_audit.json');assert sorted(r['N'] for r in extra['captures'])==[300,840] and all(not r['hash_mismatch'] and not r['shape_mismatch'] for r in extra['captures'])
    checks['all_four_project_Replica_captures_inspected']=True
    assert all((OUT/name).is_file() and (OUT/name).stat().st_size>0 for name in REQUIRED)
    assert not torch.cuda.is_initialized();checks['execution_scope']=dict(training_steps=0,camera_optimization_steps=0,Gaussian_updates=0,GPU_initialized=False,old_network_forward_calls=0,Step1_started=False)
    if (OUT/'protection_verification.json').exists():assert read(OUT/'protection_verification.json')['passed']
    if '--check-only' not in sys.argv:write('diagnostic_validation.json',dict(passed=True,checks=checks,full_history_protection_separate='protection_verification.json',check_count=len(checks)))
    print('GRIDCELL STEP00 VALIDATION PASS',len(checks),'categories',flush=True)
if __name__=='__main__':main()
