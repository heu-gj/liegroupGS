"""One fixed analytical design from TRAIN only; no validation/test selection."""
from common import *

def main():
    setup();split=read(PREV/'split_proposal.json');ids=split['recommended']['frame_ids']['train'];manifest=read(DATA)
    byid={f['frame_id']:f for f in manifest['frames'] if f['frame_id'] in set(ids)}
    p=torch.tensor([byid[i]['T_c2w'] for i in ids])[...,:3,3];normalizer=PositionNormalizer.from_training_positions(p);D=normalizer.length_m;units=[];factors={'S':.25,'M':1/math.sqrt(3),'L':math.sqrt(5)}
    for s,factor in factors.items():
        for multiple in (1.,math.sqrt(2)):
            wavelength=D*factor*multiple
            for axis in range(3):
                k=[0.,0.,0.];k[axis]=2*math.pi/wavelength
                units.append(dict(scale=s,axis='XYZ'[axis],wavelength_m=wavelength,frequency_cycles_per_m=1/wavelength,wavevector_rad_per_m=k,wavevector_normalized_rad=[v*D for v in k],phase_at_train_center_rad=0.,phase_in_world_coordinates_rad=-sum(k[i]*normalizer.center_m[i] for i in range(3))))
    cfg=dict(project='GridCell-SE3-LiePose',stage='Step01',design_version='fixed_axis_dual_incommensurate_v1',design_selection='one analytical design, no search or validation/test-based tuning',seed=2026112801,coordinate=dict(world='Y-up',camera='OpenCV',pose='T_c2w',twist='omega_v',update='right'),split_status='proposal_only_not_applied_test_not_evaluated',train_frame_ids=ids,train_count=len(ids),source_manifest=str(DATA),source_manifest_sha256=sha(DATA),source_split_sha256=sha(PREV/'split_proposal.json'),normalizer=dict(center_m=normalizer.center_m,length_m=D,method='TRAIN mean and isotropic TRAIN AABB diagonal',forward='u=(p-c_train)/D_train',inverse='p=D_train*u+c_train',train_min_m=p.amin(0),train_max_m=p.amax(0),train_axis_std_m=p.std(0,unbiased=False)),scale_wavelength_factors=factors,units=units,position_dim=36,rotation_dim=9,joint_dim=45,trainable_parameter_count=0,frequency_mode='fixed',rotation_encoding='row_major_vec(R)/sqrt(2)',future_frequency_interface='encode_with_wavevectors is functional; frequency_mode learning raises NotImplementedError in this stage',thresholds=dict(float64_action_max_abs=1e-10,float64_group_max_abs=1e-9,float64_near_pi_roundtrip_max_abs=1e-8,float32_max_abs=5e-5,autograd_jacobian_max_abs=1e-9,central_difference_step=1e-6,central_difference_jacobian_max_abs=2e-6,rank_relative_cutoff=1e-9,rank_absolute_cutoff=1e-12,position_rank_required=3,joint_rank_required=6,normalized_axis_response_min_engineering=0.02,normalized_condition_max_engineering=1000.,alias_feature_RMS_distance_below=0.01,alias_physical_distance_above_m=0.1,frequency_closure_relative_tolerance=1e-8),reference_twist_scales=dict(rotation_rad=math.radians(5),translation_m=.05),alias_probe_scope='TRAIN/validation pairs, synthetic TRAIN-range samples, deterministic axis scans; no global finite-precision uniqueness guarantee',test_policy='No test coordinates extracted or encoded. Formal split not frozen; no final blind test is run.')
    model=GridCell3D.from_config(native(cfg));assert model.output_dim==36 and model.learned_parameter_count==0
    assert all(torch.linalg.matrix_rank(model.selected_wavevectors((s,)))==3 for s in model.scales)
    write('frequency_design.json',cfg)
    configpath=ROOT/'configs/gridcell_se3/step01_prototype/fixed_frequency.json'
    with configpath.open('x') as f:json.dump(native(cfg),f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
    write('design_freeze.json',dict(frequency_design_sha256=sha(OUT/'frequency_design.json'),config_sha256=sha(configpath),freeze_unix_time=time.time(),frozen_before_validation=True,used_pose_ids=ids,validation_pose_ids_used_for_design=[],test_pose_ids_used=[],formal_split_applied=False,frozen_scope='prototype frequencies, normalization, thresholds and seeds; not formal experiment split'))
    write('cpu_environment.json',dict(python=sys.version,executable=sys.executable,platform=platform.platform(),torch=torch.__version__,numpy=np.__version__,torch_threads=torch.get_num_threads(),default_dtype=str(torch.get_default_dtype()),CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES'],CUDA_initialized=torch.cuda.is_initialized(),training_steps=0,pose_optimization_steps=0,Gaussian_updates=0,renderer_calls=0))
    print('FROZEN TRAIN-ONLY DESIGN',len(ids),'D_m',D,'wavelengths_m',[(s,D*factors[s],D*factors[s]*math.sqrt(2)) for s in factors],flush=True)
if __name__=='__main__':main()
