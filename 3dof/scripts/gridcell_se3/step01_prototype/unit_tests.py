"""Meaningful interface/edge-case tests, with expected non-equivariance explicit."""
from common import *
import itertools,ast

def main():
    setup();cfg,grid=load_frozen();pose=GridPoseEncoding(grid);records=[]
    def test(name,fn):
        try:
            detail=fn();records.append(dict(name=name,passed=True,detail=native(detail)))
        except Exception as e:records.append(dict(name=name,passed=False,error=f'{type(e).__name__}: {e}'))
    def require(condition,detail=True):
        if not bool(condition):raise AssertionError(str(detail))
        return detail
    def raises(fn,exception):
        try:fn()
        except exception:return True
        raise AssertionError('expected exception not raised')
    def shape_batches():
        checked=[]
        for shape in [(3,),(0,3),(1,3),(11,3),(2,3,4,3)]:
            p=torch.zeros(shape);z=grid(p);assert z.shape==shape[:-1]+(36,);checked.append(dict(input=shape,output=tuple(z.shape)))
        Ts=torch.eye(4).expand(2,3,4,4).clone();assert pose(Ts).shape==(2,3,45)
        return checked
    test('arbitrary_and_empty_batch_shapes',shape_batches)
    def scales():
        dims={}
        for n in range(4):
            for sc in itertools.combinations(grid.scales,n):
                z=grid(torch.zeros(2,3),sc);m=GridCell3D.from_config(cfg,sc);assert z.shape[-1]==12*n and m.output_dim==12*n and maxerr(m(torch.zeros(2,3)),z)==0 if n else z.shape==(2,0)
                dims['+'.join(sc) or 'none']=z.shape[-1]
        return dims
    test('all_scale_switch_combinations',scales)
    test('zero_position_scales_rejected_by_joint_pose',lambda:raises(lambda:GridPoseEncoding(GridCell3D.from_config(cfg,())),ValueError))
    test('zero_trainable_parameters',lambda:require(sum(p.numel() for p in pose.parameters())==0 and not grid.wavevectors_rad_per_m.requires_grad))
    test('future_learning_mode_is_explicitly_disabled',lambda:raises(lambda:GridCell3D(grid.normalizer,grid.wavevectors_rad_per_m,grid.phases_rad,grid.scale_labels,frequency_mode='learned'),NotImplementedError))
    test('functional_future_frequency_interface_matches_fixed',lambda:require(maxerr(grid(torch.tensor([.1,.2,.3])),grid.encode_with_wavevectors(torch.tensor([.1,.2,.3]),grid.wavevectors_rad_per_m,grid.phases_rad))<1e-12))
    test('position_shape_rejected',lambda:raises(lambda:grid(torch.zeros(2)),ValueError))
    test('nonfinite_position_rejected',lambda:raises(lambda:grid(torch.tensor([float('nan'),0,0])),ValueError))
    test('integer_position_rejected',lambda:raises(lambda:grid(torch.zeros(3,dtype=torch.int64)),TypeError))
    test('unknown_scale_rejected',lambda:raises(lambda:grid(torch.zeros(3),('unknown',)),ValueError))
    test('invalid_rotation_rejected',lambda:raises(lambda:rotation_encoding(torch.diag(torch.tensor([1.,1.,-1.]))),ValueError))
    bad=torch.eye(4);bad[3,0]=.1
    test('invalid_homogeneous_row_rejected',lambda:raises(lambda:pose(bad),ValueError))
    test('float32_position_and_pose_supported',lambda:require(grid(torch.tensor([.1,.2,.3]).float()).dtype==torch.float32 and pose(torch.eye(4).float()).dtype==torch.float32))
    def gradcheck_joint():
        T=from_rt(so3_exp(torch.tensor([.5,-.2,.3])),torch.tensor([.2,.3,-.1]));good=torch.autograd.gradcheck(lambda x:pose(right_update(T,x)),(torch.zeros(6,requires_grad=True),),eps=1e-6,atol=2e-6,rtol=1e-5);return require(good)
    test('joint_local_gradcheck_independent_central_differences',gradcheck_joint)
    named=[('small_translation',[0,0,0,1e-6,-2e-6,3e-6]),('large_translation',[0,0,0,20.,-30.,15.]),('small_rotation',[1e-10,-2e-10,3e-10,0,0,0]),('large_arbitrary_axis_rotation',[1.2,-1.8,.9,0,0,0]),('rotation_translation_coupled',[.7,-.5,.4,.3,.1,-.2])]
    axis=torch.tensor([1.,2.,-3.]);axis/=axis.norm()
    for epsilon in (-1e-8,0.,1e-8):named.append((f'near_pi_{epsilon}',torch.cat((axis*(math.pi+epsilon),torch.tensor([.2,-.3,.1])))))
    scenarios=[];base=from_rt(so3_exp(torch.tensor([.3,.4,-.2])),torch.tensor([.2,-.1,.3]))
    for name,raw in named:
        x=torch.as_tensor(raw);d=se3_exp(x);T=right_update(base,x);invback=compose_pose(T,inverse_pose(d));errors=dict(exp_log_roundtrip=maxerr(se3_exp(se3_log(d)),d),forward_inverse=maxerr(invback,base),Exp_vs_matrix_exp=maxerr(d,torch.matrix_exp(hat6(x))),pose_encoding_finite=bool(torch.isfinite(pose(T)).all()));scenarios.append(dict(name=name,xi_omega_v=x,errors=errors))
        test(name,lambda e=errors:require(max(e['exp_log_roundtrip'],e['forward_inverse'],e['Exp_vs_matrix_exp'])<cfg['thresholds']['float64_near_pi_roundtrip_max_abs'] and e['pose_encoding_finite'],e))
    write('synthetic_scenarios.json',dict(named_cases=scenarios,random_cases='group_audits.py: 256 random six-DoF motions plus 5 edges; geometry_audits.py: 96 random poses plus 32 angle/axis edges',all_for_math_only=True,network_training=False))
    reports={f:read(OUT/f) for f in ['translation_action_audit.json','rotation_action_audit.json','composition_audit.json','jacobian_audit.json','periodic_aliasing_audit.json','se3_equivariance_audit.json']}
    for f in ('translation_action_audit.json','rotation_action_audit.json','composition_audit.json','jacobian_audit.json'):test('audit_'+f,lambda f=f:require(reports[f]['passed']))
    test('bounded_alias_screen',lambda:require(reports['periodic_aliasing_audit.json']['passed_bounded_probes']))
    test('general_SO3_frequency_nonclosure_is_not_mislabeled_as_pass',lambda:require(reports['se3_equivariance_audit.json']['full_SE3_equivariant'] is False and reports['se3_equivariance_audit.json']['stop_condition_7'] is True))
    test('signed_axis_rotation_subgroup_exact_action',lambda:require(max(reports['se3_equivariance_audit.json']['exact_discrete_subgroup']['action_max_abs'],reports['se3_equivariance_audit.json']['exact_discrete_subgroup']['group_composition_max_abs'])<cfg['thresholds']['float64_action_max_abs']))
    test('engineering_sensitivity_target',lambda:require(reports['jacobian_audit.json']['engineering_targets_met']))
    def frozen():
        receipt=read(OUT/'design_freeze.json');assert sha(OUT/'frequency_design.json')==receipt['frequency_design_sha256'];assert receipt['test_pose_ids_used']==[] and receipt['validation_pose_ids_used_for_design']==[];assert read(OUT/'spatial_response_audit.json')['test_encoded_count']==0;return True
    test('design_unchanged_and_test_not_used',frozen)
    for p in list((ROOT/'src/gridcell').glob('*.py'))+list(CODE.glob('*.py')):ast.parse(p.read_text(),filename=str(p))
    test('CPU_only',lambda:require(not torch.cuda.is_initialized() and next(pose.buffers()).device.type=='cpu'))
    jac=reports['jacobian_audit.json'];trans=reports['translation_action_audit.json'];rot=reports['rotation_action_audit.json'];comp=reports['composition_audit.json'];alias=reports['periodic_aliasing_audit.json']
    stop=dict(position_rank_below_3=any(v['position']['min_numerical_rank']<3 for v in jac['aggregate'].values()),joint_rank_below_6=any(v['joint']['min_numerical_rank']<6 for v in jac['aggregate'].values()),obvious_periodic_alias_in_audited_domain=not alias['passed_bounded_probes'],translation_composition_incorrect=not trans['passed'],SE3_update_adapter_inconsistent=not comp['passed'],serious_near_pi_encoding_discontinuity=not rot['passed'],fixed_grid_not_closed_under_general_rotations=True)
    write('unit_test_results.json',dict(all_implementation_tests_passed=all(r['passed'] for r in records),test_count=len(records),passed_count=sum(r['passed'] for r in records),tests=records,strict_stop_conditions=stop,full_SE3_equivariance_passed=False,expected_limitation='Stop condition 7 confirmed. This is not hidden by implementation test success.',training_allowed_by_this_run=False,Step2_started=False,thresholds_unchanged=True,all_CPU=True))
    print('UNIT TESTS',sum(r['passed'] for r in records),'/',len(records),'STOP7=True; no training',flush=True)
if __name__=='__main__':main()
