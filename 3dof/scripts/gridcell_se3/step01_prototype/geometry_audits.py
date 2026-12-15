"""Analytic/autograd/finite-difference Jacobians and data-support diagnostics."""
from common import *
import itertools

def main():
    setup();cfg,grid=load_frozen();pose=GridPoseEncoding(grid);groups=dataset_groups();syn=synthetic_poses();D=grid.normalizer.length_m;ds=torch.diag(torch.tensor([math.radians(5)]*3+[.05]*3));rows=[];allJ={};mins=[]
    for label,(ids,Ts) in list(groups.items())+[('synthetic',(list(range(len(syn))),syn))]:
        jacs=pose.right_jacobians(Ts);allJ[label]=jacs
        for i,T in enumerate(Ts):
            branches={b:dict(raw=spectrum(j[i]),reference_scaled=spectrum(j[i]@ds)) for b,j in jacs.items()}
            intrinsic=spectrum(grid.position_jacobian(T[:3,3]));rows.append(dict(group=label,frame_id=ids[i],position_m=T[:3,3],rotation_geodesic_from_identity_deg=float(geodesic_distance(torch.eye(3),T[:3,:3])*180/math.pi),branches=branches,intrinsic_position=intrinsic))
    selected=[]
    for label,(ids,Ts) in groups.items():
        for i in np.linspace(0,len(Ts)-1,12,dtype=int):selected.append((label,ids[i],Ts[i]))
    for i in list(range(0,96,12))+list(range(96,len(syn))):selected.append(('synthetic',i,syn[i]))
    autodiff=[];h=cfg['thresholds']['central_difference_step'];E=torch.eye(6)*h
    for label,frameid,T in selected:
        fn=lambda xi:pose(right_update(T,xi));Jauto=torch.autograd.functional.jacobian(fn,torch.zeros(6),vectorize=True);Janalytic=pose.right_jacobians(T)['joint'];Jfd=torch.stack([(fn(e)-fn(-e))/(2*h) for e in E],-1)
        autodiff.append(dict(group=label,frame_id=frameid,analytic_vs_autograd_max_abs=maxerr(Janalytic,Jauto),analytic_vs_central_difference_max_abs=maxerr(Janalytic,Jfd),autograd_finite=bool(torch.isfinite(Jauto).all())))
    ablations=[]
    for r in range(1,4):
        for scales in itertools.combinations(grid.scales,r):
            sub=GridCell3D.from_config(cfg,scales);m=GridPoseEncoding(sub);J=m.right_jacobians(groups['train'][1]);vals=torch.linalg.svdvals(J['joint']);ablations.append(dict(scales=scales,position_dimension=sub.output_dim,joint_dimension=m.output_dim,parameter_count=sum(p.numel() for p in m.parameters()),min_position_rank=min(spectrum(j)['numerical_rank'] for j in J['position']),min_joint_rank=min(spectrum(j)['numerical_rank'] for j in J['joint']),joint_singular_value_min_over_TRAIN=float(vals[:,-1].min()),joint_singular_value_max_over_TRAIN=float(vals[:,0].max())))
    representative=allJ['train']['joint'][0];metric=representative.T@representative;alpha=sum(float((2*math.pi/u['wavelength_m'])**2) for u in cfg['units'] if u['axis']=='X');expected=torch.diag(torch.tensor([1.]*3+[alpha]*3))
    alpha_scales={s:sum(float((2*math.pi/u['wavelength_m'])**2) for u in cfg['units'] if u['axis']=='X' and u['scale']==s) for s in grid.scales}
    metric_errors=[maxerr(j.T@j,expected) for v in allJ.values() for j in v['joint']]
    aggregate={label:{b:dict(min_numerical_rank=min(spectrum(j)['numerical_rank'] for j in branch),singular_values_min=torch.linalg.svdvals(branch).amin(0),singular_values_max=torch.linalg.svdvals(branch).amax(0),axis_norms_min=branch.norm(dim=-2).amin(0),axis_norms_max=branch.norm(dim=-2).amax(0)) for b,branch in jacs.items()} for label,jacs in allJ.items()}
    max_auto=max(r['analytic_vs_autograd_max_abs'] for r in autodiff);max_fd=max(r['analytic_vs_central_difference_max_abs'] for r in autodiff)
    scaled=representative@ds;scaled_s=torch.linalg.svdvals(scaled);engineering=dict(reference_rotation_rad=math.radians(5),reference_translation_m=.05,min_axis_response=float(scaled.norm(dim=0).min()),min_singular_value=float(scaled_s.min()),max_singular_value=float(scaled_s.max()),condition_number=float(scaled_s.max()/scaled_s.min()),minimum_axis_target=cfg['thresholds']['normalized_axis_response_min_engineering'],condition_target=cfg['thresholds']['normalized_condition_max_engineering'],universal_mathematical_theorem=False)
    passed=all(v['position']['min_numerical_rank']==3 and v['rotation']['min_numerical_rank']==3 and v['joint']['min_numerical_rank']==6 for v in aggregate.values()) and max_auto<cfg['thresholds']['autograd_jacobian_max_abs'] and max_fd<cfg['thresholds']['central_difference_jacobian_max_abs'] and all(a['min_joint_rank']==6 and a['min_position_rank']==3 for a in ablations)
    write('jacobian_audit.json',dict(passed=passed,definition='d z(T Exp(xi_omega_v))/d xi at xi=0',latent_metric='W=I45, after rotation branch scaling vec(R)/sqrt(2); position cos/sin unit amplitude',right_trivialized_position_formula='J_p=[0, Dphi(t) R]',right_trivialized_rotation_formula='J_R=[vec(R hat(e_a))/sqrt(2),0]',position_metric_formula='Dphi^T Dphi=sum_i k_i k_i^T = alpha I3',joint_metric_formula='J_T^T J_T=diag(I3, alpha I3)',metric_at_representative=metric,expected_metric=expected,constant_metric_max_abs_error=max(metric_errors),rotation_translation_local_cross_block_max_abs=float(metric[:3,3:].abs().max()),coupling_caveat='Zero first-order cross block is specific to independent branches and a right perturbation at xi=0. Finite SE(3) composition still couples rotation and translation through R v and V(omega)v.',alpha_total_per_m2=alpha,alpha_per_scale=alpha_scales,local_multiscale_metric_complementarity=False,local_metric_redundancy='Every scale has an isotropic constant pullback metric alpha_s I. Their sum only changes the translation weight relative to rotation; no extra tangent directions.',aggregate=aggregate,per_pose=rows,autograd_and_finite_difference=autodiff,max_analytic_vs_autograd=max_auto,max_analytic_vs_finite_difference=max_fd,scale_ablations=ablations,engineering_sensitivity=engineering,engineering_targets_met=engineering['min_axis_response']>=engineering['minimum_axis_target'] and engineering['condition_number']<=engineering['condition_target'],test_pose_count=0))
    cov={}
    for label,(ids,Ts) in groups.items():
        zp,zr=pose.branches(Ts);cov[label]=dict(position=covariance_spectrum(zp),rotation=covariance_spectrum(zr),joint=covariance_spectrum(torch.cat((zp,zr),-1)),position_axes_m=[stats(Ts[:,i,3]) for i in range(3)])
    tangent=[]
    ids,Ts=groups['train'];manifest=read(DATA);meta={f['frame_id']:f for f in manifest['frames'] if f['frame_id'] in set(ids)}
    for i in range(len(ids)-1):
        if meta[ids[i]]['trajectory_id']==meta[ids[i+1]]['trajectory_id']:tangent.append(se3_log(relative_pose(Ts[i],Ts[i+1])))
    tangent=torch.stack(tangent);tangent_scaled=tangent@torch.linalg.inv(ds);tangent_scaled-=tangent_scaled.mean(0)
    write('effective_rank.json',dict(definitions=dict(numerical_Jacobian_rank='singular values > max(1e-12, 1e-9*smax)',Jacobian_energy_entropy_rank='exp(-sum q log q), q=sigma^2/sum(sigma^2), pointwise derivative spectrum',Jacobian_singular_entropy_rank='exp(-sum p log p), p=sigma/sum(sigma), supplied separately',latent_covariance_effective_rank='entropy of centered feature sample covariance; depends on sampled positions/orientations, not local identifiability',motion_sample_rank='rank/entropy of centered observed consecutive body twists, not an encoding Jacobian'),Jacobian_representative=dict(position_raw=spectrum(allJ['train']['position'][0]),rotation_raw=spectrum(allJ['train']['rotation'][0]),joint_raw=spectrum(representative),joint_reference_scaled=spectrum(scaled)),latent_covariance=cov,TRAIN_adjacent_twist_sample_spectrum=spectrum(tangent_scaled),TRAIN_adjacent_step_count=len(tangent),weak_Y_axis_degeneracy=dict(pointwise_position_Jacobian_degenerate=False,sampling_axis_stds_m=cfg['normalizer']['train_axis_std_m'],explanation='Equal per-axis pointwise derivatives by construction do not create missing height/orientation observations; covariance and sampled motion can still be anisotropic.'),effective_rank_ge_6_is_universal_requirement=False,test_evaluated=False))
    print('JACOBIAN AUDIT',passed,'auto',max_auto,'FD',max_fd,'SV',torch.linalg.svdvals(representative).tolist(),'condition_scaled',engineering['condition_number'],flush=True)
if __name__=='__main__':main()
