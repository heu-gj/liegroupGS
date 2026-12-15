"""CPU group/adapter/continuity audits; no fitted model or optimizer."""
from common import *
import importlib.util,itertools

def translation_audit(cfg,grid):
    gen=torch.Generator().manual_seed(2026112802);D=grid.normalizer.length_m;c=torch.tensor(grid.normalizer.center_m)
    p=c+torch.randn(256,3,generator=gen)*D;d1=torch.randn(256,3,generator=gen)*.2*D;d2=torch.randn(256,3,generator=gen)*D
    rows={}
    for scales in [('S',),('M',),('L',),('S','M','L')]:
        z=grid(p,scales);m1=grid.translation_action(d1,scales);m2=grid.translation_action(d2,scales);m12=grid.translation_action(d1+d2,scales);G=grid.translation_generators(scales)
        action=maxerr(grid(p+d1,scales),(m1@z[...,None]).squeeze(-1));composition=maxerr(m12,m2@m1);roundtrip=maxerr((grid.translation_action(-d1,scales)@m1@z[...,None]).squeeze(-1),z)
        brackets={f'{i}{j}':float((G[i]@G[j]-G[j]@G[i]).abs().max()) for i in range(3) for j in range(3)}
        rows['+'.join(scales)]=dict(output_dim=z.shape[-1],single_action_max_abs=action,two_step_feature_update_max_abs=maxerr(grid(p+d1+d2,scales),(m2@m1@z[...,None]).squeeze(-1)),composition_max_abs=composition,roundtrip_max_abs=roundtrip,generator_skew_max_abs=float((G+G.transpose(-1,-2)).abs().max()),all_generator_commutator_errors=brackets,generator_vs_matrix_exp_max_abs=maxerr(torch.matrix_exp(torch.einsum('d,dij->ij',d1[0],G)),m1[0]),orthogonality_max_abs=maxerr(m1.transpose(-1,-2)@m1,torch.eye(z.shape[-1]).expand_as(m1)))
    tol=cfg['thresholds']['float64_action_max_abs'];passed=all(max(r['single_action_max_abs'],r['two_step_feature_update_max_abs'],r['composition_max_abs'],r['roundtrip_max_abs'],r['generator_skew_max_abs'],r['generator_vs_matrix_exp_max_abs'],r['orthogonality_max_abs'],max(r['all_generator_commutator_errors'].values()))<tol for r in rows.values())
    write('translation_action_audit.json',dict(passed=passed,scope='Exact R^3 translation representation only',formula='phi(p+d)=blockdiag Rot(k_i dot d) phi(p); M(d1+d2)=M(d2)M(d1)',generator_formula='G_a=blockdiag k_ia [[0,-1],[1,0]]',dtype='float64',sample_count=256,threshold=tol,scales=rows))

def composition_audit(cfg):
    gen=torch.Generator().manual_seed(2026112803);n=256;x=torch.randn(n,6,generator=gen);x[:,:3]*=.7;x[:,3:]*=.4
    special=torch.tensor([[0.]*6,[1e-12,-2e-12,3e-12,.1,-.2,.3],[math.pi-1e-8,0,0,.3,-.2,.1],[0,math.pi,0,-.1,.4,.2],[0,0,math.pi+1e-8,.4,.2,-.1]])
    x=torch.cat((x,special));A=se3_exp(x);B=synthetic_poses(n=len(x))[:len(x)];C=se3_exp(torch.randn(len(x),6,generator=gen)*.2);I=torch.eye(4).expand_as(A)
    Hij=relative_pose(A,B);Hjk=relative_pose(B,C);Hik=relative_pose(A,C);g=relative_pose_left(A,B);ax=(adjoint(A)@x[...,None]).squeeze(-1)
    spec=importlib.util.spec_from_file_location('_gridcell_legacy_camera_audit',ROOT/'6dof/src/cameras/se3.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    cov=torch.randn(6,6,generator=gen);cov=cov@cov.T;P=twist_permutation();wrong=old.se3_exp(x)
    err=dict(exp_vs_torch_matrix_exp=maxerr(A,torch.matrix_exp(hat6(x))),exp_log_matrix_roundtrip=maxerr(se3_exp(se3_log(A)),A),pose_inverse=maxerr(A@inverse_pose(A),I),associativity=maxerr((A@B)@C,A@(B@C)),relative_chain=maxerr(Hij@Hjk,Hik),relative_reconstruction=maxerr(A@Hij,B),closed_loop=maxerr(Hij@Hjk@relative_pose(C,A),I),left_relative_reconstruction=maxerr(g@A,B),left_right_relative_conversion=maxerr(A@Hij@inverse_pose(A),g),adjoint_conjugacy=maxerr(A@se3_exp(x)@inverse_pose(A),se3_exp(ax)),adjoint_compose=maxerr(adjoint(A@B),adjoint(A)@adjoint(B)),left_right_update_conversion=maxerr(left_update(A,ax),right_update(A,x)),legacy_exp_adapter=maxerr(A,old.se3_exp(omega_v_to_v_omega(x))),legacy_log_adapter=maxerr(se3_exp(v_omega_to_omega_v(old.se3_log(A))),A),legacy_update_adapter=maxerr(right_update(A,x),old.update_pose(A,omega_v_to_v_omega(x))),legacy_relative=maxerr(Hij,old.relative_pose(A,B)),permutation_involution=maxerr(v_omega_to_omega_v(omega_v_to_v_omega(x)),x),covariance_permutation=maxerr(covariance_to_other_twist_order(cov),P@cov@P.T),covariance_permutation_roundtrip=maxerr(covariance_to_other_twist_order(covariance_to_other_twist_order(cov)),cov))
    a=torch.tensor([0.,math.pi/2,0,0,0,0]);b=torch.tensor([0.,0.,0.,1.,0,0]);Ta,Tb=se3_exp(a),se3_exp(b)
    noncomm=dict(rotation_then_translation_world_displacement=(Ta@Tb)[:3,3],translation_then_rotation_world_displacement=(Tb@Ta)[:3,3],compose_vs_swapped_max_abs=maxerr(Ta@Tb,Tb@Ta),naive_twist_addition_max_abs=maxerr(se3_exp(a+b),Ta@Tb),coupled_Exp_translation=se3_exp(a+b)[:3,3],raw_v=(a+b)[3:],Exp_translation_minus_raw_v_norm=float((se3_exp(a+b)[:3,3]-(a+b)[3:]).norm()),wrong_unadapted_legacy_max_abs=maxerr(A,wrong))
    basis=torch.eye(6);comm_errors={f'{i}{j}':maxerr(hat6(basis[i])@hat6(basis[j])-hat6(basis[j])@hat6(basis[i]),hat6(lie_bracket(basis[i],basis[j]))) for i in range(6) for j in range(6)}
    x32=x.float();T32=se3_exp(x32);f32=dict(matrix_roundtrip=maxerr(se3_exp(se3_log(T32)),T32),inverse=maxerr(T32@inverse_pose(T32),torch.eye(4).float().expand_as(T32)))
    tol=cfg['thresholds']['float64_group_max_abs'];passed=max(err.values())<tol and max(comm_errors.values())<tol and max(f32.values())<cfg['thresholds']['float32_max_abs'] and noncomm['compose_vs_swapped_max_abs']>.5
    write('composition_audit.json',dict(passed=passed,dtype='float64 with separate float32 smoke',sample_count=len(x),threshold=tol,errors=err,all_36_Lie_brackets_max_abs=comm_errors,noncommutativity_and_semidirect_counterexample=noncomm,float32=f32,adapter=dict(new='omega_v',legacy='v_omega',permutation=P,legacy_source=str(ROOT/'6dof/src/cameras/se3.py'),legacy_source_sha256=sha(ROOT/'6dof/src/cameras/se3.py'),math_source_sha256=sha(ROOT/'6dof/src/ms_se3_deeplie_v1/se3_ops.py'))))

def rotation_audit(cfg):
    T=synthetic_poses(n=256);R=T[:,:3,:3];enc=RotationEncoding();a=torch.tensor([.2,-.3,.4]);b=torch.tensor([-.5,.1,.2]);A,B=so3_exp(a),so3_exp(b)
    eps=1e-7;axis=torch.tensor([1.,2.,-3.]);axis/=axis.norm();Rm,Rp=so3_exp(axis*(math.pi-eps)),so3_exp(axis*(math.pi+eps));same_a=so3_exp(axis*.7);same_b=so3_exp(axis*(.7+2*math.pi))
    near=dict(epsilon_rad=eps,encoding_difference_norm=float((rotation_encoding(Rm)-rotation_encoding(Rp)).norm()),physical_geodesic_rad=float(geodesic_distance(Rm,Rp)),principal_Log_difference_norm=float((so3_log(Rm)-so3_log(Rp)).norm()),interpretation='Matrix feature is continuous. Principal Log must jump at pi; not used as the feature. No global smooth principal Log claimed.')
    err=dict(exp_log_matrix_roundtrip=maxerr(so3_exp(so3_log(R)),R),same_physical_rotation_feature=maxerr(rotation_encoding(same_a),rotation_encoding(same_b)),relative_reconstruction=maxerr(R@relative_rotation(R,A),A.expand_as(R)),left_action=maxerr(rotation_encoding(A@R),(enc.left_action(A)@rotation_encoding(R)[...,None]).squeeze(-1)),left_action_compose=maxerr(enc.left_action(B@A),enc.left_action(B)@enc.left_action(A)),local_metric_identity=maxerr(enc.right_jacobian(R).transpose(-1,-2)@enc.right_jacobian(R),torch.eye(3).expand(len(R),3,3)),geodesic_own_identity=float(geodesic_distance(R,R).max()))
    reflection=torch.diag(torch.tensor([1.,1.,-1.]));bad=torch.eye(3);bad[0,0]=2;invalid_rejected=not bool(rotation_matrix_validation(reflection)) and not bool(rotation_matrix_validation(bad))
    passed=max(err.values())<cfg['thresholds']['float64_near_pi_roundtrip_max_abs'] and near['encoding_difference_norm']<3*eps and invalid_rejected
    write('rotation_action_audit.json',dict(passed=passed,sample_count=len(R),output_dimension=9,formula='row-major vec(R)/sqrt(2); faithful SO(3) matrix embedding',matrix_encoding_errors=err,near_pi=near,rotation_noncommutativity_max_abs=maxerr(A@B,B@A),invalid_rotation_matrices_rejected=invalid_rejected,arbitrary_axes_and_small_angles_tested=True,exact_rotation_branch_action='Phi_R(QR)=(Q kron I3) Phi_R(R), row-major vectorization',position_grid_under_general_rotation='Not implied by this rotation branch; see se3_equivariance_audit.json'))

def discrete_grid_action(grid,Q,t):
    """Exact action only if signed frequencies close. Includes shifted origin."""
    K=grid.wavevectors_rad_per_m;c=torch.tensor(grid.normalizer.center_m);b=grid.phases_rad;B=torch.zeros(grid.output_dim,grid.output_dim)
    residuals=[]
    for i,k in enumerate(K):
        rotated=k@Q;diff=torch.stack(((K-rotated).norm(dim=-1),(K+rotated).norm(dim=-1)),0);flat=int(diff.argmin());signidx,j=divmod(flat,len(K));sign=1 if signidx==0 else -1;residuals.append(float(diff[signidx,j]/k.norm()))
        if residuals[-1]>1e-8:continue
        shift=k@(Q@c+t-c)+b[i]-sign*b[j];cs,sn=shift.cos(),shift.sin();rot=torch.stack((cs,-sn,sn,cs)).reshape(2,2);B[2*i:2*i+2,2*j:2*j+2]=rot@torch.diag(torch.tensor([1.,float(sign)]))
    return B,residuals

def equivariance_audit(cfg,grid):
    D=grid.normalizer.length_m;c=torch.tensor(grid.normalizer.center_m);gen=torch.Generator().manual_seed(2026112804)
    p=c+(torch.rand(1024,3,generator=gen)-.5)*2*D;q=c+(torch.rand(512,3,generator=gen)-.5)*2*D;X=grid(p).numpy();Xq=grid(q).numpy()
    def linear_span_probe(Q,t):
        # Closed-form projection for diagnosing existence of a constant action.
        # Discarded probe coefficients, NOT model training/encoder updates.
        y=grid(p@Q.T+t).numpy();yq=grid(q@Q.T+t).numpy();coef,res,rank,sv=np.linalg.lstsq(X,y,rcond=1e-12)
        return coef.T,dict(projection_RMS=float(np.sqrt(np.mean((X@coef-y)**2))),independent_probe_RMS=float(np.sqrt(np.mean((Xq@coef-yq)**2))),independent_probe_max_abs=float(np.max(np.abs(Xq@coef-yq))),source_span_rank=int(rank),source_span_condition_number=float(sv[0]/sv[-1]))
    I=torch.eye(3);z=torch.zeros(3);Q1=so3_exp(torch.tensor([.37,-.41,.23]));Q2=so3_exp(torch.tensor([-.19,.52,.31]));t1=torch.tensor([.17,-.11,.09])*D;t2=torch.tensor([-.12,.08,.21])*D
    cube1=so3_exp(torch.tensor([0.,0.,math.pi/2]));cube2=so3_exp(torch.tensor([math.pi/2,0.,0.]));B1,cr=discrete_grid_action(grid,cube1,t1);B2,_=discrete_grid_action(grid,cube2,t2);Bc,_=discrete_grid_action(grid,cube2@cube1,cube2@t1+t2)
    signed_discrete=dict(name='Proper signed-axis permutations (24-element cubic rotation subgroup), with arbitrary translations',frequency_residual_max=max(cr),action_max_abs=maxerr(grid(q@cube1.T+t1),(B1@grid(q)[...,None]).squeeze(-1)),group_composition_max_abs=maxerr(Bc,B2@B1),full_SO3=False)
    transB,transprobe=linear_span_probe(I,t1);rotB,rotprobe=linear_span_probe(Q1,z);seB,seprobe=linear_span_probe(Q1,t1)
    seB2,_=linear_span_probe(Q2,t2);seBc,_=linear_span_probe(Q2@Q1,Q2@t1+t2);rotB2,_=linear_span_probe(Q2,z);rotBc,_=linear_span_probe(Q2@Q1,z)
    _,residual=discrete_grid_action(grid,Q1,z)
    small=[]
    axis=torch.tensor([1.,2.,3.]);axis/=axis.norm()
    for angle in (1e-5,.001,.1,.7):
        _,probe=linear_span_probe(so3_exp(axis*angle),z);small.append(dict(angle_rad=angle,**probe))
    probe=dict(method='Closed-form least-squares projection onto the fixed feature span using synthetic points only; no encoder/network parameters or optimizer. Coefficients are diagnostic and discarded.',projection_points=1024,independent_probe_points=512,seed=2026112804,synthetic_domain='TRAIN center +/- TRAIN diagonal along each axis',translation_positive_control=transprobe,rotation=rotprobe,general_SE3=seprobe,rotation_projected_composition_relative_Frobenius=float(np.linalg.norm(rotBc-rotB2@rotB)/np.linalg.norm(rotBc)),SE3_projected_composition_relative_Frobenius=float(np.linalg.norm(seBc-seB2@seB)/np.linalg.norm(seBc)),small_rotation_probes=small)
    rows=[dict(case='A pure translation',analytic_action_exists=True,exact=True,group_composition=True,numerical_closure_RMS=transprobe['independent_probe_RMS'],scope='All R^3 translations'),dict(case='B arbitrary pure rotation on position grid',analytic_action_exists=False,exact=False,group_composition=False,numerical_closure_RMS=rotprobe['independent_probe_RMS'],scope='General SO(3); an exact discrete subgroup is reported separately'),dict(case='C general SE(3) on position/joint feature',analytic_action_exists=False,exact=False,group_composition=False,numerical_closure_RMS=seprobe['independent_probe_RMS'],scope='No constant finite-dimensional linear latent action for arbitrary rotations; physical T composition remains exact')]
    write('se3_equivariance_audit.json',dict(full_SE3_equivariant=False,expected_limitation_confirmed=any(r>cfg['thresholds']['frequency_closure_relative_tolerance'] for r in residual),stop_condition_7=True,position_encoding_invalidated=False,no_threshold_changed=True,analytic_reason='Independent complex exponentials require the signed frequency set to be invariant under R^T. A finite nonzero frequency set cannot contain every SO(3) orbit (a continuous sphere). Adding independent vec(R) features does not supply the missing t-dependent frequencies. Exact physical SE(3) updates are different from a linear action on these features.',cases=rows,general_rotation_matrix=Q1,general_rotation_relative_frequency_closure_errors=residual,exact_discrete_subgroup=signed_discrete,linear_span_diagnostics=probe,nonlinear_action_caveat='An abstract nonlinear action via an inverse coordinate decoder on an injective feature image is a different claim; it is not the constant action matrix audited here and is not implemented.',consequence='Do not describe this prototype as a full SE(3)-equivariant representation. No automatic training or Step2.'))

def main():
    setup();cfg,grid=load_frozen();translation_audit(cfg,grid);print('TRANSLATION AUDIT SAVED',flush=True);composition_audit(cfg);print('SE3 ADAPTER/COMPOSITION AUDIT SAVED',flush=True);rotation_audit(cfg);print('SO3 AUDIT SAVED',flush=True);equivariance_audit(cfg,grid);print('GENERAL ROTATION NON-CLOSURE AUDIT SAVED (EXPECTED LIMITATION)',flush=True)
if __name__=='__main__':main()
