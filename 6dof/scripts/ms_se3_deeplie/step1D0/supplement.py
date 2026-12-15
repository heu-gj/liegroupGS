from candidates import *
def main():
    x,meta,_=probes();ts=se3_exp(x);zero=torch.zeros(6)
    center=POINTS.mean(0);p=POINTS-center;cov=p.T@p
    _,e=torch.linalg.eigh(cov);critical=[]
    for i in range(3):
        axis=e[:,i];r=so3_exp(math.pi*axis);t=from_rt(r,center-r@center)
        g=torch.autograd.functional.jacobian(lambda u:loss('A',t@se3_exp(u*D)),zero)
        h=torch.autograd.functional.hessian(lambda u:loss('A',t@se3_exp(u*D)),zero)
        critical.append(dict(axis=val(axis),pose=val(t),pose_not_identity=maxerr(t,torch.eye(4)),gradient_norm=float(g.norm()),loss=float(loss('A',t)),hessian_eigenvalues=val(torch.linalg.eigvalsh(h))))
    # All probes: SPD-field eigenvalues, energy Hessian, and metric-continuity diagnostics.
    fields=[];hmins=[];qrchecks=[]
    for i,t in enumerate(ts):
        u=se3_log(t)/D;m=metric_b(u)
        hb=torch.autograd.functional.hessian(lambda z:(b_feature_u(z)**2).sum(),u)
        hmins.append(float(torch.linalg.eigvalsh(hb).min()))
        fields.append(dict(index=i,probe_id=meta[i]['id'],eigenvalues=val(torch.linalg.eigvalsh(m)),symmetry_error=float((m-m.T).abs().max()),score_hessian_min_eigenvalue=hmins[-1]))
    # A and D body metric is constant. Compare A with a matched single 6D SPD local metric.
    j=torch.autograd.functional.jacobian(lambda u:a_feature(se3_exp(u*D)),zero,vectorize=True);G=j.T@j
    matched=[]
    for t in ts:
        jj=torch.autograd.functional.jacobian(lambda u:a_feature(t@se3_exp(u*D)),zero,vectorize=True)
        matched.append(float((jj.T@jj-G).abs().max()))
    # Coordinate-change invariant check for pairwise relative scores, not Ad-invariance.
    anchor=ts.roll(17,0);g=ts.roll(7,0);inv_errors={}
    for n in NAMES:
        a=loss(n,inverse(anchor)@ts);b=loss(n,inverse(g@anchor)@(g@ts))
        inv_errors[n]=maxerr(a,b)
    ad_scores={}
    g0=se3_exp(torch.tensor([.3,.2,-.1,.4,-.2,.7]));t0=se3_exp(torch.tensor([.2,-.1,.3,.1,.2,-.1]))
    for n in NAMES:
        ad_scores[n]=dict(original_score=float(loss(n,t0)),conjugated_score=float(loss(n,g0@t0@inverse(g0))),absolute_change=float((loss(n,t0)-loss(n,g0@t0@inverse(g0))).abs()))
    # Fixed metric continuity near zero, finite-difference differentiability at arbitrary additive u.
    mzero=metric_b(zero);cont=[]
    direction=torch.tensor([1.,-2.,3.,-1.,2.,1.]);direction/=direction.norm()
    for radius in [1e-12,1e-8,1e-4,.1,1.,10.,100.]:
        u=radius*direction;mm=metric_b(u);jf=torch.autograd.functional.jacobian(b_feature_u,u)
        cont.append(dict(normalized_radius=radius,metric_origin_difference=float((mm-mzero).norm()),feature_jacobian=spectral(jf)))
    write('supplemental_geometry_audit.json',dict(A_pi_critical_points=critical,A_body_metric=val(G),A_body_metric_eigenvalues=val(torch.linalg.eigvalsh(G)),A_constant_body_metric_max_error=max(matched),
      A_increment_limit='exact point constraints but same local Riemannian geometry as one fixed 6D SPD in right body coordinates; no local information gain over a matched single-SPD model',
      B_metric_per_probe=fields,B_score_additive_hessian_min_eigenvalue=stats(hmins),B_metric_continuity=cont,
      joint_left_transform_pairwise_relative_loss_errors=inv_errors,conjugation_invariance_negative_controls=ad_scores,
      exact_pi_Log_gradient_warning='autograd baseline/B value selects a one-sided principal branch; not a globally defined gradient at cut',
      all_new_models_parameter_count=0))
    print('A critical gradients', [r['gradient_norm'] for r in critical]);print('B Hessian min',min(hmins));print('A metric constant',max(matched))
def maxerr(a,b):return float((a-b).abs().max())
if __name__=='__main__':setup();main()
