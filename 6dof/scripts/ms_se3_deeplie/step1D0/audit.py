from candidates import *

def protocol():
    write('audit_protocol.json',dict(date='2026-11-27',stage='1D.0',device='cpu',dtype='float64',threads=2,optimizer_steps=0,model_updates=0,
      shared_twist_scale=val(D),algebra_atol=ATOL,rank_atol=1e-12,rank_rtol=RTOL,fd_step_normalized=FD_STEP,fd_atol=2e-6,fd_rtol=2e-4,
      primary_probes='exact original 467 saved twists; no ID/OOD interpretation or data-fit',edge_probes='six explicit analytic edge cases: 0,tiny,pi-/pi/pi+,2pi',
      candidates_fixed_before_calculation=dict(A=dict(points_m=val(POINTS),W='I9',branches='three point orbits'),B=dict(eta=ETA,M='I+eta*q/(1+q)^2 (Ku)(Ku)^T',K='swap normalized rotation/translation'),C=dict(Q=val(Q),W='I30',branches='three Gaussian second moment orbits'),D=dict(W='I12',feature='[(R-I)/sqrt(2)/theta,t/d]')),
      loss='same fixed historical pseudo-Huber delta2 for candidate scores; never rank candidates by loss magnitude',delta_squared=DELTA2,
      derivative_coordinates=['additive normalized xi: f(Exp(xi+D du))','right body normalized tangent: f(T Exp(D du))'],
      singular_chart_handling='2pi additive Exp chart singular is saved, not encoder DOF loss; Log-based baseline/B at pi cut has no global derivative, FD errors saved and marked chart_cut',
      selection='mathematical structure and fixed analytic probes only; no train/val/test checkpoint execution or labels',
      metric_cautions=['SPD M(x) does not imply invertible df or convex energy','all full 6D input row spaces are identical R6; top-three angles indicate sensitivity only','no deterministic pose feature adds observations'],
      runtime=dict(batch=128,warmup=20,repeats=100,windows=3,memory='fresh subprocess process RSS high-water, Python tracemalloc, output bytes; isolated native-tensor peak not available')))

def maxerr(a,b):return float((a-b).abs().max())
def legality(X,T):
    eye=torch.eye(4);a=T;b=T.roll(7,0);c=T.roll(31,0);R=a[:,:3,:3];s=a[:,:3,3]
    r=R@b[:,:3,:3];tr=(R@b[:,:3,3,None]).squeeze(-1)+s
    shared={
      'identity':maxerr(a@eye,a),'inverse':maxerr(a@inverse(a),eye),'associativity':maxerr((a@b)@c,a@(b@c)),
      'exp_log_matrix_roundtrip':maxerr(se3_exp(se3_log(a)),a),'exp_vs_matrix_exp':maxerr(a,torch.matrix_exp(hat6(X))),
      'semidirect_rotation':maxerr((a@b)[:,:3,:3],r),'semidirect_translation':maxerr((a@b)[:,:3,3],tr),
      'adjoint_hat':maxerr(hat6((adjoint(a)@X.roll(5,0)[...,None]).squeeze(-1)),a@hat6(X.roll(5,0))@inverse(a)),
      'adjoint_composition':maxerr(adjoint(a@b),adjoint(a)@adjoint(b)),
      'adjoint_exp_conjugacy':maxerr(a@b@inverse(a),se3_exp((adjoint(a)@se3_log(b)[...,None]).squeeze(-1))),
      'left_relative':maxerr(relative_left(a,b)@a,b),'right_relative':maxerr(a@relative_right(a,b),b)}
    rep=AnalyticalSE3Representation()
    shared.update(left_vec=maxerr(vec(b@a),rep.act(b,vec(a),action='left')),right_vec=maxerr(vec(a@b),rep.act(b,vec(a),action='right')),
       left_operator_composition=maxerr(rep.motion_matrix(b@c),rep.motion_matrix(b)@rep.motion_matrix(c)),
       right_operator_antihomomorphism=maxerr(rep.motion_matrix(b@c,action='right'),rep.motion_matrix(c,action='right')@rep.motion_matrix(b,action='right')))
    generators=hat6(torch.eye(6));brackets=[]
    for i,j in itertools.product(range(6),repeat=2):
        out=lie_bracket(torch.eye(6)[i],torch.eye(6)[j]);err=maxerr(generators[i]@generators[j]-generators[j]@generators[i],hat6(out))
        brackets.append(dict(i=i+1,j=j+1,structure_constants=val(out),max_abs_error=err))
    # Fixed noncommuting translation/rotation pair, not a search for a favorable probe.
    r0=se3_exp(torch.tensor([0.,0.,math.pi/2,0,0,0]));t0=se3_exp(torch.tensor([0.,0.,0.,1.,0.,0.]))
    noncomm=maxerr(r0@t0,t0@r0)
    coupling=maxerr((r0@t0)[:3,3],t0[:3,3])
    negative=[]
    for name,scale in [('rotation_x2',[2.,2,2,1,1,1]),('all_x2',[2.]*6),('anisotropic_translation',[1.,1,1,1,2,3]),('translation_zero',[1.,1,1,0,0,0])]:
        S=torch.diag(torch.tensor(scale));errs=[]
        for i,j in itertools.product(range(6),repeat=2):
            ei,ej=torch.eye(6)[i],torch.eye(6)[j];errs.append(maxerr(lie_bracket(S@ei,S@ej),S@lie_bracket(ei,ej)))
        negative.append(dict(name=name,bracket_max_error=max(errs),linear_map_rank=int(torch.linalg.matrix_rank(S)),accepted=False))
    u=torch.tensor([1/math.sqrt(2),0.,0.,0.,0.,0.]);badfun=lambda z:torch.exp(-z[0]**2)*z
    badj=torch.autograd.functional.jacobian(badfun,u)
    # A nonzero translation shear is unipotent. No SPD inner product can make it orthogonal.
    ad_translation=adjoint(t0);N=ad_translation-torch.eye(6)
    result=dict(shared_checks=shared,shared_passed=all(v<ATOL for v in shared.values()),brackets=brackets,
      bracket_passed=all(v['max_abs_error']<ATOL for v in brackets),noncommuting_witness=noncomm,rotation_translation_coupling_witness=coupling,
      negative_controls=negative,SPD_field_not_imply_feature_rank=dict(M='exp(-2*u1^2)*I6 >0',u=val(u),eigenvalues=val(torch.ones(6)*torch.exp(-2*u[0]**2)),feature_jacobian=spectral(badj)),
      no_positive_Ad_invariant_metric=dict(witness_Ad=val(ad_translation),N_nonzero=float(N.norm()),N_squared_norm=float((N@N).norm()),argument='nonzero nilpotent N gives nontrivial unipotent Ad; an SPD-isometry is diagonalizable over C, so cannot be nontrivial unipotent'),
      candidate_SPD=dict(A=val(torch.ones(9)),C=val(torch.ones(30)),D=val(torch.ones(12))),
      cut_note='Log principal coordinates are not globally smooth; Exp(Log(T)) tested as matrices, not raw twists beyond pi',
      neural_equivariance='not_run: no Pose Encoder executed; analytic actions do not repair historical predictor')
    write('se3_legality_audit.json',result);assert result['shared_passed'] and result['bracket_passed'] and noncomm>.1 and coupling>.1
    print('SE3 shared and all 36 brackets passed',flush=True)

def equivariance(X,T,meta):
    g=T.roll(7,0);h=T.roll(31,0);q=T.roll(89,0);rows=[];summ={}
    for name in ['baseline','A','C','D']:
        z=feature(name,T)
        checks=dict(single_left=(feature(name,g@T),left_action(name,g,z)),single_right=(feature(name,T@h),right_action(name,h,z)),
          composed_left=(left_action(name,g@q,z),left_action(name,g,left_action(name,q,z))),
          composed_right=(right_action(name,h@q,z),right_action(name,q,right_action(name,h,z))),
          left_closure=(left_action(name,inverse(g),left_action(name,g,z)),z),right_closure=(right_action(name,inverse(h),right_action(name,h,z)),z),
          left_right_commute=(left_action(name,g,right_action(name,h,z)),right_action(name,h,left_action(name,g,z))),
          orbit_decode=(decode(name,z),T))
        maxima={}
        for label,(a,b) in checks.items():
            es=(a-b).reshape(len(T),-1).abs().max(-1).values;maxima[label]=float(es.max())
            for i,e in enumerate(es):rows.append(dict(candidate=name,check=label,probe_id=meta[i]['id'],group=meta[i]['group'],error=float(e)))
        summ[name]=dict(action_type='principal-chart transported group action, globally discontinuous at pi' if name=='baseline' else ('exact affine left/right action on matrix coordinates' if name=='D' else 'exact affine/linear left action; exact right action ONLY on joint rigid orbit using analytic reconstruction'),max_errors=maxima,passed=all(v<ATOL for v in maxima.values()))
    # Independent symmetric-tensor homomorphism, not merely decode/reencode identity.
    rho_errors=[]
    for i in range(len(T)):
        rho_errors.append(maxerr(c_rho(g[i]@h[i]),c_rho(g[i])@c_rho(h[i])))
    summ['C']['symmetric_tensor_homomorphism_max_error']=max(rho_errors)
    # B: audit the claimed natural Ad action, rather than invent an unavailable global inverse.
    u=se3_log(T)/D;A=adjoint(g)*D[None,None,:]/D[None,:,None]
    ue=(A@u[...,None]).squeeze(-1)
    # Operate in chart u directly to avoid conflating this nonlinear defect with branch cuts.
    defect=b_feature_u(ue)-(A@b_feature_u(u)[...,None]).squeeze(-1)
    # Local BCH additive approximation only; no exact additive group claim.
    small_g=se3_exp(X.roll(7,0)*.001);small_T=se3_exp(X*.001)
    bh=se3_log(small_g@small_T)/D-(se3_log(small_g)+se3_log(small_T))/D
    summ['B']=dict(action_type='not a group representation; local metric/scoring map',Ad_equivariance_defect=stats(defect.abs().amax(-1)),exact_left_right_actions='not_run: no audited globally invertible B feature chart; no exact action claimed',local_additive_BCH_error=stats(bh.abs().amax(-1)))
    # Single branch right-action counterexample: same point state, different right-updated state.
    p=POINTS[0];rr=so3_exp(torch.tensor([0.,0.,math.pi]));stabilizer=from_rt(rr,p-rr@p);hp=se3_exp(torch.tensor([0.,0.,0.,0.,.1,0.]))
    counter=dict(point_index=0,left_orbit_same_state_error=maxerr((stabilizer@torch.cat((p,torch.ones(1))))[:3],p),
      right_updated_point_disagreement=maxerr((stabilizer@hp@torch.cat((p,torch.ones(1))))[:3],(hp@torch.cat((p,torch.ones(1))))[:3]),
      implication='No well-defined right SE3 action on a single 3D point orbit; joint faithful cloud is required')
    # A single ellipsoid has a discrete stabilizer even when its local J has rank 6.
    cov=Q[0,:3,:3]-Q[0,:3,3,None]*Q[0,None,:3,3]/Q[0,3,3];_,ev=torch.linalg.eigh(cov)
    r=ev@torch.diag(torch.tensor([1.,-1.,-1.]))@ev.T;mu=POINTS[0];sc=from_rt(r,mu-r@mu)
    hc=normalize_pose(sc);single=maxerr(hc@Q[0]@hc.T,Q[0])
    write('equivariance_audit.json',dict(candidates=summ,per_probe_file='equivariance_per_probe.csv',C_homomorphism_per_probe=rho_errors,
       single_point_right_action_counterexample=counter,single_ellipsoid_global_ambiguity=dict(stabilizer_matrix=val(sc),same_moment_max_error=single,full_joint_cloud_disagreement=maxerr(points(sc),POINTS),meaning='local rank6 does not imply global injectivity; joint C seeds include non-collinear means'),
       neural_encoder='not_run (explicitly forbidden)',all_claimed_exact_actions_passed=all(summ[n]['passed'] for n in ['A','C','D']) and max(rho_errors)<ATOL,
       conventions='L(gq)=L(g)L(q); R(hq)=R(q)R(h); right actions on A/C are joint-orbit actions, not linear ambient operators'))
    csvwrite('equivariance_per_probe.csv',rows)
    assert all(summ[n]['passed'] for n in ['A','C','D']) and max(rho_errors)<ATOL
    print('Exact A/C/D actions passed; B Ad defect measured',flush=True)

def geometry(X,T,meta):
    records=[];pairs=[];raw={};aggregate={};covs={};fdlog=[]
    zero=torch.zeros(6);E=torch.eye(6)*FD_STEP
    for name in NAMES:
        js=[];jxs=[];fd=[];fdsmooth=[];ranks=[];conds=[];ers=[];couple=[];branch_ranks=[];score_fd=[]
        for i in range(len(T)):
            t=T[i];x=X[i]
            j=torch.autograd.functional.jacobian(lambda u:feature(name,t@se3_exp(u*D)),zero,vectorize=True)
            jx=torch.autograd.functional.jacobian(lambda u:feature(name,se3_exp(x+u*D)),zero,vectorize=True)
            right_fd=((feature(name,t@se3_exp(E*D))-feature(name,t@se3_exp(-E*D)))/(2*FD_STEP)).T
            err=maxerr(j,right_fd);angle=float(se3_log(t)[:3].norm());cut=abs(angle-math.pi)<4*float(D[0])*FD_STEP
            spec=spectral(j);specx=spectral(jx);gram=j.T@j
            normalized_coupling=float(gram[:3,3:].norm()/torch.sqrt(gram[:3,:3].norm()*gram[3:,3:].norm()))
            axes=val(j.norm(dim=0));sv=spec['singular_values']
            status='chart_cut_no_global_derivative' if name in ['baseline','B'] and cut else 'smooth'
            allowed=2e-6+2e-4*float(j.abs().max());ok=err<=allowed
            # Scalar score derivative is distinct from feature/Jacobian injectivity.
            grad=torch.autograd.functional.jacobian(lambda u:loss(name,t@se3_exp(u*D)),zero)
            grad_fd=(loss(name,t@se3_exp(E*D))-loss(name,t@se3_exp(-E*D)))/(2*FD_STEP)
            score_error=maxerr(grad,grad_fd);score_ok=score_error<=2e-6+2e-4*float(grad.abs().max())
            fdx=((feature(name,se3_exp(x+E*D))-feature(name,se3_exp(x-E*D)))/(2*FD_STEP)).T
            record=dict(candidate=name,index=i,probe_id=meta[i]['id'],group=meta[i]['group'],original_fixed_probe=i<467,rotation_angle_rad=angle,xi_input=val(x),
              right_local=spec,additive_xi=specx,six_axis_column_norms=axes,gram=val(gram),rotation_translation_coupling=normalized_coupling,
              feature_FD_error=err,additive_feature_FD_error=maxerr(jx,fdx),scalar_loss_FD_error=score_error,FD_status=status,FD_passed=ok if status=='smooth' else None,
              scalar_loss_gradient=val(grad),scalar_loss_gradient_norm=float(grad.norm()))
            records.append(record);fdlog.append(dict(candidate=name,index=i,status=status,feature_error=err,loss_error=score_error,passed=ok and score_ok if status=='smooth' else None))
            if status=='smooth':
                assert ok and score_ok,(name,i,err,score_error)
                fdsmooth.append(err)
            fd.append(err);score_fd.append(score_error);js.append(j);jxs.append(jx);ranks.append(spec['numeric_rank']);conds.append(spec['condition_full_input']);ers.append(spec['squared_singular_entropy_rank']);couple.append(normalized_coupling)
            if name in ['A','C']:
                size=3 if name=='A' else 10;bs=list(j.split(size,dim=0));branch_ranks.append([spectral(z)['numeric_rank'] for z in bs])
                for a,b in itertools.combinations(range(3),2):
                    pa=subspace(bs[a],bs[b]);_,_,va=torch.linalg.svd(bs[a],full_matrices=False);_,_,vb=torch.linalg.svd(bs[b],full_matrices=False)
                    # top-three sensitivity is never interpreted as independent axes for full-rank C.
                    dom=subspace(va[:3],vb[:3])
                    pairs.append(dict(candidate=name,index=i,probe_id=meta[i]['id'],branch_a=a,branch_b=b,input_coordinate='common normalized right body tangent',**pa,top3_sensitivity_angles_deg=dom['principal_angles_deg']))
        raw[name]=dict(right_local=torch.stack(js),additive_xi=torch.stack(jxs))
        f=feature(name,T);center=f-f.mean(0);co=center.T@center/max(1,len(f)-1)
        eig=torch.linalg.eigvalsh(co).clamp_min(0);specdata=spectral(center)
        pp=eig/eig.sum();pp=pp[pp>0]
        covs[name]=dict(sample_count=len(T),output_dimension=f.shape[-1],data_matrix=specdata,covariance_eigenvalues=val(eig.flip(0)),covariance_spectral_entropy_rank=float(torch.exp(-(pp*pp.log()).sum())),
          pure_tx_data_matrix=spectral(f[:81]-f[:81].mean(0)),caution='distribution-dependent; 473 mixed probes is not a learned latent or independent DOF count')
        aggregate[name]=dict(right_rank_counts={str(r):ranks.count(r) for r in sorted(set(ranks))},right_condition=stats([c for c in conds if c is not None]),right_squared_singular_entropy_rank=stats(ers),
          right_coupling=stats(couple),FD_max_all=max(fd),FD_max_smooth=max(fdsmooth),scalar_loss_FD_max_all=max(score_fd),branch_rank_counts={str(r):list(map(tuple,branch_ranks)).count(r) for r in set(map(tuple,branch_ranks))} if branch_ranks else {},
          additive_rank_counts={str(r):sum(spectral(j)['numeric_rank']==r for j in jxs) for r in sorted(set(spectral(j)['numeric_rank'] for j in jxs))})
        print('Geometry',name,aggregate[name]['right_rank_counts'],'smooth FD',max(fdsmooth),flush=True)
    # SPD B, full tensors and eig bounds from actual u; no inference from name.
    u=se3_log(T)/D;mb=metric_b(u);be=torch.linalg.eigvalsh(mb)
    bmatch=maxerr(b_feature_u(u).square().sum(-1),torch.einsum('ni,nij,nj->n',u,mb,u))
    aggregate['B']['metric_eigenvalues']=stats(be);aggregate['B']['metric_symmetry_error']=maxerr(mb,mb.transpose(-1,-2));aggregate['B']['sqrt_energy_identity_error']=bmatch
    assert float(be.min())>0 and bmatch<1e-9
    # Distinguish original scalar gradient plane from six-axis embeddings.
    old_ranks=[];old_proj=[]
    for i,t in enumerate(T):
        jd=torch.autograd.functional.jacobian(lambda u:old_d_terms(se3_exp((se3_log(t)/D+u)*D)),zero,vectorize=True)
        u0=se3_log(t)/D
        basis=torch.stack((torch.cat((u0[:3],torch.zeros(3))),torch.cat((torch.zeros(3),u0[3:]))))
        qb=rowbasis(basis);old_proj.append(float((jd-jd@qb@qb.T).norm()));old_ranks.append(spectral(jd)['numeric_rank'])
    write('jacobian_complementarity_audit.json',dict(summary=aggregate,per_probe=records,branch_pairs=pairs,
       original_D=dict(additive_normalized_scalar_stack_rank_counts={str(r):old_ranks.count(r) for r in sorted(set(old_ranks))},radial_plane_projection_max_error=max(old_proj),
         distinction='old scalar-gradient map versus new vector orbit maps; unchanged baseline u already six-dimensional'),
       coordinate_cautions=['additive Exp coordinates lose rank at 2pi; physical right tangent is authoritative for DOF','C branch full row spaces all equal R6; top3 sensitivity is metric bias, not new independent directions','A 3D branches each rank3, pair union rank5, joint rank6; this is point-constraint complementarity, no new observations']))
    write('effective_rank_audit.json',dict(jacobian_summary=aggregate,latent_distribution=covs,definitions=dict(numerical_rank='sv > max(1e-12,1e-8*sv_max)',singular_entropy='exp(H(s/sum(s)))',energy_entropy='exp(H(s^2/sum(s^2)))',covariance_entropy='exp(H(lambda/sum(lambda)))'),
       targets='rank6 is injectivity requirement for vector pose codes in body tangent; entropy>=6 and condition<=1000 are not universal laws; scalar loss gradients are not vector encoder rank'))
    write('finite_difference_checks.json',dict(records=fdlog,all_smooth_passed=all(r['passed'] for r in fdlog if r['status']=='smooth'),chart_cut_cases=[r for r in fdlog if r['status']!='smooth']))
    torch.save(dict(jacobians=raw,twists=X,metadata=meta),OUT/'jacobians.pt')
    return aggregate

def stationary_and_controls():
    result={}
    for label,x in [('pi_pure_x',[math.pi,0,0,0,0,0]),('near_pi_pure_x',[math.pi-1e-7,0,0,0,0,0]),('medium_coupled',[.2,-.1,.3,.1,.2,-.1])]:
        t=se3_exp(torch.tensor(x));r={}
        for n in NAMES:
            f=lambda u:loss(n,t@se3_exp(u*D));g=torch.autograd.functional.jacobian(f,torch.zeros(6));hh=torch.autograd.functional.hessian(f,torch.zeros(6))
            r[n]=dict(loss=float(f(torch.zeros(6))),gradient=val(g),gradient_norm=float(g.norm()),hessian_eigenvalues=val(torch.linalg.eigvalsh(hh)))
        result[label]=r
    # A equals a single I9 metric on the concatenated point mapping, exactly.
    X,Tmeta,_=probes();T=se3_exp(X);f=a_feature(T).reshape(-1,3,3)
    identity=maxerr((f*f).sum((-1,-2)),a_feature(T).square().sum(-1))
    # Direction/radius factorial control at identity: equal radii retain directional complementarity.
    def jf(p):return torch.cat((-hat3(p)*THETA/LENGTH,torch.eye(3)),dim=-1)
    sets={'original':POINTS,'equal_radius_distinct_axes':torch.eye(3)*.2,'same_point_all_branches':POINTS[0].repeat(3,1),'same_axis_distinct_radii':RADII[:,None]*torch.tensor([1.,0.,0.])}
    controls={}
    for label,pts in sets.items():
        js=[jf(p) for p in pts];controls[label]=dict(joint=spectral(torch.cat(js)),pairwise=[subspace(js[i],js[j]) for i,j in itertools.combinations(range(3),2)])
    # Isotropic moment centered at 0 cannot sense rotations: explicit C failure control.
    qs=torch.diag(torch.tensor([1.,1.,1.,1.]));jc=torch.autograd.functional.jacobian(lambda u:svec(normalize_pose(se3_exp(u*D))@qs@normalize_pose(se3_exp(u*D)).T),torch.zeros(6),vectorize=True)
    # A branch single moment right action ambiguity already audited separately.
    write('failure_modes_and_controls.json',dict(loss_stationary_probes=result,A_single_SPD_concatenation_identity_error=identity,A_axis_radius_controls=controls,
      C_isotropic_seed_degeneracy=spectral(jc),notes=['Pure chordal rotation loss D has stationary maxima at pi while feature Jacobian remains rank6','Generic smooth global SO3 costs cannot be assumed globally convex','A complementarity comes from non-collinear lever arms; radius labels alone are insufficient','Scalar robust costs and vector embeddings answer different questions']))

if __name__=='__main__':
    setup();protocol();X,meta,_=probes();T=se3_exp(X)
    write('probe_manifest.json',dict(twists=val(X),metadata=meta,total=len(X),original_count=467,explicit_edge_count=6))
    legality(X,T);equivariance(X,T,meta);geometry(X,T,meta);stationary_and_controls()
    write('audit_run_completed.json',dict(completed=True,device='cpu',CUDA_initialized=torch.cuda.is_initialized(),optimizer_steps=0,parameter_updates=0,predictor_calls=0))
    print('AUDIT COMPLETE',flush=True)
