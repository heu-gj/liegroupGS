"""Finite, deterministic equivalence audit; reuse frozen Step1D.0 formulas unchanged."""
from common import *
from candidates import a_feature,POINTS,LENGTH,THETA,ph,DELTA2,left_action,right_action,a_decode,probes
from ms_se3_deeplie_step1c.losses import Aggregation
CFG=read(ROOT/'6dof/src/ms_se3_deeplie_step1c/config_v1.json')
MODELS=['P','A','Aeq'];PAIRS=[('A','P'),('A','Aeq'),('P','Aeq')]
ZERO=torch.zeros(6,dtype=DT)
J0=torch.autograd.functional.jacobian(lambda u:a_feature(se3_exp(u*D)),ZERO,vectorize=True)
GA=J0.T@J0
EE,EV=torch.linalg.eigh(GA);ROOTG=(EV*EE.sqrt())@EV.T;INVROOTG=(EV*EE.rsqrt())@EV.T
U=J0@INVROOTG # isometry into common R9, chosen analytically before any corpus statistics
P_ORIGINAL=None # constructed only after float64 setup; historical formula and buffers unchanged

def f(name,t):
    if name=='A':return a_feature(t)
    u=se3_log(t)/D
    return torch.einsum('ij,...j->...i',U if name=='P' else J0,u)
def score(name,t):return ph(f(name,t).square().sum(-1))
def v_matrix(w):
    # Use unchanged SE3 Exp by probing translations: it returns the exact V columns.
    xi=torch.cat((w.expand(3,3),torch.eye(3)),-1)
    return se3_exp(xi)[:,:3,3].T

def hstats(h):
    eig=torch.linalg.eigvalsh((h+h.T)/2);cut=max(1e-10,1e-8*float(eig.abs().max()));pos=eig>cut;neg=eig < -cut
    return dict(eigenvalues=val(eig),positive=int(pos.sum()),negative=int(neg.sum()),near_zero=int((~pos&~neg).sum()),curvature_cutoff=cut,
      positive_spectrum_condition=float(eig[pos].max()/eig[pos].min()) if pos.any() else None,absolute_nonzero_condition=float(eig[eig.abs()>cut].abs().max()/eig[eig.abs()>cut].abs().min()) if (eig.abs()>cut).any() else None)

def protocol():
    assert read(OUT/'historical_precheck.json')['passed']
    files=[PREV/n for n in ['step1D0_report.md','candidate_A_mathematics.md','se3_legality_audit.json','jacobian_complementarity_audit.json','effective_rank_audit.json','step1D1_proposal.md']]
    for p in files:read(p) if p.suffix=='.json' else p.read_text()
    write('equivalence_protocol.json',dict(date='2026-11-27',models=dict(P='unchanged control PH(||Log(T)/D||^2)',A='unchanged Step1D0 point orbit, one I9 metric',Aeq='PH(u^T GA u), fixed GA=J_A(I)^T J_A(I)'),
      scalar_f_vs_vector_phi='Both audited separately. Equal-dimension vector/J comparison uses fixed polar isometry U=J0 GA^-1/2; P9=Uu, Aeq9=J0u. P scalar formula unchanged.',
      J0=val(J0),GA=val(GA),U=val(U),U_isometry_error=float((U.T@U-torch.eye(6)).abs().max()),D=val(D),delta2=DELTA2,
      relative_error='abs(a-b)/max(abs(reference),1e-12); both zero ->0',jacobian_normalized_error='||JA-JB||F/max(||JB||F,1e-12)',
      derivative_coordinates=['right body normalized u at T','additive normalized xi at xi=Log(T)'],FD_step=FD_STEP,FD_atol=2e-6,FD_rtol=2e-4,
      decision_input='467 saved fixed probes + 6 saved edge probes + 3 saved A critical poses + 7 deterministic rescalings of one existing coupled twist; before any synthetic test/ID/OOD payload read',
      ID_OOD_descriptive='After decision lock only, Step1C saved target matrices; all test motions function values; derivative first4 per original group, no selection/tuning',
      pass_rules=dict(not_constant_rescaling=True,increment_over_Aeq='must give independent geometric capability beyond metric/mapping change; unequal scalar values alone insufficient',full_DOF='rank6 on physical right tangent',nondecreasing_effective_rank='energy entropy rank no smaller than P within1e-8 on smooth probes',reasonable_condition='<=1000 as engineering limit only',composition='group errors<=1e-9',equivariance='exact actions error<=1e-9; scalar loss invariance is separate',near_pi='no demonstrated nonidentity stationary failure',range_consistency='all fixed ranges; chart cut separated',camera_value='explicit mechanism beyond fixed local SPD and not contradicted by counterexamples'),
      no_training=True,no_pose_updates=True,no_new_branches=True,no_gate=True,read_sources={str(p):sha(p) for p in files}))

def datasets_fixed():
    x,m,_=probes();t=se3_exp(x);rows=[dict(id=r['id'],group=r['group'],split='fixed',scope='mechanism_not_ID_OOD') for r in m]
    crit=read(PREV/'supplemental_geometry_audit.json')['A_pi_critical_points'];ext=torch.tensor([r['pose'] for r in crit]);t=torch.cat((t,ext))
    rows += [dict(id=f'A_saved_critical_{i}',group='A_pi_critical',split='fixed',scope='mechanism_not_ID_OOD') for i in range(3)]
    direction=torch.tensor([.2,-.1,.3,.1,.2,-.1]);scales=[1e-6,1e-5,1e-4,1e-3,.01,.1,1.]
    t=torch.cat((t,se3_exp(torch.tensor(scales)[:,None]*direction)))
    rows += [dict(id=f'local_taylor_{s}',group='local_taylor',split='fixed',scope='mechanism_not_ID_OOD',scale=s) for s in scales]
    return t,rows

def value_rows(T,meta):
    features={n:f(n,T) for n in MODELS};scores={n:score(n,T) for n in MODELS};rows=[]
    for a,b in PAIRS:
        for i,r in enumerate(meta):
            av,bv=float(scores[a][i]),float(scores[b][i]);den=max(abs(bv),1e-12)
            rows.append(dict(**r,object_a=a,reference_b=b,score_a=av,score_b=bv,absolute_score_error=abs(av-bv),relative_score_error=abs(av-bv)/den,
              feature_L2_error=float((features[a][i]-features[b][i]).norm()),reference_feature_norm=float(features[b][i].norm()),
              rotation_deg=float(se3_log(T[i])[:3].norm()*180/math.pi),translation_m=float(T[i,:3,3].norm()),task_pose_error='not_run: fixed forward function audit, no estimator output'))
    return rows

def derivatives(T,meta):
    jr=[];hr=[];raw=[];checks=[]
    I=torch.eye(6)*FD_STEP
    for idx,(t,mm) in enumerate(zip(T,meta)):
        x=se3_log(t);theta=float(x[:3].norm());cut=abs(theta-math.pi)<4*float(D[0])*FD_STEP
        js={};jx={};gs={};hs={};hx={}
        for n in MODELS:
            fn=lambda u:f(n,t@se3_exp(u*D));sc=lambda u:score(n,t@se3_exp(u*D));fx=lambda u:f(n,se3_exp(x+u*D));sx=lambda u:score(n,se3_exp(x+u*D))
            js[n]=torch.autograd.functional.jacobian(fn,ZERO,vectorize=True);jx[n]=torch.autograd.functional.jacobian(fx,ZERO,vectorize=True)
            gs[n]=torch.autograd.functional.jacobian(sc,ZERO);hs[n]=torch.autograd.functional.hessian(sc,ZERO,vectorize=True);hx[n]=torch.autograd.functional.hessian(sx,ZERO,vectorize=True)
            fd=((fn(I)-fn(-I))/(2*FD_STEP)).T;fdg=(sc(I)-sc(-I))/(2*FD_STEP)
            err=float((fd-js[n]).abs().max());gerr=float((fdg-gs[n]).abs().max());status='chart_cut_not_a_global_derivative' if cut and n!='A' else 'smooth'
            ok=err<=2e-6+2e-4*float(js[n].abs().max()) and gerr<=2e-6+2e-4*float(gs[n].abs().max())
            if status=='smooth':assert ok,(idx,n,err,gerr)
            checks.append(dict(id=mm['id'],model=n,status=status,feature_FD_error=err,scalar_gradient_FD_error=gerr,passed=ok if status=='smooth' else None))
        for a,b in PAIRS:
            ja,jb=js[a],js[b];normdiff=float((ja/ja.norm()-jb/jb.norm()).norm())
            jr.append(dict(**mm,object_a=a,reference_b=b,coordinate='normalized right body tangent',chart_status='principal_cut_for_P_Aeq' if cut else 'smooth',
              Frobenius_error=float((ja-jb).norm()),relative_Frobenius_error=float((ja-jb).norm()/jb.norm().clamp_min(1e-12)),unit_norm_Frobenius_error=normdiff,
              right_spectrum_a=spectral(ja),right_spectrum_b=spectral(jb),input_row_subspace=subspace(ja,jb),common_output_column_subspace=subspace(ja.T,jb.T),
              additive_xi_Frobenius_error=float((jx[a]-jx[b]).norm()),scalar_gradient_difference=float((gs[a]-gs[b]).norm()),
              scalar_gradient_norm_a=float(gs[a].norm()),scalar_gradient_norm_b=float(gs[b].norm())))
            hr.append(dict(**mm,object_a=a,reference_b=b,chart_status='principal_cut_for_P_Aeq' if cut else 'smooth',right_Hessian_Frobenius_error=float((hs[a]-hs[b]).norm()),
              right_curvature_a=hstats(hs[a]),right_curvature_b=hstats(hs[b]),additive_xi_curvature_a=hstats(hx[a]),additive_xi_curvature_b=hstats(hx[b]),
              additive_xi_Hessian_Frobenius_error=float((hx[a]-hx[b]).norm()),near_zero_directions_a=val(torch.linalg.eigh(hs[a])[1][:,torch.linalg.eigvalsh(hs[a]).abs()<1e-8])))
        raw.append(dict(id=mm['id'],metadata=mm,T=t,J=js,J_additive=jx,scalar_gradients=gs,Hessians=hs,Hessians_additive=hx))
        if idx%100==0:print('DERIVATIVES',idx,'/',len(T),flush=True)
    return jr,hr,raw,checks

def structural(T):
    # Global exact state-dependent SPD identity; does not imply equality to fixed GA.
    vals=[];gram=[];fixed_diff=[]
    for t in T:
        x=se3_log(t);u=x/D;V=v_matrix(x[:3]);VV=V.T@V
        big=torch.kron(torch.eye(3),VV);M=J0.T@big@J0
        q=float(a_feature(t).square().sum());qM=float(u@M@u);qG=float(u@GA@u)
        jj=torch.autograd.functional.jacobian(lambda z:a_feature(t@se3_exp(z*D)),ZERO,vectorize=True)
        vals.append(dict(exact_state_dependent_score_error=abs(q-qM),fixed_SPD_score_error=abs(q-qG),M_eigenvalues=val(torch.linalg.eigvalsh(M))))
        gram.append(float((jj.T@jj-GA).abs().max()));fixed_diff.append(abs(q-qG))
    pure=torch.tensor([0.,0.,0.,.1,.2,-.1]);ratio=score('A',se3_exp(pure))/score('P',se3_exp(pure))
    rot=torch.tensor([1.,0.,0.,0.,0.,0.]);ratio2=score('A',se3_exp(rot))/score('P',se3_exp(rot))
    # Ground truth-free action consistency: unchanged A action and reconstruction.
    g=T.roll(7,0);h=T.roll(31,0);z=a_feature(T)
    action=dict(left=float((left_action('A',g,z)-a_feature(g@T)).abs().max()),right=float((right_action('A',h,z)-a_feature(T@h)).abs().max()),
      left_composition=float((left_action('A',g,left_action('A',h,z))-left_action('A',g@h,z)).abs().max()),right_anticomposition=float((right_action('A',h,right_action('A',g,z))-right_action('A',g@h,z)).abs().max()))
    assert max(action.values())<ATOL
    return dict(global_variable_SPD_checks=vals,global_variable_SPD_identity_max_error=max(v['exact_state_dependent_score_error'] for v in vals),constant_body_pullback_G_max_error=max(gram),fixed_G_score_difference_max=max(fixed_diff),
       not_constant_rescaling_witness=dict(pure_translation_ratio=float(ratio),pure_rotation_ratio=float(ratio2)),A_actions=action,
       global_equivalence='Exactly one SPD9 on concatenated point mapping; exactly state-dependent SPD6 on principal Log chart; only local equality to fixed GA on Log. No independent observation or branch information.')

def main():
    setup();global P_ORIGINAL;P_ORIGINAL=Aggregation('control',CFG);protocol();T,m=datasets_fixed();write('fixed_probe_manifest.json',dict(T=val(T),metadata=m,count=len(T),no_random_generation=True))
    vr=value_rows(T,m);jr,hr,raw,checks=derivatives(T,m);ss=structural(T)
    p_error=float((P_ORIGINAL(se3_log(T))-score('P',T)).abs().max());assert p_error<1e-9
    assert ss['global_variable_SPD_identity_max_error']<1e-9
    write('structural_equivalence_audit.json',dict(**ss,P_historical_formula_reproduction_error=p_error,GA=val(GA),GA_eigenvalues=val(EE),no_source_definition_differences=True))
    ar=[r for r in jr if r['object_a']=='A' and r['reference_b']=='P' and r['chart_status']=='smooth'];decreases=sum(r['right_spectrum_a']['squared_singular_entropy_rank']<r['right_spectrum_b']['squared_singular_entropy_rank']-1e-8 for r in ar)
    critical=[r for r in raw if r['metadata']['group']=='A_pi_critical'];criticalstats=[dict(id=r['id'],A_scalar_gradient_norm=float(r['scalar_gradients']['A'].norm()),A_curvature=hstats(r['Hessians']['A']),A_cost=float(score('A',r['T']))) for r in critical]
    gates=[dict(id=1,name='not_only_constant_rescaling_vs_P',passed=abs(ss['not_constant_rescaling_witness']['pure_translation_ratio']-ss['not_constant_rescaling_witness']['pure_rotation_ratio'])>1e-6),
       dict(id=2,name='independent_geometric_increment_vs_Aeq',passed=False,reason='Finite mapping differs but same local fixed body SPD; exact single SPD9 nonlinear mapping, no external information or validated optimization advantage'),
       dict(id=3,name='full_six_DOF',passed=all(r['right_spectrum_a']['numeric_rank']==6 for r in ar)),
       dict(id=4,name='effective_rank_not_decreased_vs_P',passed=decreases==0,decreased_smooth_cases=decreases,total_smooth_cases=len(ar)),
       dict(id=5,name='reasonable_local_condition',passed=all(r['right_spectrum_a']['condition_full_input']<1000 for r in ar),engineering_limit_only=1000),
       dict(id=6,name='composed_motion_numeric_stability',passed=max(ss['A_actions'].values())<ATOL),dict(id=7,name='exact_action_equivariance_not_worse',passed=max(ss['A_actions'].values())<ATOL),
       dict(id=8,name='near_pi_no_severe_stationary_anomaly',passed=not any(c['A_cost']>1e-3 and c['A_scalar_gradient_norm']<1e-10 for c in criticalstats)),
       dict(id=9,name='claimed_advantage_consistent_all_motion_ranges',passed=False,reason='Taylor equivalence near zero; finite non-equivalence and stationary counterexamples at large rotations; no uniform advantage established'),
       dict(id=10,name='clear_additional_camera_optimization_value',passed=False,reason='No external measurement or task evidence beyond a fixed metric/mapping; do not infer improvement from unequal costs')]
    write('multiscale_decision_lock.json',dict(decision='close_current_multiscale_structure_route',passed_all=False,gates=gates,A_critical_points=criticalstats,locked_before_ID_OOD_payload_reads=True,
      test_or_OOD_labels_used=False,assets_read=['Step1D0 saved mathematical probes/critical poses','historical control formula/config'],source_sha256={str(p):sha(p) for p in [CODE/'equivalence.py',CODE/'common.py',OLD_CODE/'candidates.py']},
      retained=['original D historical comparison','fixed balanced D ablation','A mathematical result','unchanged single nonlinear SPD primary baseline']))
    write('fixed_math_summary.json',dict(count=len(T),decision='closed',score_difference_A_Aeq=stats([r['absolute_score_error'] for r in vr if r['object_a']=='A' and r['reference_b']=='Aeq']),critical_points=criticalstats,gates=gates))
    # Only now read saved ID/OOD target matrices. No observations/predictor/encoder forward.
    descriptive=[]
    for split in ['val','test']:
        path=HIST/f'step1C/datasets/{split}.pt';d=torch.load(path,map_location='cpu',weights_only=False)
        targets=d['target'].to(DT);meta=[dict(id=r['id'],group=r['group'],split=split,scope='ID' if r['group'] in ['small','medium','large'] else 'OOD') for r in d['metadata']]
        descriptive+=value_rows(targets,meta)
        indices=[]
        for group in sorted({r['group'] for r in meta}):indices += [i for i,r in enumerate(meta) if r['group']==group][:4]
        smallT=targets[indices];smallm=[meta[i] for i in indices];jj,hh,rr,cc=derivatives(smallT,smallm)
        jr+=jj;hr+=hh;raw+=rr;checks+=cc
        write(f'{split}_descriptive_source.json',dict(path=str(path),sha256=sha(path),targets_used_only=True,payload_read_after_decision_sha256=sha(OUT/'multiscale_decision_lock.json'),N=len(targets),derivative_indices=indices,not_task_performance=True,not_selection=True))
    csvwrite('A_vs_P_equivalence.csv',vr+descriptive);csvwrite('jacobian_equivalence.csv',jr);csvwrite('hessian_curvature_comparison.csv',hr)
    write('finite_difference_validation.json',dict(checks=checks,all_smooth_passed=all(r['passed'] for r in checks if r['status']=='smooth'),cut_cases_explicit=[r for r in checks if r['status']!='smooth']))
    torch.save(dict(records=raw,J0=J0,GA=GA,U=U,ID_OOD_used_for_selection=False),OUT/'raw_derivatives.pt')
    write('equivalence_completed.json',dict(completed=True,fixed_probe_count=len(T),descriptive_targets=384+1920,derivative_probe_count=len(raw),optimizer_steps=0,pose_updates=0,checkpoint_updates=0))
    print('EQUIVALENCE COMPLETE: route CLOSED before ID/OOD descriptive evaluation',flush=True)
if __name__=='__main__':main()
