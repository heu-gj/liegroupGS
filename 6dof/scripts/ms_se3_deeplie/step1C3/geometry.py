"""Actual scalar J_k, two-modal diagnostic rows and shared exact representation."""
from common import *

def normalized_rows(A):return A/A.norm(dim=-1,keepdim=True).clamp_min(1e-30)

def main():
    setup();data=load(OUT/'response_data.pt');agg=Aggregation('D',CFG);rankrows=[];angles=[];FD=[];checks=[];summary=[]
    unit=hat6(torch.eye(6)*D);rep=AnalyticalSE3Representation()
    for dataset,dd in data.items():
        X=dd['residuals'];meta=dd['metadata'];Jall=exact_jacobian(X)
        # all val + original467; OOD directions tested at first2 in each fixed test group
        # full-test rank counts additionally computed in vectorized form below.
        if dataset.endswith('/test'):
            indices=[]
            for g in sorted({m['group'] for m in meta}):indices += [i for i,m in enumerate(meta) if m['group']==g][:2]
        else:indices=list(range(len(X)))
        rowspaces={}
        for i in indices:
            x=X[i];u=x/D;J=Jall[i];id=meta[i]['id'];group=meta[i]['group'];kind='fixed_motion' if dataset=='fixed467' else 'actual_prediction_residual'
            modal=[]
            for k in range(3):
                R=torch.zeros(6);V=torch.zeros(6);R[:3]=J[k,:3];V[3:]=J[k,3:];modal.append(torch.stack((R,V)))
            for label,ks in SUBSETS.items():
                stack=J[list(ks)];summed=stack.sum(0,keepdim=True)
                for form,A in [('stacked_scalar_terms',stack),('summed_scalar_loss',summed)]:
                    sp=spectral(A);shape=spectral(normalized_rows(A))
                    rankrows.append(dict(dataset=dataset,input_kind=kind,id=id,motion_group=group,subset=label,definition=form,
                        **sp,direction_normalized_rank=shape['numeric_rank'],direction_normalized_singular_values=shape['singular_values'],
                        physical_xi_Jacobian=val(A/D),dimensionless_u_Jacobian=val(A),nullity_in_R6=6-sp['numeric_rank'],
                        note='Scalar loss rank is not latent representation rank'))
            for k,b in enumerate('SML'):
                sp=spectral(modal[k]);rankrows.append(dict(dataset=dataset,input_kind=kind,id=id,motion_group=group,subset=b,definition='diagnostic_modal_output_2x6',
                    **sp,direction_normalized_rank=spectral(normalized_rows(modal[k]))['numeric_rank'],physical_xi_Jacobian=val(modal[k]/D),dimensionless_u_Jacobian=val(modal[k]),nullity_in_R6=6-sp['numeric_rank']))
            for k,l in [(0,1),(0,2),(1,2)]:
                for form,A,Bb in [('scalar_input_row_space',J[k:k+1],J[l:l+1]),('diagnostic_modal_input_row_space',modal[k],modal[l])]:
                    result=subspace(A,Bb)
                    angles.append(dict(dataset=dataset,id=id,motion_group=group,pair='SML'[k]+'SML'[l],definition=form,**result,
                        column_space_note='Scalar column spaces are both R1 when nonzero and tautological. Modal output spaces live in labelled R2; input row-space comparisons carry tangent direction meaning.'))
            # Pair stacked versus triple: exact rank gain, not correlation threshold.
            for label,ks in [('S+M',(0,1)),('S+L',(0,2)),('M+L',(1,2))]:
                missing=next(k for k in range(3) if k not in ks);result=subspace(J[list(ks)],J[missing:missing+1])
                angles.append(dict(dataset=dataset,id=id,motion_group=group,pair=label+' -> + '+'SML'[missing],definition='add_third_scalar_row',**result))
            if dataset=='fixed467':
                T=se3_exp(x);exact=(T[None]@unit).transpose(-1,-2).reshape(6,16).T
                sp=spectral(exact)
                rankrows.append(dict(dataset=dataset,input_kind='shared_analytic_pose_code',id=id,motion_group=group,subset='shared_all',definition='vec_c_T_16x6',**sp,nullity_in_R6=6-sp['numeric_rank']))
                # Historical six-axis normalized feature D_k^-1 xi, not current D feature.
                hs=read(ROOT/'6dof/configs/ms_se3_deeplie_v1/step1B.json')['branch_scales'] if i==0 else hs
                for branch,s in zip('SML',hs):
                    ss=torch.tensor([math.radians(s['rotation_deg'])]*3+[s['translation_m']]*3);feat=torch.diag(D/ss)
                    rankrows.append(dict(dataset=dataset,input_kind='historical_Step1B_linear_reference_only',id=id,motion_group=group,subset=branch,definition='historical_whitened_feature_6x6',**spectral(feat),nullity_in_R6=0))
            if i in indices[:3] or (dataset=='fixed467' and ('near_pi' in group or 'coupled'==group) and i%8==0):
                auto=torch.autograd.functional.jacobian(lambda z:agg.terms(z*D),u)
                err=float((J-auto).abs().max());assert err<1e-9
                eps=1e-5;fd=torch.stack([(agg.terms((u+torch.eye(6)[a]*eps)*D)-agg.terms((u-torch.eye(6)[a]*eps)*D))/(2*eps) for a in range(6)],-1)
                tol=2e-6+2e-4*float(auto.abs().max());fderr=float((fd-auto).abs().max());assert fderr<tol
                FD.append(dict(dataset=dataset,id=id,autograd_analytic_error=err,FD_error=fderr,tolerance=tol))
        # Total 3-output Jacobians cannot exceed2; compare raw and row-normalized ranks
        sv=torch.linalg.svdvals(Jall);top=sv[:,0];cut=torch.maximum(torch.ones_like(top)*1e-12,top*1e-8);r=(sv>cut[:,None]).sum(-1)
        unitJ=normalized_rows(Jall);usv=torch.linalg.svdvals(unitJ);ucut=torch.maximum(torch.ones_like(top)*1e-12,usv[:,0]*1e-8);ur=(usv>ucut[:,None]).sum(-1)
        # All rows must lie in known radial modality span; exact projector.
        basis=torch.zeros(len(X),2,6);basis[:,0,:3]=X[:,:3]/D[:3];basis[:,1,3:]=X[:,3:]/D[3:];basis=normalized_rows(basis)
        projection=(Jall@basis.transpose(-1,-2))@basis;plane_err=float((projection-Jall).abs().max());assert plane_err<1e-9
        summary.append(dict(dataset=dataset,n=len(X),detailed_n=len(indices),stacked_rank_counts={str(k):int((r==k).sum()) for k in range(4)},
            row_normalized_rank_counts={str(k):int((ur==k).sum()) for k in range(4)},third_singular_values=stats(sv[:,-1]),radial_plane_projection_max_error=plane_err))
        print('GEOMETRY',dataset,len(indices),'ranks',summary[-1]['stacked_rank_counts'],flush=True)
    # Original source already uses exactly these0 and tiny probes for numerical checks.
    limits=[]
    for name,x in [('origin',torch.zeros(6)),('near_origin_old_fixture',torch.ones(6)*1e-9)]:
        a=torch.autograd.functional.jacobian(lambda z:agg.terms(z*D),x/D)
        limits.append(dict(name=name,xi=val(x),loss=val(agg.terms(x)),**spectral(a),row_normalized_rank=spectral(normalized_rows(a))['numeric_rank']))
    # Existing SE3 interfaces: no replacement implementation. Use original467 T partners.
    X,_=fixed();group=[]
    for i in range(0,len(X),23):
        T=se3_exp(X[i]);Q=se3_exp(X[(i+1)%len(X)]);a=adjoint(T)@X[(i+1)%len(X)]
        err=max(float((T@Q@inverse(T)-se3_exp(a)).abs().max()),float((se3_exp(se3_log(T))-T).abs().max()))
        assert err<1e-9;group.append(dict(probe=i,error=err))
    csvwrite('jacobian_rank_condition.csv',rankrows);csvwrite('jacobian_principal_angles.csv',angles)
    write('jacobian_geometry_summary.json',dict(datasets=summary,finite_difference_checks=FD,limits=limits,group_checks=group,
       max_FD_error=max(r['FD_error'] for r in FD),max_autograd_error=max(r['autograd_analytic_error'] for r in FD),
       shared_representation_rank_separate=True,all_scalar_gradient_rows_in_two_radial_modality_plane=True,
       principal_angle_definition='Input row spaces in common dimensionless R6; stack vs sum kept separate. Angular singular directions within each physical modality are unobserved by every scalar branch.'))
if __name__=='__main__':main()
