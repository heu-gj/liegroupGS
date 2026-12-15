from candidates import *

def affine_operator(name,g,side):
    eye=torch.eye(12);zero=torch.zeros(12)
    fn=(lambda f:left_action(name,g,f)) if side=='left' else (lambda f:right_action(name,g,f))
    base=fn(zero);columns=(fn(eye)-base).T
    return torch.cat((torch.cat((columns,base[:,None]),-1),torch.cat((torch.zeros(12),torch.ones(1)))[None,:]),-2)
def err(a,b):return float((a-b).abs().max())
def main():
    X,meta,_=probes();T=se3_exp(X);raw=torch.load(OUT/'jacobians.pt',map_location='cpu',weights_only=False)['jacobians'];eye6=torch.eye(6)
    cg=torch.autograd.functional.jacobian(lambda u:c_rho(se3_exp(u)),torch.zeros(6),vectorize=True).movedim(-1,0)
    dl=torch.autograd.functional.jacobian(lambda u:affine_operator('D',se3_exp(u),'left'),torch.zeros(6),vectorize=True).movedim(-1,0)
    dr=torch.autograd.functional.jacobian(lambda u:affine_operator('D',se3_exp(u),'right'),torch.zeros(6),vectorize=True).movedim(-1,0)
    rows=[]
    for i,j in itertools.product(range(6),repeat=2):
        c=lie_bracket(eye6[i],eye6[j])
        rows.append(dict(i=i+1,j=j+1,C_symmetric10_bracket_error=err(cg[i]@cg[j]-cg[j]@cg[i],torch.einsum('k,kij->ij',c,cg)),D_affine13_left_bracket_error=err(dl[i]@dl[j]-dl[j]@dl[i],torch.einsum('k,kij->ij',c,dl)),D_affine13_right_anti_bracket_error=err(dr[i]@dr[j]-dr[j]@dr[i],-torch.einsum('k,kij->ij',c,dr))))
    op_rows=[]
    for i in [0,80,160,242,300,350,400,466,469,470,471,472]:
        a,b=T[i],T[(i+37)%len(T)]
        la,lb=affine_operator('D',a,'left'),affine_operator('D',b,'left')
        ra,rb=affine_operator('D',a,'right'),affine_operator('D',b,'right')
        op_rows.append(dict(index=i,left_homomorphism_error=err(affine_operator('D',a@b,'left'),la@lb),right_antihomomorphism_error=err(affine_operator('D',a@b,'right'),rb@ra)))
    analytic=[];ad_rows=[];directions=[]
    for i,t in enumerate(T):
        r=t[:3,:3];ja=torch.cat([r@torch.cat((-hat3(p)*THETA/LENGTH,torch.eye(3)),dim=-1) for p in POINTS])
        jr=torch.stack([(r@hat3(e))/math.sqrt(2) for e in torch.eye(3)],-1).reshape(9,3)
        jd=torch.cat((torch.cat((jr,torch.zeros(9,3)),dim=-1),torch.cat((torch.zeros(3,3),r),dim=-1)),dim=0)
        h=normalize_pose(t);gens=hat6(eye6*torch.tensor([THETA]*3+[1.]*3))
        jc=torch.stack([svec(h@(z@Q+Q@z.T)@h.T).flatten() for z in gens],dim=-1)
        analytic.append(dict(index=i,A_error=err(ja,raw['A']['right_local'][i]),C_error=err(jc,raw['C']['right_local'][i]),D_error=err(jd,raw['D']['right_local'][i])))
        Ad=adjoint(t)*D[None,:]/D[:,None]
        for n in NAMES:
            jl=torch.autograd.functional.jacobian(lambda u:feature(n,se3_exp(u*D)@t),torch.zeros(6),vectorize=True)
            ad_rows.append(dict(index=i,candidate=n,Jright_equals_Jleft_scaled_Ad_error=err(raw[n]['right_local'][i],jl@Ad),cut_branch_warning=n in ['baseline','B'] and abs(float(se3_log(t)[:3].norm())-math.pi)<1e-6))
            j=raw[n]['right_local'][i];blocks=list(j.split(3 if n=='A' else 10,dim=0)) if n in ['A','C'] else [j]
            for k,block in enumerate(blocks):
                _,s,v=torch.linalg.svd(block,full_matrices=False)
                for l in range(len(s)):
                    directions.append(dict(candidate=n,index=i,branch=k,singular_index=l,singular_value=float(s[l]),right_singular_vector_common_u=val(v[l]),sign_or_repeated_value_basis='arbitrary, compare projectors for repeated spectra'))
    write('representation_operator_audit.json',dict(full_36_brackets=rows,D_affine13_group_checks=op_rows,analytic_orbit_Jacobian_checks=analytic,Adjoint_derivative_checks=ad_rows,
       note='D centered12 is affine; append constant1 for exact linear13 operators; C uses Sym(4)10 representation; translation is normalized by legal uniform automorphism'))
    csvwrite('dominant_sensitivity_directions.csv',directions)
    assert max(v for r in rows for k,v in r.items() if k.endswith('_error'))<ATOL
    assert max(v for r in analytic for k,v in r.items() if k.endswith('_error'))<ATOL
    assert max(r['Jright_equals_Jleft_scaled_Ad_error'] for r in ad_rows)<ATOL
    print('Representation brackets / analytic Jacobians / Adjoint derivatives passed',flush=True)
if __name__=='__main__':setup();main()
