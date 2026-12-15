from common import *
from equivalence import MODELS,score,f,ZERO,D,GA,J0

def main():
    setup();raw=torch.load(OUT/'raw_derivatives.pt',map_location='cpu',weights_only=False)['records'];records=[];step=2e-5;I=torch.eye(6)*step
    chosen=list(range(0,467,50))+[467,468]+list(range(473,483))
    for i in chosen:
        t=raw[i]['T'];angle=float(se3_log(t)[:3].norm());cut=abs(angle-math.pi)<4*float(D[0])*step
        for n in MODELS:
            if cut and n!='A':continue
            def grad_at(u):return torch.autograd.functional.jacobian(lambda v:score(n,t@se3_exp((u+v)*D)),ZERO)
            fd=torch.stack([(grad_at(z)-grad_at(-z))/(2*step) for z in I],-1)
            h=raw[i]['Hessians'][n];err=float((fd-h).abs().max());limit=2e-6+2e-4*float(h.abs().max());assert err<limit,(i,n,err,limit)
            records.append(dict(index=i,model=n,Hessian_FD_error=err,tolerance=limit,passed=True))
    identity=next(r for r in raw if r['id']=='edge_identity')
    tests=dict(origin_feature_J_A_Aeq_max_error=float((identity['J']['A']-identity['J']['Aeq']).abs().max()),origin_Hessian_A_Aeq_max_error=float((identity['Hessians']['A']-identity['Hessians']['Aeq']).abs().max()),
      origin_Hessian_A_2GA_max_error=float((identity['Hessians']['A']-2*GA).abs().max()),origin_Hessian_P_2I_max_error=float((identity['Hessians']['P']-2*torch.eye(6)).abs().max()))
    assert max(tests.values())<1e-10
    write('curvature_validation.json',dict(checks=records,origin_identities=tests,all_passed=True,step=step,near_pi_Log_cuts_excluded_without_claiming_pass=True))
    print('CURVATURE FD PASS',len(records),'checks',flush=True)
if __name__=='__main__':main()
