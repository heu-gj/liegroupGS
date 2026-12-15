from candidates import *
from interface import constraint_feature,constraint_residual

def main():
    setup();X,meta,_=probes();T=se3_exp(X);rows=[];zero=torch.zeros(12);steps=torch.eye(12)*FD_STEP
    # Twelve prespecified fixed/edge fixtures, same for every mathematical feature.
    indices=[0,80,160,242,300,350,400,466,467,469,470,471]
    for i in indices:
        Ti=T[(i+17)%len(T)];Tj=T[(i+31)%len(T)];O=T[(i+7)%len(T)]
        E=constraint_residual(Ti,Tj,O);H=inverse(Ti)@Tj;Ad=adjoint(inverse(H))*D[None,:]/D[:,None]
        cut=abs(float(se3_log(E)[:3].norm())-math.pi)<4*float(D[0])*FD_STEP
        for n in NAMES:
            f=lambda u:constraint_feature(n,Ti@se3_exp(u[...,:6]*D),Tj@se3_exp(u[...,6:]*D),O)
            j=torch.autograd.functional.jacobian(f,zero,vectorize=True)
            fd=((f(steps)-f(-steps))/(2*FD_STEP)).T
            jr=torch.autograd.functional.jacobian(lambda u:feature(n,E@se3_exp(u*D)),torch.zeros(6),vectorize=True)
            expected=torch.cat((-jr@Ad,jr),-1)
            error=float((j-fd).abs().max());chainerror=float((j-expected).abs().max())
            rows.append(dict(index=i,candidate=n,feature_FD_error=error,endpoint_Adjoint_chain_error=chainerror,
              status='chart_cut' if cut and n in ['baseline','B'] else 'smooth',O_is_independent_fixed=True,pose_updated=False))
            if not(cut and n in ['baseline','B']):assert error<2e-6+2e-4*float(j.abs().max())
            assert chainerror<ATOL
    write('camera_interface_audit.json',dict(records=rows,all_smooth_passed=True,relative_constraint='E=Oij^-1 Ti^-1 Tj',right_endpoint_rule='Jj=Jbody(E); Ji=-Jbody(E) D^-1 Ad_(Ti^-1 Tj)^-1 D',legacy_adapter='[rho,phi] -> [phi,rho]',pose_parameter_updates=0,camera_modules_imported=False,encoder_calls=0,GS_calls=0))
    print('Two-endpoint interface passed',len(rows),flush=True)
if __name__=='__main__':main()
