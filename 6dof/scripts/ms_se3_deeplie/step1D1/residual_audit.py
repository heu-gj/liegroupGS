"""Analytic SE3 log-residual endpoint Jacobians via phi1(ad), CPU fixed probes only."""
from common import *
SD=torch.tensor([math.radians(5)]*3+[.05]*3,dtype=DT)

def ad(x):
    w,v=x[:3],x[3:]
    return torch.cat((torch.cat((hat3(w),torch.zeros(3,3)),-1),torch.cat((hat3(v),hat3(w)),-1)),-2)
def Jr_log_inverse(r):
    B=torch.zeros(12,12);B[:6,:6]=-ad(r);B[:6,6:]=torch.eye(6)
    jr=torch.matrix_exp(B)[:6,6:]
    return torch.linalg.solve(jr,torch.eye(6))
def rfun(Ti,Tj,O):return se3_log(inverse(O)@inverse(Ti)@Tj)
def main():
    setup();fixture0=read(PREV/'probe_manifest.json');X=torch.tensor(fixture0['twists']);T=se3_exp(X)
    indices=[0,80,160,242,300,350,400,466,467,468,469,470,471,472];records=[];zero=torch.zeros(12);st=torch.eye(12)*FD_STEP
    for i in indices:
        Ti=T[(i+17)%len(T)];Tj=T[(i+31)%len(T)];O=T[(i+7)%len(T)];H=inverse(Ti)@Tj;E=inverse(O)@H;r=se3_log(E)
        L=Jr_log_inverse(r);scale_inv=torch.diag(1/SD);scale=torch.diag(SD)
        Ji=-scale_inv@L@adjoint(inverse(H))@scale;Jj=scale_inv@L@scale;exact=torch.cat((Ji,Jj),-1)
        fn=lambda u:rfun(Ti@se3_exp(u[...,:6]*SD),Tj@se3_exp(u[...,6:]*SD),O)/SD
        auto=torch.autograd.functional.jacobian(fn,zero,vectorize=True);fd=((fn(st)-fn(-st))/(2*FD_STEP)).T
        g=se3_exp(torch.tensor([.2,-.3,.1,.4,-.2,.3]));commonerr=float((rfun(g@Ti,g@Tj,O)-r).abs().max())
        err=float((auto-exact).abs().max());fderr=float((auto-fd).abs().max());assert err<1e-9 and fderr<2e-6+2e-4*float(auto.abs().max()) and commonerr<1e-9
        records.append(dict(probe_index=i,residual=val(r),right_log_inverse_condition=float(torch.linalg.cond(L)),analytic_auto_max_error=err,finite_difference_max_error=fderr,common_world_left_invariance_error=commonerr,
          endpoint_J=val(exact),endpoint_rank=spectral(exact)['numeric_rank'],convention='omega_v, right local perturbations, O maps j->i'))
    # Satisfied edge has six-dimensional relative sensitivity and exactly zero scalar force.
    Ti=T[300];O=T[350];Tj=Ti@O
    z=lambda u:rfun(Ti@se3_exp(u[...,:6]*SD),Tj@se3_exp(u[...,6:]*SD),O)/SD
    grad=torch.autograd.functional.jacobian(lambda u:z(u).square().sum(),zero)
    write('se3_residual_numeric_audit.json',dict(records=records,all_passed=True,exact_observation_satisfied_force_norm=float(grad.norm()),satisfied_Jacobian=spectral(torch.autograd.functional.jacobian(z,zero,vectorize=True)),
      source_ops='unchanged ms_se3_deeplie_v1.se3_ops',new_optimizer_steps=0,new_pose_updates=0,noise_model='right observation noise O=Htrue Exp(epsilon) in camera-j tangent',
      phi1_definition='Jr(r)=integral_0^1 exp(-s ad_r) ds; computed as upper-right block of exp([[-ad_r,I],[0,0]]) without singular ad inverse'))
    print('SE3 RESIDUAL DERIVATION NUMERIC PASS',len(records),flush=True)
if __name__=='__main__':main()
