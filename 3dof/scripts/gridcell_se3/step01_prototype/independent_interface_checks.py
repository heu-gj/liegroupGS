"""Independent adjoint motions and exhaustive cubic subgroup positive controls."""
from common import *
from group_audits import discrete_grid_action
import itertools

def main():
    setup();cfg,grid=load_frozen();gen=torch.Generator().manual_seed(2026112806);A=se3_exp(torch.randn(128,6,generator=gen)*.7);eta=torch.randn(128,6,generator=gen)*.3;zeta=torch.randn(128,6,generator=gen)*.2
    Ade=(adjoint(A)@eta[...,None]).squeeze(-1);Adz=(adjoint(A)@zeta[...,None]).squeeze(-1)
    d=se3_exp(eta);T=A@d
    errors=dict(adjoint_conjugacy_independent_motion=maxerr(A@d@inverse_pose(A),se3_exp(Ade)),adjoint_vs_direct_hat_conjugacy=maxerr(hat6(Ade),A@hat6(eta)@inverse_pose(A)),adjoint_inverse=maxerr(adjoint(inverse_pose(A)),torch.linalg.inv(adjoint(A))),adjoint_lie_bracket=maxerr((adjoint(A)@lie_bracket(eta,zeta)[...,None]).squeeze(-1),lie_bracket(Ade,Adz)),left_right_independent_motion=maxerr(left_update(A,Ade),right_update(A,eta)),finite_world_translation_coupling=maxerr(T[...,:3,3],A[...,:3,3]+(A[...,:3,:3]@d[...,:3,3,None]).squeeze(-1)))
    points=torch.randn(128,4,generator=gen);points[:,-1]=1;B=se3_exp(zeta)
    errors['column_point_composition']=maxerr(((A@B)@points[...,None]).squeeze(-1),(A@(B@points[...,None])).squeeze(-1))
    rotations=[]
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((-1.,1.),repeat=3):
            Q=torch.eye(3)[list(perm)]*torch.tensor(signs)[:,None]
            if torch.linalg.det(Q)>.5:rotations.append(Q)
    assert len(rotations)==24
    c=torch.tensor(grid.normalizer.center_m);p=c+torch.randn(64,3,generator=gen)*grid.normalizer.length_m;t=torch.tensor([.12,-.08,.23]);actions=[];cubic_action=[];cubic_comp=[]
    for Q in rotations:
        M,res=discrete_grid_action(grid,Q,t);actions.append(M);cubic_action.append(maxerr(grid(p@Q.T+t),(M@grid(p)[...,None]).squeeze(-1)))
    for i,Q1 in enumerate(rotations):
        for j,Q2 in enumerate(rotations):
            expected,_=discrete_grid_action(grid,Q2@Q1,Q2@t+t);cubic_comp.append(maxerr(expected,actions[j]@actions[i]))
    errors['all_24_cubic_actions']=max(cubic_action);errors['all_576_cubic_compositions']=max(cubic_comp)
    passed=max(errors.values())<cfg['thresholds']['float64_group_max_abs']
    write('independent_interface_audit.json',dict(passed=passed,independent_motion_count=128,explanation='Adjoint motion eta is independently drawn from the pose A, avoiding a self-commuting conjugacy-only check.',errors=errors,cubic_rotations_tested=24,cubic_compositions_tested=576,threshold=cfg['thresholds']['float64_group_max_abs'],general_SO3_closed=False,training=False))
    print('INDEPENDENT INTERFACE CHECKS',passed,len(errors),'max error',max(errors.values()),flush=True)
if __name__=='__main__':main()
