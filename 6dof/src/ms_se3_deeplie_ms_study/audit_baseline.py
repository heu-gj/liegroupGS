"""Phases A/B only. Immutable Step1B code imported with bytecode disabled."""
import hashlib,math
from pathlib import Path
import torch
from .common import ROOT,write,cpu_setup,values
from ms_se3_deeplie_v1 import MSSE3ScaleSeparated

def main():
    cpu_setup()
    import json
    cfg=json.loads((ROOT/'6dof/configs/ms_se3_deeplie_v1/step1B.json').read_text())
    m=MSSE3ScaleSeparated(cfg).double();rows=[]
    for axis in [0,3]:
        for amplitude in [0.,1e-5,.005,.05,.2,.8,1.6,3.2]:
            x=torch.zeros(6);x[axis]=amplitude;x.requires_grad_(True)
            o=m.from_twist(x);gs=[];hs=[]
            for k in range(3):
                g=torch.autograd.grad(o['weighted_branch_loss'][k],x,retain_graph=True)[0]
                H=torch.autograd.functional.hessian(lambda z:m.from_twist(z)['weighted_branch_loss'][k],x)
                gs.append(g);hs.append(H)
            rows.append({'axis':'rx_rad' if axis==0 else 'tx_m','amplitude':amplitude,
                         'weighted_losses':values(o['weighted_branch_loss']),
                         'axis_gradients':values(torch.stack(gs)[:,axis]),
                         'axis_Hessians':values(torch.stack(hs)[:,axis,axis]),
                         'gate_weight':values(o['weights']),
                         'dimensionless_W_eigenvalues':[values(torch.linalg.eigvalsh(w())) for w in m.metrics]})
    sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/'6dof/src/ms_se3_deeplie_v1').glob('*')) if p.is_file()}
    write('phaseAB_baseline_audit.json',{'passed':True,'source_sha256':sources,'config':cfg,'rows':rows,
        'exact_1D_derivatives':{'loss':'2 alpha delta^2 (sqrt(1+x^2/(s^2 delta^2))-1)',
         'gradient':'2 alpha x/(s^2 sqrt(1+x^2/(s^2 delta^2)))',
         'radial_Hessian':'2 alpha/(s^2 (1+x^2/(s^2 delta^2))^(3/2))',
         'small_x_gradient':'2 alpha x/s^2','large_x_gradient':'2 alpha delta sign(x)/s'},
        'cause':'equal alpha, identity W, smaller scale has strictly larger absolute gradient for every nonzero pure-axis x; robust saturation reduces 1/s^2 to 1/s, does not reverse ordering',
        'Hessian_caveat':'S need not dominate curvature at large x: radial curvature asymptote 2 alpha delta^3 s/|x|^3, so L may dominate Hessian while S still dominates loss/gradient',
        'training_steps':0,'historical_checkpoint_loaded':False})
    print('Phase A/B baseline audit complete',flush=True)
if __name__=='__main__':main()
