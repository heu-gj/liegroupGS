"""Independent implementation of D and pre-calibrated single nonlinear control."""
import torch
from torch import nn
from .common import scales

def gates(q,a,b):
    return torch.stack((a/(q+a),q*(b-a)/((q+a)*(q+b)),q/(q+b)),-1)

def excess(q,a):
    x=q/a
    # Match historical near-origin implementation and derivatives, no detach.
    polynomial=a*x.square()*(.5-x/3+x.square()/4-x**3/5+x**4/6)
    return torch.where(x<1e-3,polynomial,q-a*torch.log1p(x))

def bands(q,a,b):
    fa=excess(q,a);fb=excess(q,b)
    return torch.stack((q-fa,fa-fb,fb),-1)

def slope(q,a,b):return .25+.5*a/(q+a)+.25*b/(q+b)

def control_calibration(cfg):
    cR=slope(1.,*cfg['D']['rotation_ab']);cT=slope(1.,*cfg['D']['translation_ab'])
    c=(cR+cT)/2;d2=2*c*c/(1-c*c)
    return dict(cR=cR,cT=cT,c=c,delta_squared=d2,reference_modal_relative_errors=[c/cR-1,c/cT-1])

class Aggregation(nn.Module):
    def __init__(self,name,cfg):
        super().__init__()
        if name not in ('D','control'):raise ValueError(name)
        self.name=name;self.cfg=cfg
        self.register_buffer('D',scales(cfg));self.register_buffer('W',torch.eye(6))
        self.register_buffer('beta',torch.tensor(cfg['D']['beta']))
        self.delta2=control_calibration(cfg)['delta_squared']
    def energies(self,xi):
        u=xi/self.D
        return u[...,:3].square().sum(-1),u[...,3:].square().sum(-1)
    def terms(self,xi):
        qr,qt=self.energies(xi)
        if self.name=='D':
            return self.beta*(bands(qr,*self.cfg['D']['rotation_ab'])+bands(qt,*self.cfg['D']['translation_ab']))
        q=qr+qt
        return (2*q/(torch.sqrt(1+q/self.delta2)+1))[...,None]
    def forward(self,xi):return self.terms(xi).sum(-1)
    def modal_gates(self,xi):
        qr,qt=self.energies(xi)
        return torch.stack((gates(qr,*self.cfg['D']['rotation_ab']),gates(qt,*self.cfg['D']['translation_ab'])),-2)
    def check_spd(self):
        e=torch.linalg.eigvalsh(self.W)
        assert not self.W.requires_grad and torch.equal(e,torch.ones(6))
        assert len(list(self.parameters()))==0
        return dict(eigenvalues=e.tolist(),condition=1.,trace=6.,trainable=False)
