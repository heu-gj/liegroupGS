"""Fixed CPU float64 candidates. Shared group representation is never modified."""
from __future__ import annotations
import math
import torch
from torch import nn
from ms_se3_deeplie_v1.analytical import AnalyticalSE3Representation
from ms_se3_deeplie_v1.se3_ops import se3_log,se3_relative
from ms_se3_deeplie_v1.metrics import pseudo_huber
NAMES=('single_equivalent','three_quadratic','fixed_huber','A_amplitude_gate',
       'B_feature_softmax','C_joint_9_experts','A_normalized_experts',
       'B_normalized_experts','D_integrated_bands')

def partition(q,a,b):
    p=q/(q+a);r=q/(q+b)
    # (p-r) analytically positive, factored to avoid cancellation at huge q.
    return torch.stack((a/(q+a), q*(b-a)/((q+a)*(q+b)), r),-1)

def excess_integral(q,a):
    """q-a log(1+q/a), stable at zero through value/first/second derivatives."""
    x=q/a
    polynomial=a*x.square()*(.5-x/3+x.square()/4-x**3/5+x**4/6)
    return torch.where(x<1e-3,polynomial,q-a*torch.log1p(x))

def integral_bands(q,a,b):
    fa=excess_integral(q,a);fb=excess_integral(q,b)
    return torch.stack((q-fa,fa-fb,fb),-1)

class StudyMechanism(nn.Module):
    def __init__(self,name,cfg,*,temperature=None,beta=None):
        super().__init__()
        if name not in NAMES:raise ValueError(name)
        self.name=name;self.rep=AnalyticalSE3Representation()
        self.temperature=float(temperature or cfg['softmax_temperature'])
        if self.temperature<=0:raise ValueError('positive temperature required')
        scales=torch.tensor([[math.radians(b['rotation_deg'])]*3+[b['translation_m']]*3 for b in cfg['branch_scales']],dtype=torch.float64)
        self.register_buffer('scales',scales)
        # Uniform physical branch gain normalization is explicit, not learned.
        radii=(scales/scales[1]).square().mean(-1).sqrt()
        self.register_buffer('radii',radii)
        self.register_buffer('thresholds',torch.stack((radii[0]*radii[1],radii[1]*radii[2])))
        self.register_buffer('beta',torch.tensor(cfg['integrated_response_beta'] if beta is None else beta,dtype=torch.float64))
        self.labels=['single'] if name=='single_equivalent' else ([f'{a}{b}' for a in 'SML' for b in 'SML'] if name=='C_joint_9_experts' else list('SML'))
        self.kind='integrated' if name=='D_integrated_bands' else 'mixture'

    def encode(self,t):return self.rep.encode(t)
    def residual(self,a,b):return se3_log(se3_relative(a,b,action='right'))
    def forward(self,a,b):return self.from_twist(self.residual(a,b))

    def features(self,x):
        if x.dtype!=torch.float64 or x.device.type!='cpu':raise TypeError('study requires CPU float64')
        if x.shape[-1]!=6:raise ValueError('xi omega_v length six')
        u=x[...,None,:]/self.scales
        return u.square().sum(-1)

    def parts(self,x):
        q=self.features(x);name=self.name
        if name=='D_integrated_bands':
            # Modality energies, each with its own physically meaningful scale.
            qr=(x[...,:3]/self.scales[1,:3]).square().sum(-1)
            qt=(x[...,3:]/self.scales[1,3:]).square().sum(-1)
            ar=self.scales[0,0]/self.scales[1,0];br=self.scales[2,0]/self.scales[1,0]
            at=self.scales[0,3]/self.scales[1,3];bt=self.scales[2,3]/self.scales[1,3]
            gr=partition(qr,ar,br);gt=partition(qt,at,bt)
            terms=self.beta*(integral_bands(qr,ar,br)+integral_bands(qt,at,bt))
            # Smooth illustrative mean of modality gates; actual contributions
            # are obtained by differentiating each integrated term.
            gate=(gr+gt)/2
            return {'terms':terms,'gates':gate,'own':terms,'gate_rotation':gr,'gate_translation':gt,
                    'modal_q':torch.stack((qr,qt),-1)}
        if name=='single_equivalent':
            own=q.mean(-1,keepdim=True);gate=torch.ones_like(own)
        elif name in ['three_quadratic','fixed_huber']:
            own=q if name=='three_quadratic' else pseudo_huber(q)
            gate=torch.ones_like(own)/3
        elif name=='C_joint_9_experts':
            qr=(x[...,:3,None]/self.scales[:,:3].T).square().sum(-2)
            qt=(x[...,3:,None]/self.scales[:,3:].T).square().sum(-2)
            lr=-.5*qr/self.temperature-3*self.scales[:,0].log()
            lt=-.5*qt/self.temperature-3*self.scales[:,3].log()
            gr=torch.softmax(lr,-1);gt=torch.softmax(lt,-1)
            gate=(gr[..., :,None]*gt[...,None,:]).flatten(-2)
            own=pseudo_huber((qr[..., :,None]+qt[...,None,:]).flatten(-2))
            return {'terms':gate*own,'gates':gate,'own':own,'gate_rotation':gr,'gate_translation':gt}
        else:
            own=pseudo_huber(q)
            if name.startswith('A_'):
                qm=(x/self.scales[1]).square().sum(-1)
                gate=partition(qm,self.thresholds[0],self.thresholds[1])
            else:
                logits=-.5*q/self.temperature-self.scales.log().sum(-1)
                gate=torch.softmax(logits,-1)
            if 'normalized' in name:own=own*self.radii.square()
        return {'terms':gate*own,'gates':gate,'own':own}

    def loss_terms(self,x):return self.parts(x)['terms']
    def gates(self,x):return self.parts(x)['gates']
    def own_losses(self,x):return self.parts(x)['own']
    def from_twist(self,x):
        out=self.parts(x);out['loss']=out['terms'].sum(-1);return out
    def ablation_terms(self,x,mask,renormalize=False):
        if len(mask)!=len(self.labels) or any(m<0 for m in mask) or sum(mask)==0:
            raise ValueError('valid nonempty mask required')
        p=self.parts(x);mask_tensor=torch.tensor(mask,dtype=torch.float64,device='cpu')
        if renormalize:
            if self.kind=='integrated':raise ValueError('D integrates slope gates; drop terms or redefine/reintegrate model, do not renormalize its loss gate')
            if self.name.startswith('B_'):
                logits=-.5*self.features(x)/self.temperature-self.scales.log().sum(-1)
                gate=torch.softmax(logits.masked_fill(mask_tensor==0,-torch.inf),-1)
            elif self.name=='C_joint_9_experts':
                qr=(x[...,:3,None]/self.scales[:,:3].T).square().sum(-2)
                qt=(x[...,3:,None]/self.scales[:,3:].T).square().sum(-2)
                lr=-.5*qr/self.temperature-3*self.scales[:,0].log()
                lt=-.5*qt/self.temperature-3*self.scales[:,3].log()
                logits=(lr[..., :,None]+lt[...,None,:]).flatten(-2)
                gate=torch.softmax(logits.masked_fill(mask_tensor==0,-torch.inf),-1)
            else:
                gate=p['gates']*mask_tensor
                gate=gate/gate.sum(-1,keepdim=True)
            return gate*p['own']
        return p['terms']*mask_tensor
