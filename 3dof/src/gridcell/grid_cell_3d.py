"""Fixed-frequency 3D position code. An R^3 translation action, not an SE(3) rep.

Each frequency is one two-dimensional cos/sin unit. All learned parameter counts
are zero. Physical angular frequencies are rad/m; normalization is reversible
and isotropic. A future learner may supply wavevectors to encode_with_wavevectors
without changing the physical meaning, but this prototype never creates one.
"""
from dataclasses import dataclass
import math
import torch
from torch import nn
from .se3_interface import check_tensor

@dataclass(frozen=True)
class PositionNormalizer:
    center_m: tuple
    length_m: float
    def __post_init__(self):
        if len(self.center_m)!=3 or not math.isfinite(self.length_m) or self.length_m<=0 or not all(math.isfinite(c) for c in self.center_m):raise ValueError('invalid train-only normalizer')
    @classmethod
    def from_training_positions(cls,p):
        check_tensor(p,(3,),'train positions')
        if p.ndim!=2 or p.shape[0]<2:raise ValueError('expected N x 3 training positions')
        return cls(tuple(p.mean(0).tolist()),float(torch.linalg.vector_norm(p.amax(0)-p.amin(0))))
    def normalize(self,p):
        check_tensor(p,(3,),'position_m');return (p-p.new_tensor(self.center_m))/self.length_m
    def denormalize(self,u):
        check_tensor(u,(3,),'normalized_position');return u*self.length_m+u.new_tensor(self.center_m)

class GridCell3D(nn.Module):
    scales=('S','M','L')
    def __init__(self,normalizer,wavevectors_rad_per_m,phases_rad,scale_labels,enabled_scales=('S','M','L'),*,frequency_mode='fixed'):
        super().__init__()
        if frequency_mode!='fixed':raise NotImplementedError('Frequency learning is reserved for a later authorized stage')
        k=torch.as_tensor(wavevectors_rad_per_m,dtype=torch.float64);b=torch.as_tensor(phases_rad,dtype=torch.float64)
        check_tensor(k,(3,),'wavevectors')
        if k.ndim!=2 or b.shape!=(len(k),) or len(scale_labels)!=len(k) or not torch.isfinite(b).all():raise ValueError('invalid frequency design')
        if not set(scale_labels)<=set(self.scales):raise ValueError('unknown scale label')
        if len(set(enabled_scales))!=len(enabled_scales) or not set(enabled_scales)<=set(self.scales):raise ValueError('invalid enabled scales')
        if (k.norm(dim=-1)<=0).any():raise ValueError('zero spatial frequency is not allowed')
        for i in range(len(k)):
            for j in range(i):
                if min(float((k[i]-k[j]).norm()),float((k[i]+k[j]).norm()))<1e-12:raise ValueError('duplicate frequency up to sign')
        self.normalizer=normalizer;self.scale_labels=tuple(scale_labels);self.enabled_scales=tuple(s for s in self.scales if s in enabled_scales);self.frequency_mode=frequency_mode
        self.register_buffer('wavevectors_rad_per_m',k);self.register_buffer('phases_rad',b)
    @classmethod
    def from_config(cls,cfg,enabled_scales=('S','M','L')):
        n=cfg['normalizer'];units=cfg['units'];return cls(PositionNormalizer(tuple(n['center_m']),n['length_m']),[u['wavevector_rad_per_m'] for u in units],[u['phase_at_train_center_rad'] for u in units],[u['scale'] for u in units],enabled_scales)
    def _indices(self,scales=None):
        scales=self.enabled_scales if scales is None else tuple(scales)
        if len(set(scales))!=len(scales) or not set(scales)<=set(self.scales):raise ValueError('invalid scales')
        return [i for i,s in enumerate(self.scale_labels) if s in scales]
    @property
    def output_dim(self):return 2*len(self._indices())
    @property
    def learned_parameter_count(self):return sum(p.numel() for p in self.parameters())
    def selected_wavevectors(self,scales=None):return self.wavevectors_rad_per_m[self._indices(scales)]
    def phases(self,p,scales=None):
        u=self.normalizer.normalize(p);idx=self._indices(scales);k=self.wavevectors_rad_per_m[idx].to(p)*self.normalizer.length_m;b=self.phases_rad[idx].to(p)
        return u@k.T+b
    def forward(self,p,scales=None):
        a=self.phases(p,scales);return torch.stack((a.cos(),a.sin()),-1).flatten(-2)
    def encode_with_wavevectors(self,p,k_physical_rad_per_m,phases_at_center_rad):
        """Functional extension point; no internal frequency parameter/update."""
        check_tensor(p,(3,),'p');check_tensor(k_physical_rad_per_m,(3,),'k')
        a=self.normalizer.normalize(p)@(k_physical_rad_per_m*self.normalizer.length_m).T+phases_at_center_rad
        return torch.stack((a.cos(),a.sin()),-1).flatten(-2)
    def position_jacobian(self,p,scales=None):
        a=self.phases(p,scales);k=self.selected_wavevectors(scales).to(p)
        return torch.stack((-a.sin()[...,None]*k,a.cos()[...,None]*k),-2).flatten(-3,-2)
    def translation_action(self,delta_m,scales=None):
        check_tensor(delta_m,(3,),'delta_m');a=delta_m@self.selected_wavevectors(scales).to(delta_m).T;c,s=a.cos(),a.sin();n=a.shape[-1]
        blocks=torch.stack((c,-s,s,c),-1).reshape(a.shape+(2,2));eye=torch.eye(n,dtype=a.dtype)
        return torch.einsum('...iab,ij->...iajb',blocks,eye).reshape(a.shape[:-1]+(2*n,2*n))
    def translation_generators(self,scales=None):
        k=self.selected_wavevectors(scales);n=len(k);base=k.new_tensor([[0,-1],[1,0]]);eye=torch.eye(n,dtype=k.dtype)
        return torch.einsum('id,ab,ij->diajb',k,base,eye).reshape(3,2*n,2*n)
