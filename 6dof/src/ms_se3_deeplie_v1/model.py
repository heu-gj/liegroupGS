"""Shared exact SE(3) representation; metric/loss branches never alter generators."""
from __future__ import annotations
import copy
import math
import torch
from torch import nn
from .analytical import AnalyticalSE3Representation
from .se3_ops import se3_log,se3_relative
from .metrics import PositiveDefiniteMetric,pseudo_huber,quadratic


class SingleMetric(nn.Module):
    """A: xi^T A xi, with A in mixed rad/m physical twist coordinates.

    This metric baseline shares the exact 16D pose representation. A may be
    explicitly supplied as the equivalent metric of a frozen multibranch model.
    """
    def __init__(self,matrix=None,*,learnable=False):
        super().__init__()
        self.representation=AnalyticalSE3Representation()
        self.metric=PositiveDefiniteMetric(init_matrix=matrix,learnable=learnable)

    def encode(self,t):return self.representation.encode(t)

    def forward(self,t_ref,t):
        return self.from_twist(se3_log(se3_relative(t_ref,t,action='right')))

    def from_twist(self,xi):
        matrix=self.metric()
        return {'loss':quadratic(xi,matrix),'xi':xi,'physical_metric':matrix}


class MSSE3DeepLie(nn.Module):
    """B: Three quadratic metrics, exactly equivalent to one weighted SPD metric.

    u_k=D_k^-1 xi, W_k=L_k L_k^T+eps I, A_k=D_k^-T W_k D_k^-1.
    L=sum(alpha_k * enabled_k * xi^T A_k xi). Weights do not depend on xi.
    Ablation masks do not renormalize weights, making each contribution explicit.
    """
    nonlinear=False

    def __init__(self,config):
        super().__init__()
        self.config=copy.deepcopy(config)
        scales=config['branch_scales']
        if len(scales)!=3 or [x['name'] for x in scales]!=['S','M','L']:
            raise ValueError('exactly S, M and L branches required')
        d=[]
        for scale in scales:
            theta=math.radians(scale['rotation_deg']);length=scale['translation_m']
            if not math.isfinite(theta) or not math.isfinite(length) or min(theta,length)<=0:
                raise ValueError('physical scales must be finite positive radians/meters')
            d.append([theta]*3+[length]*3)
        alpha=torch.as_tensor(config['alpha'],dtype=torch.float64)
        enabled=torch.as_tensor(config.get('enabled',[True]*3),dtype=torch.bool)
        if alpha.shape!=(3,) or enabled.shape!=(3,) or not torch.isfinite(alpha).all() or bool((alpha<0).any()) or float((alpha*enabled).sum())<=0:
            raise ValueError('at least one enabled positive nonnegative weight required')
        if config.get('renormalize_weights_after_ablation',False):
            raise ValueError('this version explicitly preserves weights under ablation')
        self.register_buffer('coordinate_scales',torch.tensor(d,dtype=torch.float64))
        self.register_buffer('alpha',alpha)
        self.register_buffer('enabled',enabled)
        self.representation=AnalyticalSE3Representation()
        self.metrics=nn.ModuleList([PositiveDefiniteMetric(
            init_matrix=config.get('metric_initial_matrices',[None]*3)[i],
            epsilon=config.get('metric_epsilon',1e-6),
            diag_floor=config.get('metric_diagonal_floor',1e-4),
            learnable=config.get('learnable_metrics',True)) for i in range(3)])

    def encode(self,t):return self.representation.encode(t)

    def physical_metrics(self):
        result=[]
        for i,metric in enumerate(self.metrics):
            inv=1/self.coordinate_scales[i]
            result.append(metric()*inv[:,None]*inv[None,:])
        return torch.stack(result)

    def effective_weights(self,enabled=None):
        mask=self.enabled if enabled is None else torch.as_tensor(enabled,dtype=torch.bool,device=self.enabled.device)
        if mask.shape!=(3,) or float((self.alpha*mask).sum())<=0:
            raise ValueError('ablation must leave at least one positively weighted branch')
        return self.alpha*mask

    def equivalent_metric(self,enabled=None):
        return torch.einsum('k,kij->ij',self.effective_weights(enabled),self.physical_metrics())

    def residual(self,t_ref,t):
        return se3_log(se3_relative(t_ref,t,action='right'))

    def branch_features(self,xi):
        u=xi[...,None,:]/self.coordinate_scales
        # A feature-space factorization, not three independent group encoders.
        f=torch.stack([(self.metrics[i].whitening_factor()@u[...,i,:,None]).squeeze(-1)
                       for i in range(3)],dim=-2)
        return u,f

    def from_twist(self,xi,*,enabled=None):
        u,features=self.branch_features(xi)
        q=torch.stack([quadratic(u[...,i,:],self.metrics[i]()) for i in range(3)],dim=-1)
        weights=self.effective_weights(enabled)
        values=q
        attenuation=torch.ones_like(q)
        if self.nonlinear:
            values=torch.stack([pseudo_huber(q[...,i],self.deltas[i]) for i in range(3)],-1)
            attenuation=torch.stack([torch.rsqrt(1+q[...,i]/self.deltas[i]**2) for i in range(3)],-1)
        weighted=values*weights
        return {'loss':weighted.sum(-1),'branch_loss':values,'weighted_branch_loss':weighted,
                'branch_quadratic':q,'branch_attenuation':attenuation,
                'xi':xi,'normalized_branch_residual':u,'whitened_branch_features':features,
                'weights':weights,'physical_metrics':self.physical_metrics()}

    def forward(self,t_ref,t,*,enabled=None):
        out=self.from_twist(self.residual(t_ref,t),enabled=enabled)
        out['z_ref']=self.encode(t_ref);out['z']=self.encode(t)
        return out


class MSSE3ScaleSeparated(MSSE3DeepLie):
    """C: distinct smooth pseudo-Huber transition radii, same exact representation.

    A nonquadratic multiscale response is not a hard/competitive scale router.
    Smaller normalized scales can dominate every amplitude. This limitation is
    measured instead of assuming different branch ownership of different motions.
    """
    nonlinear=True

    def __init__(self,config):
        super().__init__(config)
        self.deltas=tuple(float(x) for x in config.get('pseudo_huber_delta',[1.]*3))
        if len(self.deltas)!=3 or any(not math.isfinite(x) or x<=0 for x in self.deltas):
            raise ValueError('three finite positive robust deltas required')

    def equivalent_metric(self,enabled=None):
        raise ValueError('no constant equivalent quadratic metric for this nonlinear loss')

    def local_origin_metric(self,enabled=None):
        """Hessian at xi=0 is twice this metric, not a global equivalence."""
        return torch.einsum('k,kij->ij',self.effective_weights(enabled),self.physical_metrics())

    def xi_hessian(self,xi,enabled=None):
        """Exact six-coordinate Hessian. Positive definite for finite xi, W SPD.

        This is not generally the full Hessian under nonlinear right retraction
        at a nonzero error; diagnostics calculate that separately.
        """
        a=self.physical_metrics()
        v=torch.einsum('kij,...j->...ki',a,xi)
        q=torch.einsum('...i,...ki->...k',xi,v)
        delta=xi.new_tensor(self.deltas)
        h=torch.rsqrt(1+q/delta.square())
        hs=2*h[...,None,None]*a-2*(h**3/delta.square())[...,None,None]*v[..., :, :,None]*v[..., :,None,:]
        return torch.einsum('k,...kij->...ij',self.effective_weights(enabled),hs)


class NeuralPoseEncoder(nn.Module):
    """Fresh untrained 12->64->64->16 SiLU interface control.

    Architecture follows the existing pose MLP, but no historical code is imported,
    no checkpoint is loaded, and no trained-model comparison is implied.
    """
    def __init__(self,seed=44922,width=64,latent_dim=16,translation_scale_m=1.):
        super().__init__()
        if not math.isfinite(translation_scale_m) or translation_scale_m<=0 or latent_dim!=16:raise ValueError('positive length and 16D output required')
        rng=torch.random.get_rng_state()
        try:
            torch.manual_seed(seed)
            self.encoder=nn.Sequential(nn.Linear(12,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,latent_dim))
        finally:torch.random.set_rng_state(rng)
        self.translation_scale_m=translation_scale_m
        self.reference_action=AnalyticalSE3Representation()

    def encode(self,t):
        features=torch.cat((t[...,:3,3]/self.translation_scale_m,t[...,:3,:3].flatten(-2)),-1)
        return self.encoder(features)

    def forward(self,t):return self.encode(t)
