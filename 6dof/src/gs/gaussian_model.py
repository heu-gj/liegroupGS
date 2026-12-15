"""Full-world 3D Gaussian container. No camera or planar assumptions."""
import torch
from torch import nn

class GaussianModel(nn.Module):
    def __init__(self,xyz,color,scale):
        super().__init__();n=len(xyz)
        self.xyz=nn.Parameter(xyz.clone())
        self.color=nn.Parameter(torch.logit(color.clamp(.01,.99)))
        self.log_scale=nn.Parameter(torch.log(scale.expand(n,3).clone()))
        self.quaternion=nn.Parameter(torch.cat((torch.ones(n,1,device=xyz.device),torch.zeros(n,3,device=xyz.device)),1))
        self.opacity_logit=nn.Parameter(torch.full((n,),torch.logit(torch.tensor(.5)).item(),device=xyz.device))
    def values(self):
        return dict(means=self.xyz,colors=self.color.sigmoid(),scales=self.log_scale.clamp(-8,-1).exp(),
                    quats=self.quaternion/self.quaternion.norm(dim=-1,keepdim=True).clamp_min(1e-8),
                    opacities=self.opacity_logit.sigmoid())
    def groups(self,cfg):
        return [{'params':[self.xyz],'lr':cfg['xyz_lr']},{'params':[self.color],'lr':cfg['color_lr']},
                {'params':[self.log_scale],'lr':cfg['scale_lr']},{'params':[self.quaternion],'lr':cfg['rotation_lr']},
                {'params':[self.opacity_logit],'lr':cfg['opacity_lr']}]
