"""6DoF features with physical SE(3) motion; no claim of full latent equivariance."""
import torch
from torch import nn
from .grid_cell_3d import GridCell3D
from .rotation_encoding import RotationEncoding
from .se3_interface import validate_pose

class GridPoseEncoding(nn.Module):
    def __init__(self,position:GridCell3D,interaction=None):
        super().__init__()
        if not position.output_dim:raise ValueError('joint pose encoding requires at least one position scale')
        if interaction is not None:raise NotImplementedError('Interaction features reserved; this stage uses independent branches')
        self.position=position;self.rotation=RotationEncoding();self.interaction=None
    @property
    def output_dim(self):return self.position.output_dim+self.rotation.output_dim
    def branches(self,T):
        if not validate_pose(T).all():raise ValueError('T must be a valid OpenCV T_c2w')
        return self.position(T[...,:3,3]),self.rotation(T[...,:3,:3])
    def forward(self,T):return torch.cat(self.branches(T),-1)
    def right_jacobians(self,T):
        if not validate_pose(T).all():raise ValueError('T must be a valid SE(3) matrix')
        R,t=T[...,:3,:3],T[...,:3,3];j=self.position.position_jacobian(t)@R;jr=self.rotation.right_jacobian(R)
        jp=torch.cat((torch.zeros_like(j),j),-1);jr=torch.cat((jr,torch.zeros_like(jr)),-1)
        return dict(position=jp,rotation=jr,joint=torch.cat((jp,jr),-2))
