"""SE(3) encoders and a learned-basis, exact homogeneous group representation.
No Euler-angle feature, global Log(T), or new camera convention is introduced.
"""
import torch
from torch import nn
from src.cameras.se3 import inverse,se3_exp

class PoseNormalizer(nn.Module):
 def __init__(self,center,scale):
  super().__init__();self.register_buffer('center',torch.as_tensor(center).float());self.register_buffer('scale',torch.as_tensor(scale).float().reshape(()))
 def pose(self,T):
  """P(T)=A T B, with A=[I/s,-c/s;0,1], B=diag(s,s,s,1)."""
  top=torch.cat((T[...,:3,:3],((T[...,:3,3]-self.center)/self.scale)[...,None]),-1)
  return torch.cat((top,T[...,3:4,:]),-2)
 def features(self,T):
  P=self.pose(T);return torch.cat((P[...,:3,3],P[...,:3,:3].flatten(-2)),-1)
 def target(self,T):
  P=self.pose(T);return torch.cat((P[...,:3,3],P[...,:3,:2].flatten(-2)),-1)
 def left(self,g):
  """A g A^-1: translation=(u+R c-c)/s, not u/s alone."""
  R=g[...,:3,:3];v=(g[...,:3,3]+(R@self.center[...,None]).squeeze(-1)-self.center)/self.scale
  return torch.cat((torch.cat((R,v[...,None]),-1),g[...,3:4,:]),-2)
 def right(self,h):
  """B^-1 h B: right-local translation is simply divided by s."""
  return torch.cat((torch.cat((h[...,:3,:3],h[...,:3,3:4]/self.scale),-1),h[...,3:4,:]),-2)

def physical_embedding(normalizer,T):return normalizer.pose(T).transpose(-1,-2).flatten(-2)

def rotation_from_columns(values):
 """9-target layout: t3 then row-major first two columns R[:,:2]."""
 columns=values[...,3:].reshape(values.shape[:-1]+(3,2));a=columns[...,0];b=columns[...,1];u=torch.nn.functional.normalize(a,dim=-1,eps=1e-8);v=b-(u*b).sum(-1,keepdim=True)*u;v=torch.nn.functional.normalize(v,dim=-1,eps=1e-8);w=torch.linalg.cross(u,v,dim=-1);return torch.stack((u,v,w),-1)

class PoseRepresentation(nn.Module):
 def __init__(self,kind,center,scale,width=64,latent_dim=16):
  super().__init__();assert kind in ['A','B','C'];assert latent_dim==16;self.kind=kind;self.normalizer=PoseNormalizer(center,scale);self.latent_dim=latent_dim
  self.encoder=None if kind=='A' else nn.Sequential(nn.Linear(12,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,latent_dim))
  self.decoder=nn.Sequential(nn.Linear(latent_dim,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,9))
  # Orthogonal basis constrains conditioning and preserves latent distance scales.
  self.gauge_upper=None if kind=='A' else nn.Parameter(torch.zeros(latent_dim*(latent_dim-1)//2))
  indices=torch.triu_indices(latent_dim,latent_dim,offset=1);self.register_buffer('upper_rows',indices[0]);self.register_buffer('upper_cols',indices[1])
 def gauge(self):
  if self.gauge_upper is None:return torch.eye(16,device=self.normalizer.center.device,dtype=self.normalizer.center.dtype)
  K=self.gauge_upper.new_zeros(16,16).index_put((self.upper_rows,self.upper_cols),self.gauge_upper);return torch.matrix_exp(K-K.T)
 def encode(self,T):
  if self.encoder is None:return physical_embedding(self.normalizer,T)
  return self.encoder(self.normalizer.features(T))@self.gauge().T
 def forward(self,T):return self.encode(T)
 def decode(self,z):return self.decoder(z)
 def action(self,g,z):
  """Left action M(g)=S [I4 kron (A g A^-1)] S^-1 on column latent."""
  S=self.gauge();v=(z@S).reshape(z.shape[:-1]+(4,4));h=self.normalizer.left(g);out=(h.unsqueeze(-3)@v.unsqueeze(-1)).squeeze(-1).flatten(-2);return out@S.T
 def motion_matrix(self,g):
  h=self.normalizer.left(g);I=torch.eye(4,device=h.device,dtype=h.dtype);D=torch.einsum('ab,...ij->...aibj',I,h).reshape(h.shape[:-2]+(16,16));S=self.gauge();return S@D@S.T
 def right_motion_matrix(self,h):
  hn=self.normalizer.right(h);I=torch.eye(4,device=hn.device,dtype=hn.dtype);D=torch.einsum('...ab,ij->...aibj',hn.transpose(-1,-2),I).reshape(hn.shape[:-2]+(16,16));S=self.gauge();return S@D@S.T
 def reconstruct_pose(self,z):
  y=self.decode(z);R=rotation_from_columns(y);p=y[...,:3]*self.normalizer.scale+self.normalizer.center;last=y.new_tensor([0,0,0,1]).expand(y.shape[:-1]+(1,4));return torch.cat((torch.cat((R,p[...,None]),-1),last),-2)
 def parameter_counts(self):
  return {'total':sum(p.numel() for p in self.parameters()),'encoder':0 if self.encoder is None else sum(p.numel() for p in self.encoder.parameters()),'decoder':sum(p.numel() for p in self.decoder.parameters()),'motion_gauge':0 if self.gauge_upper is None else self.gauge_upper.numel()}
 def exact_physical_reference(self,T):return physical_embedding(self.normalizer,T)@self.gauge().T

def relative_left(Ti,Tj):return Tj@inverse(Ti)
def relative_right(Ti,Tj):return inverse(Ti)@Tj
