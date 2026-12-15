import torch
from torch import nn
from src.cameras.se3 import rotation_geodesic
from src.se3_deeplie_v1.representation import rotation_from_columns
from src.se3_deeplie_pretrain_v1.inference import load_representation
from .common import *

def teacher_entry(kind,seed=None):
 manifest=json.loads((ROOT/config()['teacher_source']/'checkpoint_manifest.json').read_text());seed=config()['teacher_seed'] if seed is None else seed;return next(e for e in manifest['entries'] if e['seed']==seed and e['kind']==kind)

def load_teacher(kind,device='cpu'):
 entry=teacher_entry(kind);m,p=load_representation(ROOT/entry['best_path'],device,entry['best_sha256']);m.requires_grad_(False);m.eval();return m,entry

class RGBNet(nn.Module):
 def __init__(self,output):
  super().__init__();self.features=nn.Sequential(nn.Conv2d(3,16,5,2,2),nn.SiLU(),nn.Conv2d(16,32,3,2,1),nn.SiLU(),nn.Conv2d(32,64,3,2,1),nn.SiLU(),nn.Conv2d(64,96,3,2,1),nn.SiLU(),nn.AdaptiveAvgPool2d((4,5)),nn.Flatten(),nn.Linear(96*4*5,256),nn.SiLU());self.head=nn.Linear(256,output)
  nn.init.normal_(self.head.weight,std=.001);nn.init.zeros_(self.head.bias)
 def forward(self,image):return self.head(self.features(image))

class RGBPose(nn.Module):
 def __init__(self,kind,center,scale,latent_mean=None,latent_scale=None):
  super().__init__();self.kind=kind;self.net=RGBNet(9 if kind=='A' else 16);self.teacher=None
  self.register_buffer('center',torch.as_tensor(center).float());self.register_buffer('scale',torch.as_tensor(scale).float().reshape(()))
  self.register_buffer('latent_mean',torch.zeros(16) if latent_mean is None else torch.as_tensor(latent_mean).float());self.register_buffer('latent_scale',torch.tensor(1.) if latent_scale is None else torch.as_tensor(latent_scale).float().reshape(()))
  if kind=='A':
   with torch.no_grad():self.net.head.bias[3:]=torch.tensor([1.,0.,0.,1.,0.,0.])
  else:self.teacher,_=load_teacher(kind)
 def train(self,mode=True):
  super().train(mode)
  if self.teacher is not None:self.teacher.eval()
  return self
 def forward(self,image):
  y=self.net(image)
  if self.kind=='A':
   R=rotation_from_columns(y);t=y[...,:3]*self.scale+self.center;last=y.new_tensor([0,0,0,1]).expand(y.shape[:-1]+(1,4));T=torch.cat((torch.cat((R,t[...,None]),-1),last),-2);return T,y
  z=y*self.latent_scale+self.latent_mean;return self.teacher.reconstruct_pose(z),y
 def latent_targets(self,T):
  assert self.teacher is not None
  with torch.no_grad():return (self.teacher(T)-self.latent_mean)/self.latent_scale
 def counts(self):
  return {'RGB_trainable':sum(p.numel() for p in self.net.parameters()),'teacher_frozen':0 if self.teacher is None else sum(p.numel() for p in self.teacher.parameters()),'backbone_trainable':sum(p.numel() for p in self.net.features.parameters()),'output_head_trainable':sum(p.numel() for p in self.net.head.parameters())}

def losses(model,pred,T,y,target_latent=None):
 t=((pred[:,:3,3]-T[:,:3,3])/model.scale).square().sum(-1).mean();angle=rotation_geodesic(pred[:,:3,:3],T[:,:3,:3]);r=angle.square().mean();z=y.new_tensor(0.) if target_latent is None else (y-target_latent).square().mean();w=config()['loss_weights'];return w['translation']*t+w['rotation']*r+w['latent_B_C']*z,{'translation':t,'rotation':r,'latent':z}

def make_model(kind,stats):return RGBPose(kind,stats['center'],stats['scale'],stats.get(kind,{}).get('mean'),stats.get(kind,{}).get('scale'))
