import math,time
import torch,numpy as np
from src.cameras.se3 import rotation_geodesic
from .common import *

@torch.no_grad()
def infer(model,images,batch_size=16):
 model.eval();pred=[];lat=[]
 for x in images.split(batch_size):
  T,z=model(x);pred.append(T);lat.append(z)
 return torch.cat(pred),torch.cat(lat)

@torch.no_grad()
def metrics(T,gt):
 error=(T[:,:3,3]-gt[:,:3,3]).double();dist=error.norm(dim=-1);angle=rotation_geodesic(T[:,:3,:3].double(),gt[:,:3,:3].double())*180/math.pi;R=T[:,:3,:3].double();ortho=(R.transpose(-1,-2)@R-torch.eye(3,device=R.device)).abs();det=torch.linalg.det(R)
 return {'translation_rmse_m':float(dist.square().mean().sqrt()),'translation_mae_m':float(dist.mean()),'translation_median_m':float(dist.median()),'translation_max_m':float(dist.max()),'rotation_geodesic_rmse_deg':float(angle.square().mean().sqrt()),'rotation_geodesic_mae_deg':float(angle.mean()),'rotation_median_deg':float(angle.median()),'rotation_max_deg':float(angle.max()),'world_axis':{a:{'rmse_m':float(error[:,i].square().mean().sqrt()),'mae_m':float(error[:,i].abs().mean()),'bias_m':float(error[:,i].mean())} for i,a in enumerate('xyz')},'rotation_orthogonality_max_abs':float(ortho.max()),'rotation_det_max_error':float((det-1).abs().max()),'valid_SE3':bool(torch.isfinite(T).all() and ortho.max()<1e-4 and (det-1).abs().max()<1e-4),'per_view_translation_m':dist.cpu().tolist(),'per_view_rotation_deg':angle.cpu().tolist()}

@torch.no_grad()
def selection(model,images,gt):
 T,_=infer(model,images);angle=rotation_geodesic(T[:,:3,:3],gt[:,:3,:3]);return float((((T[:,:3,3]-gt[:,:3,3])/model.scale).square().sum(-1)+angle.square()).mean()),metrics(T,gt)

def save_checkpoint(path,model,opt,step,stats,extra):
 torch.save({'model':model.state_dict(),'optimizer':opt.state_dict() if opt else None,'kind':model.kind,'step':step,'stats':stats,'config':config(),**extra},path)

def load_checkpoint(path,device='cpu'):
 from .model import make_model
 p=torch.load(path,map_location='cpu',weights_only=False);m=make_model(p['kind'],p['stats']);m.load_state_dict(p['model'],strict=True);m.to(device).eval();return m,p
