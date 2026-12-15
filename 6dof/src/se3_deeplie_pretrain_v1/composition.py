"""Uniform evaluation of multi-scale group composition, without fitting any weights."""
import math
import torch,numpy as np
from src.cameras.se3 import inverse,se3_exp
from .common import config
from .data import geom,bins
from .model import relative_left
from .metrics import action_basis

@torch.no_grad()
def multiscale_composition(model,x,cal,bounds,device):
 rng=np.random.default_rng(config()['sampling']['seed']+555);n=len(x['poses']);triples=np.stack([rng.choice(n,3,replace=False) for _ in range(384)]);T=x['poses'].to(device=device,dtype=torch.float32);a=T[triples[:,0]];b=T[triples[:,1]];c=T[triples[:,2]];g1=relative_left(a,b);g2=relative_left(b,c);g3=relative_left(a,c);za=model(a);zc=model(c);S=cal['action_basis_S'].to(device=device,dtype=torch.float32);seq=model.action(g2,model.action(g1,za));direct=model.action(g3,za);seqcal=action_basis(model,g2,action_basis(model,g1,za,S),S);gg=geom(a.cpu().double(),c.cpu().double());bi=bins(gg['d'],gg['r'],bounds);report=[]
 for scale in range(3):
  mask=(bi==scale).to(device);row={'scale':['small','medium','large'][scale],'triple_count':int(mask.sum())}
  if mask.any():row.update({'group_law_max_abs':float((seq[mask]-direct[mask]).abs().max()),'raw_encoded_target_RMSE':float((seq[mask]-zc[mask]).square().mean().sqrt()),'calibrated_encoded_target_RMSE':float((seqcal[mask]-zc[mask]).square().mean().sqrt())})
  report.append(row)
 # A finite noncommuting rotation+translation check at anchors, no scene observation claim.
 v=torch.tensor([.15,.07,-.04,0,0,0],device=device);w=torch.tensor([0,0,0,.25,-.19,.11],device=device);h1=se3_exp(v);h2=se3_exp(w);anchor=T[:8];bb=anchor@h1;cc=bb@h2;reverse=anchor@h2@h1;g1=relative_left(anchor,bb);g2=relative_left(bb,cc);zz=model(anchor);truth=model(cc);twostep=model.action(g2,model.action(g1,zz));noncomm=float((cc-reverse).abs().max())
 return {'observed_multiscale_triplets':report,'synthetic_noncommuting_composition':{'translation_then_rotation_raw_target_RMSE':float((twostep-truth).square().mean().sqrt()),'order_change_physical_matrix_max_abs':noncomm,'source':'mathematical probes at this evaluation split only; no RGB claim'},'group_law_is_architecture_not_learned':True}
