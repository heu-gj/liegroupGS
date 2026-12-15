import math,copy
import torch,numpy as np
from src.cameras.se3 import inverse,rotation_geodesic,update_pose,se3_exp
from .model import *
from .common import *

def ranks(v):
 _,inv,c=np.unique(v,return_inverse=True,return_counts=True);return (np.cumsum(c)-.5*(c+1))[inv]

def pose_metrics(pred,T):
 te=(pred[:,:3,3]-T[:,:3,3]);norm=te.norm(dim=-1);rot=rotation_geodesic(pred[:,:3,:3],T[:,:3,:3])*180/math.pi
 return {'translation_rmse_m':float(norm.square().mean().sqrt()),'translation_mae_m':float(norm.mean()),'rotation_geodesic_rmse_deg':float(rot.square().mean().sqrt()),'rotation_geodesic_mae_deg':float(rot.mean()),'world_axis_rmse_m':{a:float(te[:,i].square().mean().sqrt()) for i,a in enumerate('xyz')},'per_pose_translation_m':norm.cpu().tolist(),'per_pose_rotation_deg':rot.cpu().tolist()}

def from_readout(model,y):
 R=rotation_from_columns(y);p=y[...,:3]*model.normalizer.scale+model.normalizer.center;last=y.new_tensor([0,0,0,1]).expand(y.shape[:-1]+(1,4));return torch.cat((torch.cat((R,p[...,None]),-1),last),-2)

@torch.no_grad()
def fit_train_calibrators(model,data,device):
 poses=torch.cat([torch.cat((x['poses'],x['pair_T'][x['type']>0,1])) for x in data['train'].values()]).to(device=device,dtype=torch.float32);z=model(poses).double();target=model.normalizer.target(poses).double();design=torch.cat((z,torch.ones(len(z),1,device=device,dtype=torch.float64)),1);reg=torch.eye(17,device=device,dtype=torch.float64)*config()['sampling']['ridge_lambda'];reg[-1,-1]=0;W=torch.linalg.solve(design.T@design+reg,design.T@target);physical=physical_embedding(model.normalizer,poses).double();u,s,vh=torch.linalg.svd(physical.T@z);S=(u@vh).T
 return {'ridge_W':W.cpu(),'action_basis_S':S.cpu(),'training_rows':len(poses),'fit_split':'train only, observed poses plus labelled synthetic targets','ridge_shape':[17,9],'ridge_lambda':config()['sampling']['ridge_lambda'],'action_fit_singular_values':s.cpu().tolist()}

def action_basis(model,g,z,S):
 v=(z@S).reshape(z.shape[:-1]+(4,4));h=model.normalizer.left(g);out=(h.unsqueeze(-3)@v.unsqueeze(-1)).squeeze(-1).flatten(-2);return out@S.T

@torch.no_grad()
def selection_loss(model,val,device):
 scores=[]
 for scene,x in val.items():
  # Predeclared val set: all observed endpoints and synthetic targets, same weighting each method.
  T=torch.cat((x['poses'],x['pair_T'][x['type']>0,1])).to(device=device,dtype=torch.float32);y=model.decode(model(T));target=model.normalizer.target(T);score=(y[:,:3]-target[:,:3]).square().mean()+(y[:,3:]-target[:,3:]).square().mean();scores.append(float(score))
 return float(np.mean(scores)),dict(zip(val.keys(),scores))

@torch.no_grad()
def evaluate_scene(model,x,cal,device):
 T=x['poses'].to(device=device,dtype=torch.float32);z=model(T);pred=model.reconstruct_pose(z);rec=pose_metrics(pred,T);W=cal['ridge_W'].to(device=device,dtype=torch.float32);S=cal['action_basis_S'].to(device=device,dtype=torch.float32);design=torch.cat((z,torch.ones(len(z),1,device=device)),1);ridge=pose_metrics(from_readout(model,design@W),T);Z=z-z.mean(0);eig=torch.linalg.eigvalsh(Z.T@Z/max(1,len(z)-1)).clamp_min(0);prob=eig/eig.sum().clamp_min(1e-20);rank=torch.exp(-(prob*prob.clamp_min(1e-20).log()).sum());phys=physical_embedding(model.normalizer,T);D=torch.cdist(z,z);Dp=torch.cdist(phys,phys);tr=torch.triu_indices(len(T),len(T),1,device=device);corr=float(np.corrcoef(ranks(D[tr[0],tr[1]].cpu().numpy()),ranks(Dp[tr[0],tr[1]].cpu().numpy()))[0,1]);D.fill_diagonal_(float('inf'));Dp.fill_diagonal_(float('inf'));nn=float((D.argmin(-1)[:,None]==Dp.topk(5,largest=False).indices).any(-1).float().mean())
 report={'scene':x['scene'],'split':x['split'],'real_pose_count':len(T),'decoder':rec,'train_only_ridge_readout':ridge,'latent_total_variance':float(eig.sum()),'latent_effective_rank':float(rank),'latent_covariance_eigenvalues':eig.cpu().tolist(),'latent_mean_norm':float(z.norm(dim=-1).mean()),'physical_distance_spearman':corr,'nearest_in_physical_top5_fraction':nn,'scale_and_type':[]}
 TT=x['pair_T'];acc={'raw_num':[],'cal_num':[],'energy':[],'physical_energy':[],'t':[],'r':[]}
 for batch in TT.split(4096):
  a=batch[:,0].to(device=device,dtype=torch.float32);b=batch[:,1].to(device=device,dtype=torch.float32);za=model(a);zb=model(b);g=relative_left(a,b);raw=model.action(g,za);calpred=action_basis(model,g,za,S);pa=physical_embedding(model.normalizer,a);pb=physical_embedding(model.normalizer,b)
  for key,value in [('raw_num',(raw-zb).square().sum(-1)),('cal_num',(calpred-zb).square().sum(-1)),('energy',(za-zb).square().sum(-1)),('physical_energy',(pa-pb).square().sum(-1)),('t',(model.reconstruct_pose(zb)[:,:3,3]-b[:,:3,3]).square().sum(-1)),('r',(rotation_geodesic(model.reconstruct_pose(zb)[:,:3,:3],b[:,:3,:3])*180/math.pi).square())]:acc[key].append(value.cpu())
 acc={k:torch.cat(v) for k,v in acc.items()};types=['real','synthetic_translation','synthetic_rotation','synthetic_coupled']
 for typ in range(4):
  for scale in range(3):
   mask=(x['type']==typ)&(x['scale']==scale);n=int(mask.sum());row={'source':types[typ],'scale':['small','medium','large'][scale],'count':n}
   if n:
    v={k:float(vv[mask].mean()) for k,vv in acc.items()};row.update({'raw_motion_RMSE_per_coordinate':math.sqrt(v['raw_num']/16),'calibrated_motion_RMSE_per_coordinate':math.sqrt(v['cal_num']/16),'raw_relative_motion_error':math.sqrt(v['raw_num']/max(v['energy'],1e-12)),'calibrated_relative_motion_error':math.sqrt(v['cal_num']/max(v['energy'],1e-12)),'calibrated_physical_normalized_motion_error':math.sqrt(v['cal_num']/max(v['physical_energy'],1e-12)),'endpoint_decoder_translation_rmse_m':math.sqrt(v['t']),'endpoint_decoder_rotation_rmse_deg':math.sqrt(v['r']),'latent_motion_energy':v['energy'],'physical_motion_energy':v['physical_energy']})
   report['scale_and_type'].append(row)
 triples=x['triples']
 if len(triples):
  i,j,k=triples.T;a=T[i];b=T[j];c=T[k];za=model(a);zc=model(c);g1=relative_left(a,b);g2=relative_left(b,c);g3=relative_left(a,c);seq=model.action(g2,model.action(g1,za));direct=model.action(g3,za);seqcal=action_basis(model,g2,action_basis(model,g1,za,S),S)
  report['composition']={'triplets':len(triples),'structure_max_abs':float((seq-direct).abs().max()),'encoded_target_two_step_RMSE':float((seq-zc).square().mean().sqrt()),'calibrated_encoded_target_two_step_RMSE':float((seqcal-zc).square().mean().sqrt()),'note':'group law fixed analytically; encoded-target residual is learned compatibility'}
 if model.kind=='A':report['analytic_inverse']='R and t recovered exactly from homogeneous physical embedding; decoder/ridge are common readout diagnostics, not A information-loss claims'
 # Record observed per-view failure IDs independently of selection.
 bad=np.argsort(rec['per_pose_translation_m'])[-5:][::-1];report['worst_observed_pose_readout']=[{'frame_id':x['frame_ids'][int(i)],'trajectory_id':x['trajectory_ids'][int(i)],'translation_error_m':rec['per_pose_translation_m'][int(i)],'rotation_error_deg':rec['per_pose_rotation_deg'][int(i)]} for i in bad]
 return report


def gradient_audit(model,x,device):
 cpu=copy.deepcopy(model).cpu().double();samples=x['poses'][torch.linspace(0,len(x['poses'])-1,8).long()];rows=[];gpu=[]
 for i,T in enumerate(samples.double()):
  zero=torch.zeros(6,dtype=torch.float64);J=torch.autograd.functional.jacobian(lambda v:cpu(update_pose(T,v)),zero);eps=1e-6;eye=torch.eye(6,dtype=torch.float64);fd=torch.stack([(cpu(update_pose(T,eye[j]*eps))-cpu(update_pose(T,-eye[j]*eps)))/(2*eps) for j in range(6)],-1);sv=torch.linalg.svdvals(J);scaled=J*torch.tensor([.05]*3+[math.radians(5)]*3);ssv=torch.linalg.svdvals(scaled);rows.append({'frame_id':x['frame_ids'][int(torch.linspace(0,len(x['poses'])-1,8).long()[i])],'rank':int((sv>1e-7).sum()),'singular_values':sv.tolist(),'scaled_singular_values':ssv.tolist(),'column_l2_sensitivity':J.norm(dim=0).tolist(),'scaled_column_sensitivity':scaled.norm(dim=0).tolist(),'FD_max_abs':float((J-fd).abs().max())})
  if i<3:
   TG=T.to(device=device,dtype=torch.float32);jg=torch.autograd.functional.jacobian(lambda v:model(update_pose(TG,v)),torch.zeros(6,device=device));gpu.append({'finite':bool(torch.isfinite(jg).all()),'rank':int((torch.linalg.svdvals(jg)>1e-7).sum()),'column_norm':jg.norm(dim=0).cpu().tolist()})
 near=[]
 for angle in [math.pi-1e-5,math.pi+1e-5]:
  xi=torch.tensor([.1,-.1,.2,angle,0,0],dtype=torch.float64,requires_grad=True);passed=torch.autograd.gradcheck(lambda v:cpu(se3_exp(v)),(xi,),atol=1e-5,rtol=1e-3);near.append({'angle':angle,'gradcheck':passed})
 per_scale=[]
 for typ in range(4):
  for scale in range(3):
   ids=torch.where((x['type']==typ)&(x['scale']==scale))[0]
   if not len(ids):continue
   T=x['pair_T'][ids[len(ids)//2],1].to(device=device,dtype=torch.float32);j=torch.autograd.functional.jacobian(lambda v:model(update_pose(T,v)),torch.zeros(6,device=device));per_scale.append({'type':typ,'scale':scale,'finite':bool(torch.isfinite(j).all()),'rank':int((torch.linalg.svdvals(j)>1e-7).sum()),'column_norm':j.norm(dim=0).cpu().tolist()})
 return {'CPU_float64_FD':rows,'CUDA_float32':gpu,'near_pi':near,'per_scale':per_scale,'median_local_rank':float(np.median([v['rank'] for v in rows])),'passed':all(v['rank']==6 and v['FD_max_abs']<1e-6 for v in rows) and all(v['finite'] and v['rank']==6 for v in gpu) and all(v['gradcheck'] for v in near) and all(v['finite'] and v['rank']==6 for v in per_scale)}
