"""One interface for physical, ordinary neural, and Lie-regularized encodings."""
import math,copy
import torch,numpy as np
from src.cameras.se3 import inverse,rotation_geodesic,update_pose
from .representation import relative_left,physical_embedding
from .utils import stats

def ranks(a):
 a=np.asarray(a);u,inv,c=np.unique(a,return_inverse=True,return_counts=True);r=np.cumsum(c)-.5*(c+1);return r[inv]

@torch.no_grad()
def evaluate(model,split,device):
 poses=split['poses'].to(device=device,dtype=torch.float32);pairs=split['pairs'].to(device);zi=model(poses);centered=zi-zi.mean(0);eig=torch.linalg.eigvalsh(centered.T@centered/max(1,len(poses)-1)).clamp_min(0);total=eig.sum();prob=eig/eig.sum().clamp_min(1e-20);effective_rank=torch.exp(-(prob*prob.clamp_min(1e-20).log()).sum());decode=model.reconstruct_pose(zi);te=(decode[:,:3,3]-poses[:,:3,3]).norm(dim=-1);re=rotation_geodesic(decode[:,:3,:3],poses[:,:3,:3])*180/math.pi
 report={'frames':len(poses),'latent_total_centered_variance':float(total),'latent_mean_coordinate_variance':float(total/16),'latent_covariance_eigenvalues':eig.cpu().tolist(),'latent_effective_covariance_rank':float(effective_rank),'latent_distance_median':float(torch.pdist(zi).median()),'latent_norm_mean':float(zi.norm(dim=-1).mean()),'readout_translation_rmse_m':float(te.square().mean().sqrt()),'readout_translation_mae_m':float(te.mean()),'readout_rotation_geodesic_rmse_deg':float(re.square().mean().sqrt()),'readout_rotation_geodesic_mae_deg':float(re.mean()),'readout_supervision':'same learned-head architecture, trained only with TRAIN pose labels; not an RGB pose estimator'}
 physical=physical_embedding(model.normalizer,poses);D=torch.cdist(zi,zi);Dp=torch.cdist(physical,physical);tri=torch.triu_indices(len(poses),len(poses),offset=1,device=device);rz=ranks(D[tri[0],tri[1]].cpu().numpy());rp=ranks(Dp[tri[0],tri[1]].cpu().numpy());report['physical_distance_spearman']=float(np.corrcoef(rz,rp)[0,1]);D.fill_diagonal_(float('inf'));Dp.fill_diagonal_(float('inf'));nearest=D.argmin(-1);physical_top5=Dp.topk(min(5,len(poses)-1),largest=False).indices;report['latent_NN_in_physical_top5_fraction']=float((nearest[:,None]==physical_top5).any(-1).float().mean())
 motion={}
 for label,mask in [('all',torch.ones(len(pairs),dtype=torch.bool)),('local_same_trajectory',split['local_mask']&split['same_trajectory_mask']),('local_cross_trajectory',split['local_mask']&~split['same_trajectory_mask']),('medium',split['medium_mask']),('far',split['far_mask'])]:
  ps=pairs[mask.to(device)]
  if not len(ps):motion[label]={'count':0};continue
  ai,aj=ps[:,0],ps[:,1];g=relative_left(poses[ai],poses[aj]);pred=model.action(g,zi[ai]);error=(pred-zi[aj]).square().sum(-1);energy=(zi[aj]-zi[ai]).square().sum(-1);ref=(physical[aj]-physical[ai]).square().sum(-1)
  motion[label]={'count':len(ps),'equivariance_RMSE_per_coordinate':float((error.mean()/16).sqrt()),'relative_motion_error_RMS':float((error.mean()/energy.mean().clamp_min(1e-12)).sqrt()),'physical_normalized_motion_error_RMS':float((error.mean()/ref.mean().clamp_min(1e-12)).sqrt()),'latent_vs_physical_squared_distance_ratio_mean':float((energy/ref.clamp_min(1e-12)).mean()),'translation_m':stats((poses[aj,:3,3]-poses[ai,:3,3]).norm(dim=-1).cpu().numpy()),'rotation_deg':stats((rotation_geodesic(poses[ai,:3,:3],poses[aj,:3,:3])*180/math.pi).cpu().numpy())}
 report['motion_by_distance']=motion;triples=split['triplets'];triples=triples[torch.linspace(0,max(0,len(triples)-1),min(256,len(triples))).long()].to(device)
 if len(triples):
  a,b,c=triples.T;g1=relative_left(poses[a],poses[b]);g2=relative_left(poses[b],poses[c]);g3=relative_left(poses[a],poses[c]);pred=model.action(g2,model.action(g1,zi[a]));direct=model.action(g3,zi[a]);report['composition']={'triplet_count':len(triples),'two_step_encoded_target_RMSE_per_coordinate':float((pred-zi[c]).square().mean().sqrt()),'one_step_encoded_target_RMSE_per_coordinate':float((direct-zi[c]).square().mean().sqrt()),'action_composition_max_abs':float((pred-direct).abs().max()),'note':'action composition is guaranteed structurally even for B; encoded target error measures E compatibility, not learning the group law from scratch'}
 if model.kind=='A':report['analytic_pose_recovery_error']='exact direct normalized homogeneous matrix; neural readout metrics above intentionally do not use analytic inverse'
 return report


def gradient_metrics(model,poses,device):
 sample=poses[torch.linspace(0,len(poses)-1,min(12,len(poses))).long()];cpu=copy.deepcopy(model).cpu().double();rows=[];gpu_rows=[]
 for i,base in enumerate(sample.double()):
  zero=torch.zeros(6,dtype=torch.float64,requires_grad=True);J=torch.autograd.functional.jacobian(lambda xi:cpu(update_pose(base,xi)),zero);eps=1e-6;eye=torch.eye(6,dtype=torch.float64);fd=torch.stack([(cpu(update_pose(base,eye[j]*eps))-cpu(update_pose(base,-eye[j]*eps)))/(2*eps) for j in range(6)],-1);sv=torch.linalg.svdvals(J);ssv=torch.linalg.svdvals(J*zero.new_tensor([.05]*3+[math.radians(5)]*3));rows.append({'sample':i,'rank_at1e7':int((sv>1e-7).sum()),'singular_values':sv.detach().tolist(),'scaled_singular_values':ssv.detach().tolist(),'column_l2_norms':J.norm(dim=0).detach().tolist(),'max_abs_FD_error':float((J-fd).abs().max())})
  if i<4:
   b=base.float().to(device);z=torch.zeros(6,device=device,requires_grad=True);JG=torch.autograd.functional.jacobian(lambda xi:model(update_pose(b,xi)),z);gpu_rows.append({'sample':i,'all_finite':bool(torch.isfinite(JG).all()),'column_l2_norms':JG.norm(dim=0).detach().cpu().tolist(),'rank_at1e7':int((torch.linalg.svdvals(JG)>1e-7).sum())})
 return {'CPU_float64_FD':rows,'CUDA_float32_autograd':gpu_rows,'median_rank':float(np.median([r['rank_at1e7'] for r in rows])),'passed':all(r['rank_at1e7']==6 and r['max_abs_FD_error']<1e-6 for r in rows) and all(r['all_finite'] and r['rank_at1e7']==6 for r in gpu_rows)}
