"""Observed pose pairs only. Split filtering precedes pose tensor construction."""
import itertools,json,math
import torch,numpy as np
from src.cameras.se3 import inverse,se3_log,rotation_geodesic
from .utils import ROOT,OUT,write_json,protocol,stats,sha,tensor_digest

def split_poses(meta,split):
 fs=[f for f in meta['frames'] if f['split']==split]
 poses=torch.tensor([f['T_c2w'] for f in fs],dtype=torch.float64)
 return fs,poses

def pair_indices(fs,same_trajectory=False):
 return torch.tensor([(i,j) for i in range(len(fs)) for j in range(len(fs)) if i!=j and (not same_trajectory or fs[i]['trajectory_id']==fs[j]['trajectory_id'])],dtype=torch.long)

def pair_geometry(poses,pairs):
 a=poses[pairs[:,0]];b=poses[pairs[:,1]];right=inverse(a)@b;left=b@inverse(a);xi=se3_log(right);d=(b[:,:3,3]-a[:,:3,3]).norm(dim=-1);angle=rotation_geodesic(a[:,:3,:3],b[:,:3,:3])*180/math.pi
 return {'right':right,'left':left,'xi':xi,'translation':d,'rotation_deg':angle}

def summarize(poses,pairs):
 g=pair_geometry(poses,pairs);x=g['xi'];rho=x[:,:3];phi=x[:,3:];d=g['translation'];angle=g['rotation_deg'];rho_n=rho.norm(dim=-1);phi_n=phi.norm(dim=-1);cross=torch.linalg.cross(rho,phi,dim=-1).norm(dim=-1)/(rho_n*phi_n).clamp_min(1e-12);diff=(rho-g['right'][:,:3,3]).norm(dim=-1)
 edges_d=[0,.05,.1,.2,.3,.5,1,2,100];edges_r=[0,2,5,10,15,25,45,90,180.001];hist=np.histogram2d(d.numpy(),angle.numpy(),bins=[edges_d,edges_r])[0].astype(int)
 same={}
 for label,mask in [('tiny',(d<=.1)&(angle<=5)),('local',(d<=.3)&(angle<=25)),('medium',(d>.3)&(d<=1)&(angle<=60)),('large',(d>1)|(angle>60))]:same[label]=int(mask.sum())
 corr=np.corrcoef(d.numpy(),angle.numpy())[0,1] if len(d)>1 else 0.
 return {'pair_count':len(pairs),'translation_m':stats(d.numpy()),'rotation_geodesic_deg':stats(angle.numpy()),'rho_component_m':{a:stats(rho[:,i].numpy()) for i,a in enumerate('xyz')},'phi_component_rad':{a:stats(phi[:,i].numpy()) for i,a in enumerate('xyz')},'physical_translation_vs_log_rho_difference_m':stats(diff.numpy()),'nonparallel_rho_phi_sine':stats(cross.numpy()),'displacement_rotation_magnitude_correlation':float(corr),'motion_bins':same,'joint_histogram':{'translation_edges_m':edges_d,'rotation_edges_deg':edges_r,'counts':hist.tolist()},'interpretation':'nonzero rho vs physical translation difference is V(phi) coupling; statistical correlation alone is not mathematical coupling'}

def prepare():
 cfg=protocol();meta_path=ROOT/cfg['dataset_dir']/'transforms.json';meta=json.loads(meta_path.read_text());trainfs,train=split_poses(meta,'train');valfs,val=split_poses(meta,'val');assert len(train)==210 and len(val)==45
 assert not ({f['trajectory_id'] for f in trainfs}&{f['trajectory_id'] for f in valfs})
 report={'source_manifest_sha256':sha(meta_path),'train_frame_count':len(train),'validation_diagnostic_frame_count':len(val),'test_pose_tensors_constructed':False,'augmentation_used':False,'training_pair_rule':'all directed observed train-train same-trajectory pairs with world displacement <=0.3m AND rotation geodesic <=25deg','normalization_rule':'train camera-center mean and one isotropic spatial RMS scale, no validation statistics, no per-axis rescaling'}
 store={};all_train=pair_indices(trainfs);same_train=pair_indices(trainfs,True);g=pair_geometry(train,same_train);local=same_train[(g['translation']<=.3)&(g['rotation_deg']<=25)];assert len(local)>0
 center=train[:,:3,3].mean(0);scale=(train[:,:3,3]-center).square().sum(-1).mean().sqrt().clamp_min(.1)
 for split,fs,poses in [('train',trainfs,train),('val',valfs,val)]:
  all_pairs=pair_indices(fs);same=pair_indices(fs,True);geo=pair_geometry(poses,all_pairs);same_mask=torch.tensor([fs[i]['trajectory_id']==fs[j]['trajectory_id'] for i,j in all_pairs.tolist()]);local_mask=(geo['translation']<=.3)&(geo['rotation_deg']<=25);medium=(geo['translation']<=1)&(geo['rotation_deg']<=60)&~local_mask;far=~(local_mask|medium)
  triple=[]
  localset=set(map(tuple,all_pairs[local_mask&same_mask].tolist()))
  for tid in sorted({f['trajectory_id'] for f in fs}):
   ids=[i for i,f in enumerate(fs) if f['trajectory_id']==tid]
   for i,j,k in itertools.permutations(ids,3):
    if (i,j) in localset and (j,k) in localset:triple.append((i,j,k))
  report[split]={'all_observed_pairs':summarize(poses,all_pairs),'same_trajectory_pairs':summarize(poses,same),'trajectories':len({f['trajectory_id'] for f in fs}),'triplets_two_local_legs':len(triple),'local_pair_count':int((local_mask&same_mask).sum()),'local_pairs_per_frame':[int(((all_pairs[local_mask&same_mask][:,0])==i).sum()) for i in range(len(poses))],'tangent_covariance_eigenvalues':torch.linalg.eigvalsh(torch.cov((geo['xi'][local_mask&same_mask]/torch.tensor([.05]*3+[math.radians(5)]*3)).T)).tolist()}
  store[split]={'poses':poses,'frame_ids':[f['frame_id'] for f in fs],'trajectory_ids':[f['trajectory_id'] for f in fs],'pairs':all_pairs,'same_trajectory_mask':same_mask,'local_mask':local_mask,'medium_mask':medium,'far_mask':far,'triplets':torch.tensor(triple,dtype=torch.long).reshape(-1,3)}
 trainpair=local;store['train_pairs']=trainpair;store['normalization']={'center':center,'scale':scale};store['training_pair_sha256']=tensor_digest(trainpair);store['source_manifest_sha256']=sha(meta_path)
 report['train_local_selected']=summarize(train,local);report['train_local_selected']['pair_sha256']=tensor_digest(local);report['normalization']={'center_m':center.tolist(),'isotropic_scale_m':float(scale)}
 report['sample_support_assessment']={'sufficient_for_smoke':True,'sufficient_for_formal_training_claim':False,'reason':'210 observed poses on 14 correlated short trajectories are not 210 independent volumes of SE3; local pairs overlap heavily and roll/pitch/vertical excitation is limited. Motion tangent covariance and per-frame counts quantify the support. No synthetic frames or test trajectories are added.','proposed_train_only_expansion_not_executed':['Sample geodesic interpolations between neighbors on training trajectories; label as pose-only interpolation, not rendered verified views.','Jitter train anchors with bounded right-local Exp(rho,phi), using bounds frozen from training scale; pose-only algebra supervision may extend outside visible/collision-free space, do not claim valid images.','If rendering is later authorized, restrict new paths and perturbations to training-trajectory corridors and require navmesh, height, clearance, overlap audits; exclude heldout trajectories/targets and predeclare spatial margins.','Add controlled synthetic algebra pairs/triples including pure axes, mixed noncommuting rotations, near-pi cases as separate mathematical augmentation, not evidence of new scene coverage.']}
 torch.save(store,OUT/'motion_data.pt');write_json(OUT/'se3_motion_distribution.json',report);print('MOTION_DATA',len(local),'train local pairs,',len(store['val']['pairs']),'val diagnostic pairs',flush=True)
if __name__=='__main__':prepare()
