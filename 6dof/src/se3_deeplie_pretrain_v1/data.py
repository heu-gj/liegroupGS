"""Frozen multi-scene multiscale geometric data; split provenance is explicit."""
import json,math,itertools,hashlib
import numpy as np,torch
from src.cameras.se3 import inverse,se3_exp,se3_log,rotation_geodesic
from .common import *
SCENES=['office_0','office_1'];TYPES=['real','synthetic_translation','synthetic_rotation','synthetic_coupled']

def geom(Ti,Tj):
 h=inverse(Ti)@Tj;xi=se3_log(h);d=h[:,:3,3].norm(dim=-1);r=rotation_geodesic(Ti[:,:3,:3],Tj[:,:3,:3])*180/math.pi
 return {'d':d,'r':r,'xi':xi,'right':h}
def score(d,r,bounds):return ((d/bounds['d_median_m'])**2+(r/bounds['r_median_deg'])**2).sqrt()
def bins(d,r,bounds):return torch.bucketize(score(d,r,bounds),torch.tensor(bounds['score_tertiles'],dtype=d.dtype,device=d.device))
def pair_ids(n):return torch.tensor([(i,j) for i in range(n) for j in range(n) if i!=j],dtype=torch.long)
def split_data(meta,split):
 fs=[f for f in meta['frames'] if f['split']==split];return fs,torch.tensor([f['T_c2w'] for f in fs],dtype=torch.float64)
def summarize(Ti,Tj,bounds=None):
 g=geom(Ti,Tj);xi=g['xi'];phi=xi[:,3:];rho=xi[:,:3];ax=phi/phi.norm(dim=-1,keepdim=True).clamp_min(1e-12);report={'pairs':len(Ti),'translation_distance_m':stats(g['d'].numpy()),'rotation_geodesic_deg':stats(g['r'].numpy()),'right_local_rho_components_m':{a:stats(rho[:,i].numpy()) for i,a in enumerate('xyz')},'world_displacement_components_m':{a:stats((Tj[:,i,3]-Ti[:,i,3]).numpy()) for i,a in enumerate('xyz')},'rotation_axis_mean':ax.mean(0).tolist(),'rotation_axis_second_moments':(ax.T@ax/len(ax)).tolist(),'rotation_axis_octant_counts':np.bincount(((ax[:,0]>=0).int()+2*(ax[:,1]>=0).int()+4*(ax[:,2]>=0).int()).numpy(),minlength=8).tolist(),'Vphi_translation_vs_rho_difference_m':stats((g['right'][:,:3,3]-rho).norm(dim=-1).numpy()),'rho_phi_cross_sine':stats((torch.linalg.cross(rho,phi,dim=-1).norm(dim=-1)/(rho.norm(dim=-1)*phi.norm(dim=-1)).clamp_min(1e-12)).numpy())}
 if bounds is not None:
  bi=bins(g['d'],g['r'],bounds);report['scale_counts']={name:int((bi==i).sum()) for i,name in enumerate(['small','medium','large'])}
 return report

def synthetic(poses,real_g,bounds,seed,n=128):
 rng=np.random.default_rng(seed);allT=[];types=[];scales=[];anchors=[]
 for scale in range(3):
  for typ in range(1,4):
   found=0;attempts=0
   while found<n:
    attempts+=1
    if attempts>100000:raise RuntimeError('Real train magnitude support insufficient for requested synthetic bin')
    rid=int(rng.integers(len(real_g['d'])));d=float(real_g['d'][rid]) if typ!=2 else 0.;r=float(real_g['r'][rid]) if typ!=1 else 0.
    if int(bins(torch.tensor([d],dtype=torch.float64),torch.tensor([r],dtype=torch.float64),bounds)[0])!=scale:continue
    axis=rng.normal(size=(2,3));axis/=np.linalg.norm(axis,axis=1,keepdims=True);xi=torch.tensor(np.r_[axis[0]*d,axis[1]*math.radians(r)],dtype=torch.float64);h=se3_exp(xi)
    if d>0:xi[:3]*=d/h[:3,3].norm().clamp_min(1e-12);h=se3_exp(xi)
    anchor=int(rng.integers(len(poses)));allT.append(torch.stack((poses[anchor],poses[anchor]@h)));types.append(typ);scales.append(scale);anchors.append(anchor);found+=1
 return {'T':torch.stack(allT),'type':torch.tensor(types),'scale':torch.tensor(scales),'anchor_index':torch.tensor(anchors),'is_image_pose_sample':False,'provenance':'SE3 mathematical perturbation; no RGB, clearance, or navigability claim'}

def build_split(scene,split,meta,bounds,real_g,seed,n_synthetic):
 fs,T=split_data(meta,split);pairs=pair_ids(len(T));gg=geom(T[pairs[:,0]],T[pairs[:,1]]);same=torch.tensor([fs[i]['trajectory_id']==fs[j]['trajectory_id'] for i,j in pairs.tolist()]);syn=synthetic(T,real_g,bounds,seed,n_synthetic);TT=torch.cat((torch.stack((T[pairs[:,0]],T[pairs[:,1]]),1),syn['T']));typ=torch.cat((torch.zeros(len(pairs),dtype=torch.long),syn['type']));scale=torch.cat((bins(gg['d'],gg['r'],bounds),syn['scale']));triples=[]
 for tid in sorted({f['trajectory_id'] for f in fs}):
  ids=[i for i,f in enumerate(fs) if f['trajectory_id']==tid]
  triples += [(i,j,k) for i,j,k in zip(ids[:-2],ids[1:-1],ids[2:])]
 return {'scene':scene,'split':split,'poses':T,'frame_ids':[f['frame_id'] for f in fs],'trajectory_ids':[f['trajectory_id'] for f in fs],'pairs':pairs,'same_trajectory_mask':same,'pair_T':TT,'type':typ,'scale':scale,'synthetic_anchor_index':syn['anchor_index'],'observed_pair_count':len(pairs),'triples':torch.tensor(triples,dtype=torch.long),'synthetic_provenance':syn['provenance']}

def pose_key(T):return hashlib.sha256(np.round(np.asarray(T),8).tobytes()).hexdigest()
def integrity(scene,meta):
 result={};keys={};rows={}
 for split in ['train','val','test']:
  fs=[f for f in meta['frames'] if f['split']==split];rows[split]=fs;keys[split]=[pose_key(f['T_c2w']) for f in fs];result[split]={'frames':len(fs),'trajectories':len({f['trajectory_id'] for f in fs}),'frame_ids_unique':len({f['frame_id'] for f in fs})==len(fs),'exact_duplicate_poses_within_split':len(fs)-len(set(keys[split])),'pose_pair_endpoint_digest':hashlib.sha256(''.join(sorted(a+'>'+b for a in keys[split] for b in keys[split] if a!=b)).encode()).hexdigest()}
 comparisons=[]
 for sa,sb in itertools.combinations(['train','val','test'],2):
  aa=torch.tensor([f['T_c2w'] for f in rows[sa]],dtype=torch.float64);bb=torch.tensor([f['T_c2w'] for f in rows[sb]],dtype=torch.float64);dist=torch.cdist(aa[:,:3,3],bb[:,:3,3]);ang=rotation_geodesic(aa[:,None,:3,:3],bb[None,:,:3,:3])*180/math.pi
  comparisons.append({'splits':[sa,sb],'shared_frame_ids':len({f['frame_id'] for f in rows[sa]}&{f['frame_id'] for f in rows[sb]}),'shared_trajectory_ids':len({f['trajectory_id'] for f in rows[sa]}&{f['trajectory_id'] for f in rows[sb]}),'shared_RGB_hashes':len({f['rgb_sha256'] for f in rows[sa]}&{f['rgb_sha256'] for f in rows[sb]}),'exact_duplicate_poses':len(set(keys[sa])&set(keys[sb])),'near_duplicate_pose_pairs_5cm_5deg':int(((dist<.05)&(ang<5)).sum()),'exact_directed_pair_overlap':len(set(keys[sa])&set(keys[sb]))*(len(set(keys[sa])&set(keys[sb]))-1)})
 result['cross_split']=comparisons;result['passed']=all(x['shared_frame_ids']==x['shared_trajectory_ids']==x['shared_RGB_hashes']==x['exact_duplicate_poses']==x['exact_directed_pair_overlap']==0 for x in comparisons);result['scope']='test numeric poses inspected only for explicitly requested pretraining integrity, not distribution selection, normalization, augmentation, or model diagnosis';assert result['passed'];return result

def prepare():
 cfg=config();OUT.mkdir(exist_ok=True);metas={s:json.loads((ROOT/p/'transforms.json').read_text()) for s,p in cfg['scene_datasets'].items()};train={};same_g={};all_d=[];all_r=[];audit={};distribution={}
 for scene,meta in metas.items():
  audit[scene]=integrity(scene,meta);fs,T=split_data(meta,'train');p=pair_ids(len(T));same=torch.tensor([fs[i]['trajectory_id']==fs[j]['trajectory_id'] for i,j in p.tolist()]);g=geom(T[p[same,0]],T[p[same,1]]);same_g[scene]=g;all_d.append(g['d']);all_r.append(g['r']);train[scene]=T
 d=torch.cat(all_d);r=torch.cat(all_r);bounds={'d_median_m':float(d.median()),'r_median_deg':float(r.median())};q=score(d,r,bounds);bounds['score_tertiles']=torch.quantile(q,torch.tensor([1/3,2/3],dtype=torch.float64)).tolist();bounds['support_source']='real same-TRAIN-trajectory pairs only, both scenes pooled';normalT=torch.cat(list(train.values()));center=normalT[:,:3,3].mean(0);scale=(normalT[:,:3,3]-center).square().sum(-1).mean().sqrt();store={'train':{},'val':{},'bounds':bounds,'normalization':{'center':center,'scale':scale},'training_only':True};manifest={'phase':'6DOF-2B','protocol_config_sha256':sha(ROOT/'configs/se3_deeplie_pretrain_v1/protocol.json'),'boundaries':bounds,'normalization':{'center_m':center.tolist(),'isotropic_scale_m':float(scale)},'split_integrity':audit,'sources':{},'test_distribution_or_synthetic_test_not_created':True,'sampling_categories':{},'heldout_scope':'same-scenes unseen trajectories; both scenes trained, no unseen-scene claim'}
 for si,(scene,meta) in enumerate(metas.items()):
  path=ROOT/cfg['scene_datasets'][scene]/'transforms.json';manifest['sources'][scene]={'path':str(path.relative_to(ROOT)),'sha256':sha(path)};distribution[scene]={}
  for split in ['train','val']:
   x=build_split(scene,split,meta,bounds,same_g[scene],cfg['sampling']['seed']+si*100+(0 if split=='train' else 10),cfg['sampling']['synthetic_per_scene_per_type_per_scale'] if split=='train' else 32);store[split][scene]=x
   if split=='train':
    p=x['pairs'];same=x['same_trajectory_mask'];distribution[scene]={'real_same_trajectory':summarize(x['poses'][p[same,0]],x['poses'][p[same,1]],bounds),'real_all_train_pairs':summarize(x['poses'][p[:,0]],x['poses'][p[:,1]],bounds),'synthetic':{TYPES[t]:summarize(x['pair_T'][x['type']==t,0],x['pair_T'][x['type']==t,1],bounds) for t in [1,2,3]}}
   manifest.setdefault('split_lists',{}).setdefault(scene,{})[split]={'frame_ids':x['frame_ids'],'trajectory_ids':sorted(set(x['trajectory_ids'])),'observed_pair_sha256':td(x['pairs']),'all_pair_endpoints_sha256':td(x['pair_T']),'pair_count':len(x['pair_T']),'synthetic_anchors_only_from_this_split':True}
   if split=='train':
    for b in range(3):
     for t in range(4):
      key=f'{scene}/scale{b}/{TYPES[t]}';count=int(((x['scale']==b)&(x['type']==t)).sum());assert count>0;manifest['sampling_categories'][key]={'count':count,'batch_samples':4}
 torch.save(store,OUT/'frozen_data.pt');manifest['frozen_data_sha256']=sha(OUT/'frozen_data.pt');manifest['test_pair_overlap_integrity']='exact pair endpoints cannot overlap because integrity checks assert no exact cross-split pose or image/trajectory identity; repeated relative motions without shared endpoints are allowed';write_json(OUT/'motion_distribution.json',{'train_only':True,'boundaries':bounds,'scenes':distribution,'synthetic_is_not_RGB_data':True,'statistical_vs_algebraic_coupling':'rho differs from physical translation through V(phi); isotropic synthetic axes complement the narrower observed trajectory axes; real and synthetic never conflated'});write_json(OUT/'data_sampling_manifest.json',manifest)
 protocol_audit={'status':'data_and_protocol_frozen_before_training','config':cfg,'data_manifest_sha256':sha(OUT/'data_sampling_manifest.json'),'review_2A':{'budget_increased_from':600,'budget_to':5000,'reason':'2A losses still decreasing at 600 and neural readout errors high; fixed 5000 without test-tuned extension','retain_architecture_lr_and_losses':True,'2A_best_claim':'C-vs-B positive smoke signal, not superiority to physical A'},'fairness':{'B_C_same_capacity':True,'B_C_same_initialization':True,'A_exception':'analytic zero-encoder baseline, identical decoder architecture and budget; no claim of same total parameters','extra_C_supervision':'SE3 equivariance only; no extra samples/labels/steps','all_hyperparameter_search_trials':0},'leakage':audit,'scope':'no RGB, no Gaussian, no test-driven choices','heldout_synthetic':'val probes are labelled geometric diagnostics anchored only in val, never included in train; final test probes deferred until selection lock'};write_json(OUT/'protocol_audit.json',protocol_audit)
 write_json(OUT/'protocol_freeze.json',{'config_sha256':sha(ROOT/'configs/se3_deeplie_pretrain_v1/protocol.json'),'data_manifest_sha256':sha(OUT/'data_sampling_manifest.json'),'data_sha256':sha(OUT/'frozen_data.pt'),'motion_distribution_sha256':sha(OUT/'motion_distribution.json'),'test_used_for_training_or_tuning':False});print('DATA_FROZEN',bounds,manifest['sampling_categories'],flush=True)
