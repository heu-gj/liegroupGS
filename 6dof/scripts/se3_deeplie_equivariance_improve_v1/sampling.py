from common import *
from src.se3_deeplie_pretrain_v1.data import geom

def original_schedule(data,seed,steps=5000):
 pools=[];off=0
 for scene,x in data['train'].items():
  for scale in range(3):
   for typ in range(4):pools.append(torch.where((x['scale']==scale)&(x['type']==typ))[0].numpy()+off)
  off+=len(x['pair_T'])
 rng=np.random.default_rng(seed+260211);return np.stack([np.concatenate([rng.choice(p,4,replace=True) for p in pools])[rng.permutation(96)] for _ in range(steps)])

def rand_axes(rng,n,axis):
 a=rng.normal(size=(n,3));a/=np.linalg.norm(a,axis=1,keepdims=True)
 if axis<3:
  a*=.2;a[:,axis]=rng.choice([-1,1],n);a/=np.linalg.norm(a,axis=1,keepdims=True)
 else:
  a=np.sign(a)*rng.uniform(.8,1.2,size=(n,3));a/=np.linalg.norm(a,axis=1,keepdims=True)
 return a

def nearest_angle(R,reference):
 cs=(R.reshape(-1,9)@reference.reshape(-1,9).T-1)/2
 return torch.acos(cs.clamp(-1,1)).min(-1).values*180/math.pi

def main():
 torch.set_num_threads(2);data=cpu_data();cfg=read(CFG/'protocol_draft.json');assert cfg['balanced_rotation_domain'].startswith('pending')
 cfg['balanced_rotation_domain']='Full legalSO3 explicitly authorized byuser; rotationalOOD from train-only leave-one-trajectory-out nearestrotation P95; position constrainedTRAINAABB'
 cfg['range_clarification']='User explicitly allows ID+OOD geometric pose training, separate statistics; noRGB reconstruction orval/test driven sampler.'
 cfg['synthetic_ID_OOD_design']={'translation':'IDonly, targetrotationunchanged','rotation':'12ID+12OOD perbatch','coupled':'12ID+12OOD perbatch','allbatch':'24realID+24translationID+12rotationID+12coupledID+12rotationOOD+12coupledOOD =75%ID/25%OOD'}
 dd=[];rr=[]
 for x in data['train'].values():
  p=x['pairs'][x['same_trajectory_mask']];g=geom(x['poses'][p[:,0]],x['poses'][p[:,1]]);dd.append(g['d']);rr.append(g['r'])
 td=torch.cat(dd);tr=torch.cat(rr);dq=torch.quantile(td,torch.tensor([0,1/3,2/3,.99],dtype=torch.float64)).tolist();rq=torch.quantile(tr,torch.tensor([0,1/3,2/3],dtype=torch.float64)).tolist();dlims=[max(.001,dq[0]),dq[1],dq[2],dq[3]];rlims=[max(.05,rq[0]),rq[1],rq[2],90,179.9];cfg['balanced_t_edges_m']=dlims;cfg['balanced_r_edges_deg']=rlims;cfg['balanced_rotation_coverage_thresholds']={}
 rng=np.random.default_rng(cfg['balanced_seed']);allpairs=[];buckets=[];types=[];scenes=[];src=[];domains=[];manifest=[];offset=0;threshold_audits={}
 # Only original real pairs retained in balanced pool; exactsynthetic pairs have independent fullprovenance.
 for si,(scene,x) in enumerate(data['train'].items()):
  pp=x['pair_T'][:x['observed_pair_count']];allpairs.append(pp);types.extend([0]*len(pp));scenes.extend([si]*len(pp));buckets.extend([-1]*len(pp));src.extend([-1]*len(pp));domains.extend([False]*len(pp));offset+=len(pp)
 for si,(scene,x) in enumerate(data['train'].items()):
  T=x['poses'];refs=exact(T);rot=refs[:,:3,:3];cs=(rot.reshape(-1,9)@rot.reshape(-1,9).T-1)/2;angs=torch.acos(cs.clamp(-1,1))*180/math.pi;same=torch.tensor([[a==b for b in x['trajectory_ids']] for a in x['trajectory_ids']]);angs[same]=float('inf');train_loto=angs.min(-1).values;rmax=float(torch.quantile(train_loto,.95));threshold_audits[scene]={'rule':'P95 nearest rotation to OTHER training trajectory, evaluated across all originalTRAIN poses','threshold_deg':rmax,'train_LOTO_nearest_angles_deg':train_loto.tolist(),'no_val_test':True};cfg['balanced_rotation_coverage_thresholds'][scene]=rmax;lo=T[:,:3,3].min(0).values;hi=T[:,:3,3].max(0).values
  for typ in [1,2,3]:
   for tb in (range(3) if typ!=2 else [-1]):
    for rb in (range(4) if typ!=1 else [-1]):
     for ax in range(4):
      N=1280;ai=rng.integers(len(T),size=N);anchor=refs[torch.tensor(ai)];d=np.zeros(N) if typ==2 else rng.uniform(dlims[tb],dlims[tb+1],N);r=np.zeros(N) if typ==1 else rng.uniform(rlims[rb],rlims[rb+1],N);ta=rand_axes(rng,N,ax if typ==1 else int(rng.integers(4)));ra=rand_axes(rng,N,ax)
      # Independent translation direction for coupled pairs; sameaxisbucket refersrotationalaxis.
      if typ==3:
       ta=np.concatenate([rand_axes(rng,N//4,k) for k in range(4)]);rng.shuffle(ta)
      xi=torch.tensor(np.c_[ta*d[:,None],ra*r[:,None]*math.pi/180],dtype=torch.float64);H=se3_exp(xi);xi[:,:3]*=torch.tensor(d)[:,None]/H[:,:3,3].norm(dim=-1,keepdim=True).clamp_min(1e-15);H=se3_exp(xi);target=anchor@H;position_ok=((target[:,:3,3]>=lo-1e-8)&(target[:,:3,3]<=hi+1e-8)).all(-1);nr=nearest_angle(target[:,:3,:3],rot);rotation_ok=nr<=rmax;idsID=torch.where(position_ok&rotation_ok)[0][:32];idsOOD=torch.where(position_ok&~rotation_ok)[0][:32];ids=torch.cat((idsID,idsOOD));bid=len(manifest);accepted=len(ids)
      manifest.append({'bucket_id':bid,'scene':scene,'type':typ,'t_bin':tb,'r_bin':rb,'axis_bucket':['x','y','z','composite'][ax],'attempted':N,'position_in':int(position_ok.sum()),'rotation_in':int(rotation_ok.sum()),'both_in':int((position_ok&rotation_ok).sum()),'accepted':accepted,'position_OOD_excluded':int((~position_ok).sum()),'ID_accepted':len(idsID),'rotation_OOD_accepted':len(idsOOD),'OOD_rotation_allowed':True,'training_index_start':offset,'training_index_end':offset+accepted,'ID_index_end':offset+len(idsID),'empty_reason':None if accepted else 'TRAIN position domain cannot support candidate bucket','nearest_training_rotation_max_allowed_deg':rmax})
      if accepted:
       pairs=torch.stack((anchor[ids],target[ids]),1);allpairs.append(pairs);types.extend([typ]*accepted);scenes.extend([si]*accepted);buckets.extend([bid]*accepted);src.extend(ai[ids.numpy()].tolist());domains.extend([False]*len(idsID)+[True]*len(idsOOD));offset+=accepted
      # Explicit allowed rotationalOOD, separate IDs inpool; positionalOOD neverincluded.
      if bid%20==0:print('BALANCED_BUCKETS',bid,'lastaccepted',accepted,flush=True)
 pair=torch.cat(allpairs);ty=torch.tensor(types);sceneids=torch.tensor(scenes);bucket=torch.tensor(buckets);anchor=torch.tensor(src);assert len(pair)==len(ty)==offset
 torch.save({'pairs':pair.float(),'types':ty,'scenes':sceneids,'bucket_ids':bucket,'anchor_index':anchor,'OOD_in_train':torch.tensor(domains),'bucket_manifest':manifest,'scene_order':list(data['train'])},OUT/'data/balanced_pool.pt')
 original=torch.cat([x['pair_T'] for x in data['train'].values()]).float();originaltypes=torch.cat([x['type'] for x in data['train'].values()]);torch.save({'pairs':original,'types':originaltypes},OUT/'data/original_pool.pt')
 schedules=[]
 for seed in cfg['seeds']:
  orig=original_schedule(data,seed,cfg['steps']);rng=np.random.default_rng(seed+cfg['balanced_seed']);bal=[];scene0real=torch.where((ty==0)&(sceneids==0))[0].numpy();scene1real=torch.where((ty==0)&(sceneids==1))[0].numpy();valid={}
  for si in range(2):
   for typ in [1,2,3]:
    for domain in ([False] if typ==1 else [False,True]):
     valid[si,typ,domain]=[np.arange(row['ID_index_end'] if domain else row['training_index_start'],row['training_index_end'] if domain else row['ID_index_end']) for row in manifest if row['scene']==list(data['train'])[si] and row['type']==typ and (row['rotation_OOD_accepted'] if domain else row['ID_accepted'])]
     assert valid[si,typ,domain],f'No effective samples {si}/{typ}/{domain}'
  # Cyclic equalbucketexposure, fresh random sample within buckets; shifts perseed fixed.
  curs={k:int(rng.integers(len(v))) for k,v in valid.items()}
  for step in range(cfg['steps']):
   ids=[rng.choice(scene0real,12),rng.choice(scene1real,12)]
   for key,pools in valid.items():
    take=[]
    for n in range(12 if key[1]==1 else 6):
     pi=curs[key]%len(pools);curs[key]+=1;take.append(rng.choice(pools[pi]))
    ids.append(np.array(take))
   a=np.concatenate(ids);bal.append(a[rng.permutation(96)])
  bal=np.stack(bal);torch.save({'original':torch.tensor(orig),'balanced':torch.tensor(bal)},OUT/f'data/schedule_seed{seed}.pt');counts=np.bincount(bal.ravel(),minlength=len(pair));schedules.append({'seed':seed,'original_sha256':hashlib.sha256(orig.tobytes()).hexdigest(),'balanced_sha256':hashlib.sha256(bal.tobytes()).hexdigest(),'original_exposures':orig.size,'balanced_exposures':bal.size,'balanced_unique_pairs':int((counts>0).sum()),'balanced_ID_exposures':int(counts[~torch.tensor(domains).numpy()].sum()),'balanced_OOD_exposures':int(counts[torch.tensor(domains).numpy()].sum()),'per_bucket_exposure':{str(b['bucket_id']):int(counts[b['training_index_start']:b['training_index_end']].sum()) for b in manifest}})
 write(CFG/'protocol.json',cfg);write(OUT/'motion_sampling_audit.json',{'status':'sampling_frozen_before_preflight','rotation_domain':cfg['balanced_rotation_domain'],'bucket_manifest':manifest,'schedules':schedules,'original_protocol_preserved':'C0/C2 exactoriginalsampler; originalsyntheticmayexceedempirical domain, retainedforbaselinefidelity andreported separately','balanced_original_real_fraction':.25,'all_balanced_generated_positions_in_trainAABB':True,'rotational_OOD_allowed_by_user':True,'OOD_rule_and_thresholds':threshold_audits,'balanced_empty_buckets':sum(x['accepted']==0 for x in manifest),'position_OOD_excluded_rotation_OOD_labelled_geometric_notRGB':True,'different_training_data_is_only_sampling_factor':True,'no_val_or_test_sampling_design':True,'pool_hashes':{'balanced':sha(OUT/'data/balanced_pool.pt'),'original':sha(OUT/'data/original_pool.pt')},'config_sha256':sha(CFG/'protocol.json')});print('SAMPLING_FROZEN',len(pair),'accepted',sum(x['accepted'] for x in manifest),'empty',sum(x['accepted']==0 for x in manifest),flush=True)
if __name__=='__main__':main()
