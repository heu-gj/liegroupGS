"""CPU-only frozen Pair rotation audit. No model forward, sampler call or optimizer."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,json,hashlib,math
from pathlib import Path
ROOT=Path('/shares2/zhangqun/LiePoseGS');OUT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'6dof'))
import numpy as np,pandas as pd,torch
from src.cameras.se3 import inverse,so3_log
torch.set_num_threads(2)
IM=ROOT/'6dof/outputs/se3_deeplie_equivariance_improve_v1'
PRE=ROOT/'6dof/outputs/se3_deeplie_pretrain_v1'
OLD=ROOT/'6dof/outputs/MS_SE3_DeepLie/step4C4A_time_diagnostic_v1'
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def thash(t):return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()
def write(p,x):
 with (OUT/p).open('x') as f:json.dump(x,f,indent=2,allow_nan=False)
def save(p,df):
 assert not (OUT/p).exists();df.to_csv(OUT/p,index=False)
AXES=['X','Y','Z','Composite','Undefined_zero']
LABELS=['0-5','5-15','15-30','30-60','60-90','90-120','120-180']
TYPES=['real','synthetic_translation','synthetic_rotation','synthetic_coupled']
assert (OUT/'audit/protected_before.json').exists()
config={'scope':'CPU read-only statistics; no model inference, no optimizer, no generated pairs','relative_rotation':'O=inv(T_i)@T_j; phi=project.so3_log(O[:3,:3]); phi expressed in i-camera local coordinates','axis_rule':'normalized phi; |component|>=0.8 => X/Y/Z, else Composite','zero_angle_tolerance_deg':1e-4,'zero_policy':'axis undefined, separate from Composite; nonzero percentages use explicit denominator','near_pi_deg':179.,'near_pi_policy':'conservative [179,180] flag; unsigned direction retained, signed label marked ambiguous, no physical sign conclusion','angle_bin_edges':[0,5,15,30,60,90,120,180],'angle_bin_closure':'[left,right), last includes180','dtype':'frozen float32 TRAIN original pool promoted to float64 before SO3 Log; original float64 VAL frozen pairs; no projection or convention change','reference_isotropic_unsigned_axis_probabilities':{'X':.2,'Y':.2,'Z':.2,'Composite':.4},'trajectory_attribution':'source/anchor trajectory once per Pair; real target separately recorded, synthetic target has no fabricated trajectory','stages':['1-100','101-200','201-300','301-400'],'stage1_evidence':'recovered stored sequence + executed code + step100 Adam, not an independent per-step log','stages2to4_evidence':'4C4A pair IDs + step logs + checkpoint sampler corroboration','no_test':'load only frozen_data.pt containing train and val; do not open transforms files or test labels/images; protection hashes opaque historical files only','no_resampling':True}
write('audit/protocol.json',config);write('audit/protocol_lock.json',{'sha256':sha(OUT/'audit/protocol.json'),'frozen_before_statistics':True})
oldcfg=read(OLD/'training_config.json');sources=oldcfg['source_hashes']
for p,h in sources.items():assert sha(p)==h,p
assert sha(OLD/'scripts/run.py')==oldcfg['script_sha256']
data=torch.load(PRE/'frozen_data.pt',weights_only=True,map_location='cpu');assert 'test' not in data and data['training_only']
pool=torch.load(IM/'data/original_pool.pt',weights_only=True,map_location='cpu');sched=torch.load(IM/'data/schedule_seed401.pt',weights_only=True,map_location='cpu')['original']
assert torch.equal(pool['pairs'],torch.cat([x['pair_T'] for x in data['train'].values()]).float())
assert thash(sched)==next(r for r in read(IM/'motion_sampling_audit.json')['schedules'] if r['seed']==401)['original_sha256']
pairlog=read(OLD/'audit/pair_sequence.json')['records'];logs=pd.read_csv(OLD/'training_log.csv');assert logs.global_step.tolist()==list(range(101,401))
assert [r['global_step'] for r in pairlog]==list(range(101,401))
for r in pairlog:
 ids=sched[r['global_step']-1];assert ids.tolist()==r['global_pair_ids'];assert thash(pool['pairs'][ids])==r['pair_tensor_sha256']
 assert int(logs.loc[logs.global_step==r['global_step'],'source_schedule_row'].iloc[0])==r['row_zero_based']==r['global_step']-1
cpinfo=[]
for r in read(OLD/'checkpoint_manifest.json')['checkpoints']:
 assert sha(r['path'])==r['sha256'];ck=torch.load(r['path'],weights_only=True,map_location='cpu');assert ck['step']==r['step']
 assert all(int(x['step'])==r['step'] for x in ck['optimizer']['state'].values())
 if r['step']>100:
  assert torch.equal(ck['sampler_state']['original_schedule'],sched)
  assert ck['sampler_state']['next_row_zero_based']==r['step']
 cpinfo.append({'step':r['step'],'path':r['path'],'sha256':r['sha256'],'Adam_state_step_verified':True,'sampler_sequence_verified':r['step']>100})
 del ck
write('audit/source_verification.json',{'passed':True,'sources':sources,'checkpoints':cpinfo,'pair_ID_records_verified':300,'pair_exposures_verified':28800,'first100_exposures_reconstructed':9600,'first100_independent_per_step_trace_available':False,'not_counted':'Old smoke steps101-200 and fork verification steps101/102 are excluded from the current400-step lineage','test_not_loaded':True,'frozen_split_counts':{s:{split:len(data[split][s]['poses']) for split in ['train','val']} for s in data['train']},'history_split_metadata_source':'4C4A training_config.json (210/45/45); no test-bearing transforms opened'})
source_paths=[ROOT/'6dof/scripts/se3_deeplie_equivariance_improve_v1'/x for x in ['common.py','sampling.py','preflight.py','eval_core.py']]+[ROOT/'6dof/src/cameras/se3.py',ROOT/'6dof/src/se3_deeplie_pretrain_v1/data.py',ROOT/'6dof/configs/se3_deeplie_equivariance_improve_v1/protocol.json',OLD/'training_config.json',OLD/'audit/pair_sequence.json',OLD/'training_log.csv',OLD/'scripts/run.py',PRE/'frozen_data.pt']
write('audit/code_data_manifest.json',{str(p):sha(p) for p in source_paths})
frames=[];off=0
for split in ['train','val']:
 for scene,x in data[split].items():
  assert len(x['poses'])==(210 if split=='train' else 45)
  TT=x['pair_T'];n=len(TT);nreal=x['observed_pair_count'];pair=pool['pairs'][off:off+n].double() if split=='train' else TT.double()
  O=inverse(pair[:,0])@pair[:,1];phi=so3_log(O[:,:3,:3]);theta=phi.norm(dim=-1);deg=theta*180/math.pi;axis=phi/theta[:,None].clamp_min(1e-20)
  assert torch.isfinite(phi).all() and float(deg.max())<=180+1e-8
  zero=deg<config['zero_angle_tolerance_deg'];near=deg>=config['near_pi_deg'];directions=np.full(n,'Composite',dtype=object)
  for k,a in enumerate('XYZ'):directions[(axis[:,k].abs()>=.8).numpy()]=a
  directions[zero.numpy()]='Undefined_zero';sign=[]
  for i,d in enumerate(directions):
   sign.append('undefined' if zero[i] else 'ambiguous_near_pi' if near[i] else ('positive' if phi[i,'XYZ'.index(d)]>0 else 'negative') if d in 'XYZ' else ''.join('+' if v>=0 else '-' for v in phi[i].tolist()))
  ids=x['pairs'].numpy();anchor=np.r_[ids[:,0],x['synthetic_anchor_index'].numpy()];target=np.r_[ids[:,1],np.full(n-nreal,-1)]
  src=[x['trajectory_ids'][k] for k in anchor];dest=[x['trajectory_ids'][k] if k>=0 else '' for k in target]
  typ=x['type'].numpy();relation=np.array(['same_trajectory' if a==b else 'cross_trajectory' for a,b in zip(src,dest)],dtype=object);relation[typ>0]='synthetic_from_train_anchor' if split=='train' else 'synthetic_from_val_anchor'
  f=pd.DataFrame({'scene':scene,'split':split,'pair_id':np.arange(n),'global_train_pair_id':np.arange(off,off+n) if split=='train' else -1,'type':typ,'source':np.array(TYPES)[typ],'original_scale':x['scale'].numpy(),'source_frame_id':[x['frame_ids'][k] for k in anchor],'target_frame_id':[x['frame_ids'][k] if k>=0 else -1 for k in target],'source_trajectory':src,'target_trajectory':dest,'trajectory_relation':relation,'angle_deg':deg.numpy(),'direction':directions,'signed_direction':sign,'near_pi':near.numpy(),'zero':zero.numpy(),**{f'phi_{a}_rad':phi[:,k].numpy() for k,a in enumerate('xyz')},**{f'axis_{a}':np.where(zero.numpy(),np.nan,axis[:,k].numpy()) for k,a in enumerate('xyz')}})
  f['angle_bin']=pd.cut(f.angle_deg,bins=[0,5,15,30,60,90,120,180.000001],labels=LABELS,right=False).astype(str);assert not (f.angle_bin=='nan').any()
  frames.append(f)
  if split=='train':off+=n
allpairs=pd.concat(frames,ignore_index=True);save('raw/frozen_pair_rotation_records.csv',allpairs)
train=allpairs[allpairs.split=='train'].set_index('global_train_pair_id',drop=False);exposures=[]
for a,b in [(1,100),(101,200),(201,300),(301,400)]:
 ids=sched[a-1:b].flatten().numpy();f=train.loc[ids].copy().reset_index(drop=True);f['global_step']=np.repeat(np.arange(a,b+1),96);f['batch_position']=np.tile(np.arange(96),b-a+1);f['stage']=f'{a}-{b}';f['evidence']='reconstructed_stored_sequence' if a==1 else 'recorded_ID_log_checkpoint_verified';exposures.append(f)
exp=pd.concat(exposures,ignore_index=True);save('raw/training_exposure_pair_records.csv',exp)
def subgroups(f):
 yield 'all',f
 yield 'real',f[f.type==0]
 yield 'real_same_trajectory',f[(f.type==0)&(f.trajectory_relation=='same_trajectory')]
 yield 'real_cross_trajectory',f[(f.type==0)&(f.trajectory_relation=='cross_trajectory')]
 for t in range(1,4):yield TYPES[t],f[f.type==t]
populations=[]
for (split,scene),f in allpairs.groupby(['split','scene']):populations.append(({'population':'candidate_pool' if split=='train' else 'frozen_validation_pairs','scene':scene,'split':split,'stage':'not_applicable','evidence':'frozen_data'},f))
for (scene,stage),f in exp.groupby(['scene','stage']):populations.append(({'population':'training_exposure','scene':scene,'split':'train','stage':stage,'evidence':str(f.evidence.iloc[0])},f))
for scene in ['office_0','office_1']:
 f=exp[(exp.scene==scene)&(exp.global_step>=101)];populations.append(({'population':'training_exposure','scene':scene,'split':'train','stage':'101-400','evidence':'recorded_ID_log_checkpoint_verified'},f))
direc=[];mags=[];traj=[];expsum=[];signrows=[];moments=[]
for meta,f in populations:
 for source,g in subgroups(f):
  n=len(g);nr=int((~g.zero).sum());base={**meta,'source':source,'N_all':n,'N_nonzero':nr}
  for d in AXES:
   q=g[g.direction==d];cnt=len(q);direc.append({**base,'direction':d,'count':cnt,'fraction_all':cnt/n if n else None,'fraction_nonzero':cnt/nr if nr and d!='Undefined_zero' else None,'positive':int((q.signed_direction=='positive').sum()),'negative':int((q.signed_direction=='negative').sum()),'near_pi_ambiguous_sign':int(q.near_pi.sum())})
  for (d,s),q in g.groupby(['direction','signed_direction']):signrows.append({**base,'direction':d,'sign_or_octant':s,'count':len(q)})
  for bn in LABELS:
   q=g[g.angle_bin==bn];counts=q.direction.value_counts();mags.append({**base,'angle_bin_deg':bn,'count':len(q),'fraction_all':len(q)/n if n else None,'dominant_direction':counts.index[0] if len(q) else 'none','source_trajectories':';'.join(sorted(q.source_trajectory.unique())),**{a+'_count':int((q.direction==a).sum()) for a in AXES}})
  for tid,q in g.groupby('source_trajectory'):
   counts=q.direction.value_counts();traj.append({**base,'source_trajectory':tid,'pair_count':len(q),'fraction_source_pair_exposures':len(q)/n,'unique_pairs':int(q.pair_id.nunique()),'nonzero_rotations':int((~q.zero).sum()),'dominant_rotation_direction':counts.drop('Undefined_zero',errors='ignore').idxmax() if len(counts.drop('Undefined_zero',errors='ignore')) else 'none','mean_angle_deg':float(q.angle_deg.mean()),'ge60deg_count':int((q.angle_deg>=60).sum()),**{a+'_count':int((q.direction==a).sum()) for a in AXES}})
  counts=g.source_trajectory.value_counts();cv=float(counts.std(ddof=0)/counts.mean()) if n else None
  expsum.append({**base,'unique_pairs':int(g.pair_id.nunique()),'source_trajectory_count':len(counts),'top1_source_trajectory_fraction':float(counts.iloc[0]/n) if n else None,'top3_source_trajectory_fraction':float(counts.iloc[:3].sum()/n) if n else None,'source_trajectory_count_CV':cv,'source_trajectory_max_min_ratio':float(counts.max()/counts.min()) if n else None,'angle_mean_deg':float(g.angle_deg.mean()) if n else None,'angle_max_deg':float(g.angle_deg.max()) if n else None,'ge60deg_count':int((g.angle_deg>=60).sum()),'ge90deg_count':int((g.angle_deg>=90).sum()),'Composite_ge60deg_count':int(((g.direction=='Composite')&(g.angle_deg>=60)).sum()),'nonY_ge60deg_count':int((g.direction.isin(['X','Z','Composite'])&(g.angle_deg>=60)).sum()),**{a+'_count':int((g.direction==a).sum()) for a in AXES}})
  z=g[~g.zero]
  if len(z):
   ax=z[['axis_x','axis_y','axis_z']].to_numpy();Q=ax.T@ax/len(ax);ev=np.linalg.eigvalsh(Q);moments.append({**base,'axis_second_moment_xx':float(Q[0,0]),'axis_second_moment_yy':float(Q[1,1]),'axis_second_moment_zz':float(Q[2,2]),'axis_second_moment_eigen_min':float(ev[0]),'axis_second_moment_eigen_max':float(ev[-1]),'largest_over_smallest':float(ev[-1]/max(ev[0],1e-20))})
save('rotation_direction_statistics.csv',pd.DataFrame(direc));save('rotation_magnitude_statistics.csv',pd.DataFrame(mags));save('trajectory_rotation_statistics.csv',pd.DataFrame(traj));save('training_exposure_by_stage.csv',pd.DataFrame(expsum));save('raw/signed_axis_statistics.csv',pd.DataFrame(signrows));save('raw/axis_second_moments.csv',pd.DataFrame(moments))
# Comparison without new validation Pair generation, all/real/synthetic remain separate.
dd=pd.DataFrame(direc);mm=pd.DataFrame(mags);comparison=[]
for scene in ['office_0','office_1']:
 for source in sorted(dd.source.unique()):
  for kind,df,col in [('direction',dd,'direction'),('magnitude',mm,'angle_bin_deg')]:
   for label in (AXES if kind=='direction' else LABELS):
    a=df[(df.scene==scene)&(df.source==source)&(df[col]==label)]
    tr=a[(a.population=='candidate_pool')].iloc[0];va=a[a.population=='frozen_validation_pairs'].iloc[0];ex=a[(a.population=='training_exposure')&(a.stage=='101-400')].iloc[0]
    comparison.append({'scene':scene,'source':source,'kind':kind,'category':label,'train_pool_count':int(tr['count']),'train_pool_fraction':tr.fraction_all,'val_frozen_count':int(va['count']),'val_frozen_fraction':va.fraction_all,'train_recorded_exposure_count':int(ex['count']),'train_recorded_exposure_fraction':ex.fraction_all,'exposure_minus_val_fraction':ex.fraction_all-va.fraction_all})
save('train_validation_comparison.csv',pd.DataFrame(comparison))
# Compact summary for subsequent report; values are directly from the exhaustive tables.
ss=pd.DataFrame(expsum);out=[]
for scene in ['office_0','office_1']:
 for population,stage in [('candidate_pool','not_applicable'),('frozen_validation_pairs','not_applicable'),('training_exposure','101-400')]:
  for source in ['all','real','real_same_trajectory','real_cross_trajectory','synthetic_rotation','synthetic_coupled']:
   r=ss[(ss.scene==scene)&(ss.population==population)&(ss.stage==stage)&(ss.source==source)].iloc[0].to_dict();out.append(r)
write('audit/compact_statistics.json',out)
write('audit/numerical_completion.json',{'passed':True,'CPU_only':True,'CUDA_initialized':torch.cuda.is_initialized(),'no_training':True,'candidate_train_pairs':int((allpairs.split=='train').sum()),'frozen_validation_pairs':int((allpairs.split=='val').sum()),'logged_pair_exposures':28800,'reconstructed_first100_exposures':9600,'no_recomputed_sampler':True,'source_train_val_trajectories':{s:{sp:sorted(set(data[sp][s]['trajectory_ids'])) for sp in ['train','val']} for s in data['train']}})
print(json.dumps(out,indent=2))
