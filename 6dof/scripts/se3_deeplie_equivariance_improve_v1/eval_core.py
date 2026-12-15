from common import *

def pose_stats(m,T,S):
 z=E(m,T,S);pred=m.reconstruct_pose(z);te=(pred[:,:3,3]-T[:,:3,3]).norm(dim=-1);re=rotation_geodesic(pred[:,:3,:3],T[:,:3,:3])*180/math.pi;zc=z-z.mean(0);eig=torch.linalg.eigvalsh(zc.T@zc/max(1,len(z)-1)).clamp_min(0);p=eig/eig.sum().clamp_min(1e-20)
 return {'translation_RMSE_m':float(te.square().mean().sqrt()),'rotation_RMSE_deg':float(re.square().mean().sqrt()),'translation_MAE_m':float(te.mean()),'rotation_MAE_deg':float(re.mean()),'code_total_variance':float(eig.sum()),'code_effective_rank':float(torch.exp(-(p*p.clamp_min(1e-20).log()).sum())),'per_pose_translation_m':te.tolist(),'per_pose_rotation_deg':re.tolist()}

def gradient_rank(m,T,S):
 scale=T.new_tensor(SCALES);rows=[]
 for t in T:
  J=torch.autograd.functional.jacobian(lambda u:E(m,t@se3_exp(u*scale),S),torch.zeros(6,dtype=T.dtype,device=T.device));sv=torch.linalg.svdvals(J);rows.append({'rank':int((sv>sv.max()*1e-7).sum()),'condition':float(sv.max()/sv.min().clamp_min(1e-20)),'sv':sv.tolist(),'axis_norms':J.norm(dim=0).tolist()})
 return rows

def quick_validation(m,data):
 m.eval();S=m.gauge().detach();rec=[];eq=[];rows={}
 with torch.no_grad():
  for scene,x in data['val'].items():
   dev=next(m.parameters()).device;T=torch.cat((x['poses'],x['pair_T'][x['type']>0,1])).to(device=dev,dtype=torch.float32);y=m.decode(E(m,T,S));target=m.normalizer.target(T);rec.append(float((y[:,:3]-target[:,:3]).square().mean()+(y[:,3:]-target[:,3:]).square().mean()));pair=x['pair_T'].to(device=dev,dtype=torch.float32);a,b=pair[:,0],pair[:,1];za,zb=E(m,a,S),E(m,b,S);r=zb-action(m,b@inverse(a),za,S);pa,pb=physical_embedding(m.normalizer,a),physical_embedding(m.normalizer,b);eq.append(float(r.square().sum()/((pb-pa).square().sum().clamp_min(1e-12))));pose=pose_stats(m,x['poses'].to(device=dev,dtype=torch.float32),S);rows[scene]={'selection_rec':rec[-1],'equivariance_physical_normalized_RMSE':math.sqrt(eq[-1]),**{k:v for k,v in pose.items() if not k.startswith('per_pose')}}
 m.train();return float(np.mean(rec)),float(np.mean(np.sqrt(eq))),rows

def probes():
 data=cpu_data();cfg=protocol();rng=np.random.default_rng(44302);groups=['small','large_translation','large_rotation','coupled','near_pi','noncommuting2','noncommuting3'];sets={}
 # Train-derived magnitudes, anchors from corresponding split only. No newtrain sampling usesval.
 tedges=cfg['balanced_t_edges_m'];r0=cfg['balanced_r_edges_deg']
 for split in ['train','val']:
  for si,(scene,x) in enumerate(data[split].items()):
   T=exact(x['poses']);n=32;idx=np.linspace(0,len(T)-1,n).astype(int);base=T[idx];ref=exact(data['train'][scene]['poses']);threshold=cfg['balanced_rotation_coverage_thresholds'][scene]
   for gi,name in enumerate(groups):
    F=[];steps=2 if name=='noncommuting2' else 3 if name=='noncommuting3' else 1
    for step in range(steps):
     trange=tedges[:2] if name in ['small','large_rotation','near_pi'] else tedges[2:4];rrange=[179.,179.999] if name=='near_pi' else [r0[0],r0[1]] if name in ['small','large_translation'] else [90,170] if name=='large_rotation' else [r0[2],120];d=rng.uniform(*trange,n);r=rng.uniform(*rrange,n);ta=rng.normal(size=(n,3));ta/=np.linalg.norm(ta,axis=1,keepdims=True);ra=rng.normal(size=(n,3));ra/=np.linalg.norm(ra,axis=1,keepdims=True)
     if steps>1:ra=np.roll(np.eye(3)[np.arange(n)%3],step,axis=1)
     xi=torch.tensor(np.c_[ta*d[:,None],ra*r[:,None]*math.pi/180],dtype=torch.float64);h=se3_exp(xi);xi[:,:3]*=torch.tensor(d)[:,None]/h[:,:3,3].norm(dim=-1,keepdim=True).clamp_min(1e-15);F.append(se3_exp(xi))
    H=torch.eye(4,dtype=torch.float64).expand(n,4,4).clone()
    for h in F:H=H@h
    target=base@H;lo=data['train'][scene]['poses'][:,:3,3].min(0).values;hi=data['train'][scene]['poses'][:,:3,3].max(0).values;pos=((target[:,:3,3]>=lo)&(target[:,:3,3]<=hi)).all(-1);cs=(target[:,:3,:3].reshape(n,9)@ref[:,:3,:3].reshape(-1,9).T-1)/2;nearest=torch.acos(cs.clamp(-1,1)).min(-1).values*180/math.pi;oodrot=nearest>threshold
    sets[f'{split}/{scene}/{name}']={'Ti':base,'Tj':target,'O':H,'factors':torch.stack(F,1),'rotation_OOD':oodrot,'position_OOD':~pos,'OOD':oodrot|~pos,'source_split':split,'scene':scene,'group':name,'pose_scope':'syntheticgeometryonly; OODallowedtrainbounded, evalpositionOOD separately flagged'}
 torch.save({'sets':sets},OUT/'data/evaluation_probes.pt');write(OUT/'audit/evaluation_probe_lock.json',{'sha256':sha(OUT/'data/evaluation_probes.pt'),'train_sampling_config_already_frozen':sha(CFG/'protocol.json'),'no_test':True,'seed':44302,'val_anchors_used_only_aftertrain_samplerfreeze_forheldoutdiagnosis':True,'sets':{k:{'n':len(v['Ti']),'ID':int((~v['OOD']).sum()),'rotation_OOD':int(v['rotation_OOD'].sum()),'position_OOD':int(v['position_OOD'].sum())} for k,v in sets.items()}})
 return sets
