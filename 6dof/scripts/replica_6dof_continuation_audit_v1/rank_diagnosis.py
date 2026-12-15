from common import *

def main():
 torch.set_num_threads(2);data=torch.load(PRE/'frozen_data.pt',weights_only=True,map_location='cpu');cfg=read(SIX/'configs/se3_deeplie_equivariance_improve_v1/protocol.json');cp=IM/'smoke/C0/trial0/resume_step100.pt';expected=next(e['sha256'] for e in read(IM/'checkpoint_manifest.json')['entries'] if e.get('step')==100);assert sha(cp)==expected;model,ck=load_model(cp);assert ck['step']==100 and ck['group']=='C0';initial,_=load_model(IM/'data/initial_seed401.pt');final,_=load_model(PRE/'seed101/C/best.pt')
 models={'C0_seed401_step100':model,'fresh_seed401':initial,'historical_C_seed101_best5000_reference_not_temporal_control':final};result={};jacrows=[];spectrarows=[];collisions=[];responses=[];projrows=[];raw={};fdrows=[]
 for scene in ['office_0','office_1']:
  result[scene]={}
  for split in ['train','val']:
   x=data[split][scene];T=x['poses'].double();n=len(T);ids=x['frame_ids'];traj=x['trajectory_ids'];result[scene][split]={}
   for label,m in models.items():
    S=m.gauge().detach();z=enc(m,T,S);cov=spec(z);Z=z-z.mean(0);eig,V=torch.linalg.eigh(cov['covariance']);v1=V[:,-1];score=Z@v1
    total_pop=(Z.T@Z/n);within=torch.zeros_like(total_pop);between=torch.zeros_like(total_pop)
    for tid in sorted(set(traj)):
     ix=torch.tensor([i for i,t in enumerate(traj) if t==tid]);zz=z[ix];center=zz.mean(0);within+=(zz-center).T@(zz-center)/n;shift=(center-z.mean(0)).reshape(-1,1);between+=len(ix)/n*(shift@shift.T)
    assert float((within+between-total_pop).abs().max())<1e-12
    # Correlation PCA only diagnostic; never replace covariance gate or alter features.
    sd=Z.square().mean(0).sqrt().clamp_min(1e-12);corrspec=spec(Z/sd)
    block={'covariance':cov,'correlation_matrix_effective_rank_diagnostic_only':corrspec['effective_rank'],'gate':{'threshold_effrank':2,'passes':cov['effective_rank']>=2,'threshold_unchanged':True},'within_trajectory_fraction':float(torch.trace(within)/torch.trace(total_pop).clamp_min(1e-30)),'between_trajectory_fraction':float(torch.trace(between)/torch.trace(total_pop).clamp_min(1e-30)),'within_covariance':within,'between_covariance':between,'leading_PC_correlations_trainval_descriptive':{},'learned_latent_axis_subvectors':'No x/y/z/roll/pitch/yaw latent blocks are defined in existingMLP. Use axis-controlled perturbation responsecovariances below, never inventsemanticdimensionpartitions.'}
    feats=m.normalizer.features(T)
    for j in range(12):
     a=feats[:,j];b=score;ca=a-a.mean();cb=b-b.mean();den=ca.norm()*cb.norm();co=float((ca*cb).sum()/den) if den>1e-15 else None;block['leading_PC_correlations_trainval_descriptive'][f'inputfeature{j}']=co
    if label=='C0_seed401_step100':
     allJ=[]
     for i,t in enumerate(T):
      J=jac(m,t,S);ss=torch.linalg.svdvals(J);rank=int((ss>ss.max()*1e-7).sum());allJ.append(J);jacrows.append({'scene':scene,'split':split,'frame_id':ids[i],'trajectory_id':traj[i],'model':label,'rank':rank,'min_sv_scaled':float(ss[-1]),'max_sv_scaled':float(ss[0]),'condition_scaled':float(ss[0]/ss[-1]),**{f'axis_{a}_scaled_norm':float(J[:,j].norm()) for j,a in enumerate(['rho_x','rho_y','rho_z','phi_x','phi_y','phi_z'])}})
      if i in np.linspace(0,n-1,8).astype(int):
       for eps in [1e-3,1e-4,1e-5,1e-6]:
        fd=torch.stack([(enc(m,t@se3_exp(e*eps*t.new_tensor(SCALE)),S)-enc(m,t@se3_exp(-e*eps*t.new_tensor(SCALE)),S))/(2*eps) for e in torch.eye(6,dtype=torch.float64)],-1);err=float((J-fd).abs().max());fdrows.append({'scene':scene,'split':split,'frame_id':ids[i],'epsilon':eps,'max_abs_error':err,'passes_existing1e6tol':err<1e-6})
     JJ=torch.stack(allJ);block['J_summary']={'cases':n,'all_rank6':all(r['rank']==6 for r in jacrows if r['scene']==scene and r['split']==split),'condition':stats([r['condition_scaled'] for r in jacrows if r['scene']==scene and r['split']==split]),'min_singular':stats([r['min_sv_scaled'] for r in jacrows if r['scene']==scene and r['split']==split])};raw[f'{scene}/{split}/Jacobian']=JJ
     # Precise axis-controlled latent sensitivity subspaces, not assumed blocks.
     for j,axis in enumerate(['rho_x','rho_y','rho_z','phi_x','phi_y','phi_z']):
      du=T.new_zeros(n,6);du[:,j]=SCALE[j];zp=enc(m,T@se3_exp(du),S);zm=enc(m,T@se3_exp(-du),S);response=(zp-zm)/2;sspec=spec(response);uncentered=response.T@response/n;responses.append({'scene':scene,'split':split,'axis':axis,'step_physical':SCALE[j],'response_energy':float(response.square().sum(-1).mean()),'response_covariance_effrank':sspec['effective_rank'],'response_covariance_trace':sspec['total_variance'],'unconditional_latent_effrank':cov['effective_rank'],'note':'controlledplusminusresponses overfixedanchors; directionsnotindependentlatentblocks'});raw[f'{scene}/{split}/axis_{axis}_response_cov']=sspec['covariance'];raw[f'{scene}/{split}/axis_{axis}_uncentered_moment']=uncentered
      # Projection ofactualz variation onto aggregate localresponse direction, not intrinsic subvector.
      u=JJ[:,:,j].mean(0);u=u/u.norm().clamp_min(1e-15);proj=(Z@u);projrows.append({'scene':scene,'split':split,'axis':axis,'projection_variance':float(proj.square().mean()),'fraction_total_variance_nonadditive':float(proj.square().mean()/Z.square().sum(-1).mean()),'direction':u.tolist(),'note':'sixaxes generallynonorthogonal; fractionsmustNOTsumtocausalcontributions'})
     # Absolute difference collision checks at fixedprecision thresholds, plus nearestlatentposegeometry.
     ld=torch.cdist(z,z);pd=torch.cdist(physical_embedding(m.normalizer,T),physical_embedding(m.normalizer,T));mask=torch.triu(torch.ones(n,n,dtype=torch.bool),1);flat=ld[mask];physical= pd[mask];minv=float(flat.min());nn=ld.clone();nn.fill_diagonal_(float('inf'));neigh=nn.argmin(1);near=[]
     for i,jidx in enumerate(neigh.tolist()):
      td=float((T[i,:3,3]-T[jidx,:3,3]).norm());rd=float(rotation_geodesic(T[i,:3,:3],T[jidx,:3,:3])*180/math.pi);near.append({'scene':scene,'split':split,'query_frame_id':ids[i],'nearest_latent_frame_id':ids[jidx],'latent_distance':float(ld[i,jidx]),'physical_feature_distance':float(pd[i,jidx]),'translation_m':td,'rotation_deg':rd,'same_trajectory':traj[i]==traj[jidx]})
     collisions.extend(near);block['collision_audit']={'distinct_pairs':len(flat),'exact_bitwise_latent_duplicates':int((flat==0).sum()),'pairs_latent_dist_le1e10':int((flat<=1e-10).sum()),'pairs_latent_dist_le1e8':int((flat<=1e-8).sum()),'minimum_pair_distance':minv,'latent_overphysical_pair_ratio':stats((flat/physical.clamp_min(1e-15)).numpy()),'nearestneighbor_rotation_deg':stats([r['rotation_deg'] for r in near]),'nearestneighbor_translation_m':stats([r['translation_m'] for r in near]),'precision_thresholds_diagnostic_not_changed_gate':True,'no_collision_onfiniteposes_notproofglobalinjectivity':True}
     raw[f'{scene}/{split}/latent_pair_distances']=ld
    for i,value in enumerate(cov['eigenvalues_descending'].tolist()):spectrarows.append({'scene':scene,'split':split,'model':label,'eigen_index_descending':i,'eigenvalue':value,'fraction':value/max(cov['total_variance'],1e-30)})
    raw[f'{scene}/{split}/{label}/Z']=z;raw[f'{scene}/{split}/{label}/cov']=cov['covariance'];result[scene][split][label]=block
  print('RANK_SCENE_DONE',scene,flush=True)
 # Historical validation numbers fromfloat32 checked withsamefunctionprecision, not confusedwithfloat64tinychanges.
 ck=torch.load(cp,weights_only=True,map_location='cpu');mf=PoseRepresentation('C',**ck['normalization'],width=64,latent_dim=16);mf.load_state_dict(ck['model']);mf.eval().requires_grad_(False);repro={}
 hist=read(IM/'audit/smoke_failure_readonly_checkpoint100.json')['metrics']
 for scene in ['office_0','office_1']:
  z=mf(data['val'][scene]['poses'].float());Z=z-z.mean(0);eig=torch.linalg.eigvalsh(Z.T@Z/(len(z)-1)).clamp_min(0);p=eig/eig.sum();er=float(torch.exp(-(p*p.clamp_min(1e-20).log()).sum()));delta=abs(er-hist[scene]['code_effective_rank']);assert delta<1e-5;repro[scene]={'float32_effrank':er,'historical':hist[scene]['code_effective_rank'],'absdiff':delta,'same_checkpoint_sha256':sha(cp)}
 assert all(r['passes_existing1e6tol'] for r in fdrows)
 csvwrite(OUT/'raw/Jacobian_per_pose.csv',jacrows);csvwrite(OUT/'raw/covariance_spectrum.csv',spectrarows);csvwrite(OUT/'raw/axis_response_covariances.csv',responses);csvwrite(OUT/'raw/axis_projection_diagnostics.csv',projrows);csvwrite(OUT/'raw/latent_nearest_neighbor_pairs.csv',collisions);csvwrite(OUT/'raw/Jacobian_finite_difference.csv',fdrows);torch.save(raw,OUT/'raw/rank_matrices.pt');write(OUT/'rank_diagnosis.json',{'date':'2026-12-14','checkpoint':str(cp),'checkpoint_sha256':sha(cp),'step100_only_not200':True,'scenes':result,'historical_float32_reproduction':repro,'autograd_FD_passed':True,'FD_rows':len(fdrows),'no_optimizer_or_modelupdate':True,'rank_gate_preserved':2,'new_training_decision':'No formal continuation: historicalsmoke failed, persistentcollapse andsinglefactorremedy notestablished; no speculative branch ortraining.'});print('RANK_COMPLETE',len(jacrows),'J',len(collisions),'NN',flush=True)
if __name__=='__main__':main()
